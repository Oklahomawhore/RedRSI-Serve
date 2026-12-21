"""Session settings and budget-aware reminders for the FreeHand provider."""

import json

COMPACTION = dict(
    enabled=True, threshold_tokens=24576, keep_recent_tokens=6144, reserve_tokens=8192
)
FREEHAND_TASK = """
Work in short experiments. Choose one target. Within six normal model turns, submit
a grounded minimal change, or share the specific blocker and change targets. Use
one short grep plus a bounded sed range (about 40 lines). Do not list the private
parent folder. Save large outputs to your workdir and print just the fields needed.
Run profile for the existing performance summary. CLI examples:
  status '{"detail":"current_launch","fields":["max_num_seqs"]}'
  submit candidate.json
  result REQUEST_ID
All successful replies are wrapped in {"ok":true,"result":...}. Read result.id.
Result waits up to 45 seconds; retry only if pending. Check the verdict before
a variant of the same change. After two similar accuracy failures change targets.
Do not submit no-ops, weaken checks, or fabricate evidence. If no testable change
remains, finish with a concrete explanation instead of repeating discovery.
"""


def steer(body, meter, actor):
    """Only add experiment instructions to standard FreeHand turns, never summary calls."""
    if (
        not actor
        or not body.get("tools")
        or meter.folder is None
        or meter.folder.name not in ("G1", "E12")
    ):
        return body
    name = actor.rsplit("_", 1)[0]
    events = meter.folder / "events.jsonl"
    turns = 0
    if events.is_file():
        for line in events.read_bytes().splitlines():
            try:
                e = json.loads(line)
            except ValueError:  # concurrent append
                continue
            if e.get("actor") == name:
                if e["event"] in ("submitted", "share", "probe"):
                    turns = 0
                elif e["event"] == "model_call":
                    turns += 1
    budget = meter.snapshot()
    late = budget["limit"] and budget["charged_tokens"] >= 0.75 * budget["limit"]
    if not late and turns < 5:
        return body
    note = (
        "Group has used at least 75% of its token budget. Finish pending measurements. "
        if late
        else "Exploration checkpoint. "
    )
    note += (
        "Stop reading. Submit your smallest supported candidate or state the blocker and switch direction. "
        "If already submitted, get its receipt. Never submit a dummy patch."
    )
    messages = list(body["messages"])
    if messages and messages[0]["role"] == "system" and isinstance(messages[0].get("content"), str):
        messages[0] = dict(messages[0], content=messages[0]["content"] + "\n" + note)
    else:
        messages.insert(0, dict(role="system", content=note))
    return dict(body, messages=messages)
