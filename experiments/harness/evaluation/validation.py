"""Reject invalid measurements or incomplete rosters before reporting a gain."""

from collections import Counter

from redrsi_serve.baseline_pack import check_launch

from ..artifacts import lines, read


def validate_arm(batch, folder, arm, budget):
    reason = budget["stop_reason"]
    if not budget["valid"]:
        raise RuntimeError(
            f"{arm} accounting stopped ({reason}), missing usage={budget['missing_usage']}"
        )
    if not budget["charged_tokens"]:
        raise RuntimeError(f"{arm} recorded no usage. Inspect {folder}/shared_board.json")
    board = read(folder / "shared_board.json")
    frozen = read(batch / "baseline_pack.json")
    baseline = frozen["payload"]
    ref = read(folder / "reference_validation.json")
    if not ref["passed"] or ref["reference_pack_sha256"] != baseline["identity"]["reference"]:
        raise RuntimeError(f"{arm} failed reference validation")
    if (
        read(folder / "search_protocol.json")["baseline_pack_sha256"] != frozen["sha256"]
        or board["baseline_tok_s"] != baseline["baseline_tok_s"]
        or board["baseline_ms"] != baseline["baseline_ms"]
    ):
        raise RuntimeError(f"{arm} frozen baseline mismatch")
    if board["status"] == "stopped_error":
        raise RuntimeError(f"{arm} controller stopped_error. Inspect {folder}/shared_board.json")
    check_launch(board["current_launch"])
    events = Counter(e["event"] for e in lines(folder / "events.jsonl"))
    if arm == "G6":
        raw = list(lines(folder / "events.jsonl"))
        from ..agents.swarm.host import TEAMS

        scouts = {
            x["actor"] for x in raw if x["event"] == "model_call" and x["actor"].endswith("_scout")
        }
        if scouts != {team + "_scout" for team in TEAMS} or not events["tool_end"]:
            raise RuntimeError("Incomplete Swarm or missing valid tools")
        if events["stalled"] >= len(TEAMS):
            raise RuntimeError("All Swarm teams stalled")
    elif arm != "R0":
        expected = 1 if arm in ("G1", "smoke") else 12
        actors = {
            e["actor"]
            for e in lines(folder / "events.jsonl")
            if e["event"] == "session" and e["actor"] not in ("verifier", "rsa")
        }
        if len(actors) != expected:
            raise RuntimeError(f"Incomplete FreeHand roster for {arm}")
    if arm == "smoke" and not (
        events["probe"]
        and events["submit"]
        and events["tool_end"]
        and events["result_received"] >= 2
        and board["rejected_count"]
        and any(p["result"].get("ok") for p in lines(folder / "operator_probes.jsonl"))
    ):
        raise RuntimeError(
            f"Live tool smoke incomplete ({reason or 'agent stopped'}): {dict(events)}"
        )
    print(arm, "complete", flush=True)
