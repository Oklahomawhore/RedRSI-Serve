"""Compute equal-budget results and export only the permitted files."""

import json
import zipfile
from collections import Counter
from pathlib import Path

from ..agents.receipts import summarize_funnel
from ..artifacts import lines, read, write
from ..config import ARMS, POINTS
from ..gateway.meter import checkpoint_label


def report(batch):
    frozen = read(batch / "baseline_pack.json")["payload"]
    shared = frozen["baseline_tok_s"]
    rows, common, models = {}, set(POINTS), set()
    for arm in ARMS:
        folder = batch / arm
        board = read(folder / "shared_board.json")
        budget = read(folder / "budget.json")
        apis = list(lines(folder / "api.jsonl"))
        models.update(x["model"] for x in apis if x.get("model"))
        events = Counter(e["event"] for e in lines(folder / "events.jsonl"))
        scheduled = [
            x
            for x in lines(folder / "scheduler_events.jsonl")
            if x["event"] == "started" and x.get("kind") != "operator_probe"
        ]
        accepted = len(board["accepted_ledger"])
        submitted = events["submitted"] if arm != "R0" else board["rejected_count"] + accepted
        common &= set(budget["crossed_targets"])
        rows[arm] = dict(
            baseline_tok_s=shared,
            best_tok_s=board["current_best_tok_s"],
            gain_pct=100 * (board["current_best_tok_s"] / shared - 1),
            drift=read(folder / "drift.json"),
            tokens=budget["charged_tokens"],
            missing_usage=budget["missing_usage"],
            overrun=budget["overrun_tokens"],
            stop_reason=budget["stop_reason"],
            api_replies=len(apis),
            valid_tool_calls=sum(a["valid_calls"] for a in apis) if arm != "R0" else None,
            events=dict(events),
            submitted=submitted,
            gpu_dispatch=len(scheduled),
            accepted=accepted,
            acceptance_rate=accepted / submitted if submitted else None,
        )
        if arm != "R0":
            rows[arm].update(
                summarize_funnel(
                    list(lines(folder / "events.jsonl")),
                    lines(folder / "attempts.jsonl"),
                )
            )
    if len(models) > 1:
        raise RuntimeError("Response model changed within comparison")
    aligned = {}
    for target in sorted(common):
        observations = {}
        for arm in ARMS:
            point = read(batch / arm / "checkpoints" / (checkpoint_label(target) + ".json"))
            if not point.get("board") or point["status"] != "crossed":
                break
            observations[arm] = dict(
                tokens=point["charged_tokens"],
                gain_pct=100 * (point["board"]["current_best_tok_s"] / shared - 1),
            )
        if len(observations) == len(ARMS):
            aligned[target] = observations
    result = dict(
        search=rows,
        equal_budget=aligned,
        response_models=sorted(models),
        independent=read(batch / "clean_reeval_summary.json"),
    )
    write(batch / "report.json", result)
    write(batch / "ablation_result.json", result)
    with zipfile.ZipFile(batch / "results.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for name in (
            "protocol.json",
            "report.json",
            "ablation_result.json",
            "frozen.json",
            "clean_reeval_summary.json",
        ):
            z.write(batch / name, name)
        for arm in ARMS:
            for name in (
                "scheduler_events.jsonl",
                "attempts.jsonl",
                "reference_validation.json",
                "api.jsonl",
                "budget.json",
                "budget_events.jsonl",
                "graph_replays.jsonl",
                "events.jsonl",
                "drift.json",
            ):
                file = batch / arm / name
                if file.exists():
                    z.write(file, file.relative_to(batch).as_posix())

    render_html(batch, result)
    return result


def render_html(batch, result):
    template = Path(__file__).with_name("report.html").read_text(encoding="utf8")
    # JSON in a script element must not be able to terminate the element.
    data = json.dumps(result, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    page = template.replace("{{BASELINE}}", read(batch / "baseline_pack.json")["sha256"])
    page = page.replace("{{VLLM}}", read(batch / "protocol.json")["vllm"])
    (batch / "report.html").write_text(page.replace("{{RESULTS}}", data), encoding="utf8")
