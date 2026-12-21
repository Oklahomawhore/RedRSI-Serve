"""G6 exercise using a tiny source tree, the real inbox, and a CPU-only receipt."""

import concurrent.futures as cf
import gzip
import json
import secrets
import shutil
import tempfile
import threading
import zipfile
from pathlib import Path
from types import SimpleNamespace

from redrsi_serve.governance.contracts import PatchRequest

from ..agents.swarm.admission import Registry, validate_plan
from ..agents.swarm.host import ResearchPlan, SwarmInbox
from ..agents.swarm.policy import COORDINATOR, OPERATORS
from ..config import MODEL
from ..gateway.meter import Meter
from ..gateway.server import solver_gateway

OBJECTIVE = """Single CPU protocol exercise only. Assign one operator one task: read operator.py at line 1
and call submit_patch to replace the redundant multiplication in identity. Require the exact full
return line including the comment as search_code, and '    return x' as replace_code. No launch changes.
Request a profile with the initial plan. After an accepted fixture receipt, finish with no new tasks."""


def exercise(endpoint, folder, marker):
    submitted = []
    refreshes = []

    def submit(req):
        if not isinstance(req, PatchRequest) or req.agent_id not in OPERATORS:
            raise AssertionError("No native operator request")
        if (
            len(req.edits) != 1
            or req.edits[0].file_path != "operator.py"
            or req.edits[0].search_code.rstrip() != f"    return x * 1  # {marker}"
            or req.edits[0].replace_code.rstrip() != "    return x"
            or req.launch_updates
        ):
            raise ValueError(
                "Use the exact indented return line including its comment and replace it with four spaces followed by return x."
            )
        submitted.append(req.req_id)
        result = cf.Future()
        result.set_result(dict(accepted=True, apply_mode="cpu_fixture", git_commit="fixture"))
        return result

    def refresh():
        refreshes.append(True)
        return "queued"

    board = SimpleNamespace(
        current_commit="fixture",
        profiler_report={
            "source_commit": "fixture",
            "hotspots": ["identity in operator.py, simulated CPU input"],
        },
        snapshot_for_agent=lambda role: dict(current_commit="fixture", current_launch={}, notes=[]),
    )
    scheduler = SimpleNamespace(submit=submit, request_profile=refresh)
    host = SwarmInbox(folder, scheduler, board, arm="G6", endpoint=endpoint)
    host.active = set(OPERATORS) | {COORDINATOR}
    source = host.root / "fixture"
    source.mkdir()
    (source / "operator.py").write_text(f"def identity(x):\n    return x * 1  # {marker}\n")
    planner = ResearchPlan(
        host.dispatch, endpoint, host.cancel_workers, folder, objective=OBJECTIVE
    )
    try:
        for actor, base in ((COORDINATOR, "fixture"), (OPERATORS[0], "obsolete")):
            try:
                host.dispatch(actor, "submit", dict(base=base))
            except ValueError:
                continue
            raise AssertionError("Invalid admission")
        planner.run()
        if not (
            len(submitted) == 1
            and refreshes
            and planner.finishing
            and any(r["status"] == "accepted" for r in planner.recent)
        ):
            raise RuntimeError("Missing profile request, operator patch or coordinator receipt")
        print("G6_CPU_RECEIPT_OK", submitted[0])
    finally:
        planner.close()
        shutil.rmtree(host.root)


def archive_check(folder):
    from ..history import archive

    batch = folder.parent
    arms = ["R0", "G1", "E12", "G6"]
    (batch / "protocol.json").write_text("{}")
    for name in ["pilot/smoke", *["pilot/" + a for a in arms], "R0", "G1", "E12"]:
        shutil.copytree(folder, batch / name)
    archive(batch, arms)
    with zipfile.ZipFile(batch / "conversations.zip") as z:
        assert not z.testzip()
        assert all(a + "/history/traffic.jsonl.gz" in z.namelist() for a in arms)


def plan_rules():
    p = ResearchPlan(None, {}, threading.Event(), ".")
    p.emit = lambda *a, **kw: None
    work = [dict(target=f"op{i}", brief="read source", priority=i % 3) for i in range(11)]
    p.apply(validate_plan(work + [work[0]], [], 11, False, False, "example"))
    assert len(p.queue) == 11 and p.parallelism == 4 and p.queue[0].priority == 0
    p.apply(validate_plan([], ["T0001"], 11, False, False, "cancel obsolete"))
    assert p.parallelism == 11 and len(p.queue) == 10
    try:
        validate_plan([], [], 12, False, False, "invalid limit")
    except ValueError:
        pass
    else:
        raise AssertionError("Accepted 12 workers")
    registry = Registry()
    candidate = dict(edits=[], launch_updates={"max_num_seqs": 64})
    assert registry.admit("a", candidate) and not registry.admit("a", candidate)
    assert registry.admit("b", candidate)


def run(folder):
    plan_rules()
    cfg = dict(
        OPENAI_BASE_URL="https://example.invalid",
        OPENAI_MODEL=MODEL,
        OPENAI_API_KEY=secrets.token_hex(16),
    )
    task = dict(target="identity", brief="Read operator.py and remove multiply by one", priority=0)
    change = dict(
        target_scope="identity",
        hypothesis="remove redundant multiply",
        launch_updates={},
        edits=[
            dict(
                file_path="operator.py",
                symbol_name="identity",
                search_code="    return x * 1  # fixture",
                replace_code="    return x",
            )
        ],
    )
    steps = [
        (
            "plan",
            dict(
                tasks=[task],
                cancel=[],
                parallelism=4,
                refresh_profile=True,
                finish=False,
                reason="inspect",
            ),
        ),
        ("read", dict(path="operator.py", start=1)),
        ("submit_patch", change),
        (
            "plan",
            dict(
                tasks=[],
                cancel=[],
                parallelism=4,
                refresh_profile=False,
                finish=True,
                reason="complete",
            ),
        ),
    ]
    calls = []

    def transport(path, body):
        i = len(calls)
        calls.append(body)
        name, params = steps[i]
        assert name in [t["function"]["name"] for t in body["tools"]]
        if i == 2:
            assert (
                body["messages"][-1]["role"] == "tool"
                and "# fixture" in body["messages"][-1]["content"]
            )
        if i == 3:
            assert "accepted" in body["messages"][-1]["content"]
        tool = dict(
            id=f"t{i}", type="function", function=dict(name=name, arguments=json.dumps(params))
        )
        msg = dict(
            role="assistant", content=None, reasoning_content="hidden-sentinel", tool_calls=[tool]
        )
        return dict(
            model=MODEL,
            object="chat.completion",
            created=1,
            id=f"c{i}",
            choices=[dict(index=0, finish_reason="tool_calls", message=msg)],
            usage=dict(prompt_tokens=70, completion_tokens=30, total_tokens=100),
        )

    meter = Meter(300000, folder)
    with solver_gateway(cfg, "swarm", "high", meter, transport=transport) as env:
        exercise(env, folder, "fixture")
    budget = meter.finish()
    assert len(calls) == 4 and budget["role_tokens"] == {"coordinator": 200, "worker": 200}
    with gzip.open(folder / "history/traffic.jsonl.gz", "rt") as f:
        traffic = f.read()
    assert "hidden-sentinel" not in traffic and len(traffic.splitlines()) == 8
    archive_check(folder)
    print("SWARM_OFFLINE_OK planning, dispatch, PatchRequest, receipt, accounting, archive")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "G6"
        folder.mkdir()
        run(folder)
