"""Offline conformance check. Real Swarm, local SDK/gateway, scripted answers, no GPU."""

import concurrent.futures as cf
import gzip
import json
import os
import secrets
import shutil
import tempfile
import threading
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ..agents.swarm.admission import Admissions, Registry
from ..agents.swarm.client import Completion
from ..agents.swarm.team import MODEL, Lane
from ..gateway.meter import Meter
from ..gateway.server import solver_gateway


def inbox_check(folder, change):
    from redrsi_serve.baseline_pack import check_patch

    from ..agents.swarm.host import SwarmInbox

    def submit(req):
        check_patch(req)
        assert req.launch_updates["speculative_config"]["method"] == "mtp"
        result = cf.Future()
        result.set_result({"accepted": False, "reject_reason": "fixture"})
        return result

    # Exercise the real dispatcher, payload parser and scheduler callback without a live card.
    host = SwarmInbox.__new__(SwarmInbox)
    host.arm, host.folder, host.lock = "G6", folder, threading.RLock()
    host.active = {"decoding_reviewer", "decoding_builder"}
    host.results = {}
    host.scheduler, host.board = (
        SimpleNamespace(submit=submit),
        SimpleNamespace(current_commit="abc"),
    )

    def call(op, actor="decoding_reviewer", **kw):
        return host.dispatch(op, dict(actor=actor, args=kw))

    for actor, base in (("decoding_builder", "abc"), ("decoding_reviewer", "old")):
        try:
            call("submit", actor, base=base, **change)
        except ValueError:
            continue
        raise AssertionError("Invalid admission")
    call("event", kind="session")
    ticket = call("submit", base="abc", **change)
    assert call("result", **ticket)["reject_reason"] == "fixture"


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


def run(folder):
    cfg = {
        "OPENAI_BASE_URL": "https://example.invalid",
        "OPENAI_MODEL": MODEL,
        "OPENAI_API_KEY": secrets.token_hex(16),
    }
    change = dict(
        target_scope="decode",
        hypothesis="probe",
        edits=[],
        launch_updates={"speculative_config": {"method": "mtp", "num_speculative_tokens": 1}},
    )
    steps = [
        ("reserve", dict(topic="mtp")),
        ("to_builder", dict(evidence="handoff example")),
        ("request_review", change),
        ("verdict", dict(approve=False, reason="review example")),
        ("request_review", change),
        ("verdict", dict(approve=True, reason="measure")),
        ("finish", dict(reason="test done")),
        ("select", dict(index=1, reason="example")),
    ]
    calls, events, sent, clients = [], [], [], {}

    def transport(path, body):
        i = len(calls)
        calls.append(body)
        name, params = steps[i]
        tool = dict(
            id=f"t{i}",
            type="function",
            function=dict(name=name, arguments=json.dumps(params)),
        )
        msg = dict(
            role="assistant",
            content=None,
            reasoning_content="hidden-sentinel",
            tool_calls=[tool],
        )
        return dict(
            model=MODEL,
            object="chat.completion",
            created=1,
            id=f"c{i}",
            choices=[dict(index=0, finish_reason="tool_calls", message=msg)],
            usage=dict(prompt_tokens=70, completion_tokens=30, total_tokens=100),
        )

    def send(actor, op, args):
        if op == "event":
            events.append((actor, args))
        elif op == "status":
            return dict(current_commit="abc", source=str(folder))
        elif op == "submit":
            assert actor.endswith("_reviewer") and args["base"] == "abc"
            sent.append(args)
            return dict(id="receipt")
        elif op == "result":
            assert args["id"] == "receipt"
            return dict(accepted=False, reject_reason="fixture")
        elif op != "share":
            raise AssertionError(op)
        return True

    def client(actor, role):
        if actor not in clients:
            clients[actor] = SimpleNamespace(
                chat=SimpleNamespace(completions=Completion(actor, role, env))
            )
        return clients[actor]

    meter = Meter(2000000, folder)
    registry = Registry()
    with (
        solver_gateway(cfg, "swarm", "high", meter, transport=transport) as env,
        patch.dict(os.environ, env),
    ):
        admissions = Admissions(send, client, window=0)
        worker = threading.Thread(target=admissions.run, daemon=True)
        worker.start()
        try:
            lane = Lane("decoding", send, registry, admissions, client)
            lane.run()
            assert lane.finished and sent == [dict(change, base="abc")], events
            assert not registry.take("abc", "MTP", "attention")
            assert not registry.admit("abc", dict(change, hypothesis="reworded"))
            assert registry.admit("def", change)
            tasks = [
                (a + "_reviewer", dict(change, base="abc", target_scope=a), cf.Future())
                for a in ("attention", "scheduling")
            ]
            admissions.serve_batch(tasks)
            assert tasks[0][2].result()["deferred"] and tasks[1][2].result()["id"] == "receipt"
            (folder / "sample.py").write_text("x = 1\n" * 10)
            steps.extend(
                [("reserve", dict(topic="new_target"))]
                + [("read", dict(path="sample.py", start=n, count=1)) for n in range(1, 9)]
                + [
                    ("to_scout", dict(reason="fixture blocker")),
                    ("finish", dict(reason="done")),
                ]
            )
            auto = Lane("attention", send, registry, admissions, client)
            auto.run()
            assert auto.finished
            assert any(
                a == "attention_scout" and e["kind"] == "automatic_handoff" for a, e in events
            )
            assert "sample.py" in calls[-2]["messages"][0]["content"]
            assert len(sent) == 2
            assert sent[-1]["target_scope"] == "scheduling"
        finally:
            admissions.end.set()
            worker.join(timeout=2)
            for c in clients.values():
                c.chat.completions.client.close()
    budget = meter.finish()
    assert budget["charged_tokens"] == len(steps) * 100 and budget["valid"]
    (folder / "budget.json").write_text(json.dumps(budget))
    assert len(calls) == len(steps)
    assert "handoff example" in calls[2]["messages"][0]["content"]
    assert "review example" in calls[4]["messages"][0]["content"]
    assert "speculative_config" in calls[5]["messages"][0]["content"]
    assert "fixture" in calls[6]["messages"][0]["content"]
    assert all(
        not set(m).intersection({"sender", "tool_name"}) for c in calls for m in c["messages"]
    )
    assert [a for a, e in events if e["kind"] == "received" and a.startswith("decoding_")] == [
        "decoding_" + s for s in ("scout", "builder", "reviewer", "builder", "reviewer", "scout")
    ]
    with gzip.open(folder / "history/traffic.jsonl.gz", "rt", encoding="utf8") as f:
        traffic = f.read()
    assert "hidden-sentinel" not in traffic and cfg["OPENAI_API_KEY"] not in traffic
    assert len(traffic.splitlines()) == 2 * len(steps)
    assert "selector" in traffic and "decoding_reviewer" in traffic
    inbox_check(folder, change)
    archive_check(folder)
    print("SWARM_OFFLINE_OK", "handoff review retry MTP receipt dedup selector history")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "G6"
        path.mkdir()
        run(path)
