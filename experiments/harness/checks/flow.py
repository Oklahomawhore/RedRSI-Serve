"""Session and ticket regression checks. Fixture values only. No provider calls or model weights."""

import json
import threading
from concurrent.futures import Future
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from ..agents import receipts
from ..agents.freehand.policy import steer


def check():
    with TemporaryDirectory() as d:
        record = SimpleNamespace(accepted=False, reject_reason="fixture")
        result = {"req_id": "req-1"}
        folder = Path(d) / "E12"
        folder.mkdir()
        meter = SimpleNamespace(folder=folder, snapshot=lambda: dict(limit=100, charged_tokens=40))
        body = dict(
            messages=[
                dict(role="system", content="fixed"),
                dict(role="user", content="task"),
            ],
            tools=[{"type": "function"}],
        )
        path = folder / "events.jsonl"
        path.write_text((json.dumps(dict(event="model_call", actor="spec_graph_2")) + "\n") * 5)
        steered = steer(body, meter, "spec_graph_2_12")
        assert "Exploration checkpoint" in steered["messages"][0]["content"]
        assert body["messages"][0]["content"] == "fixed"
        assert steer(dict(body, tools=[]), meter, "spec_graph_2_12")["messages"] == body["messages"]
        assert steer(body, meter, "schedule_1_2") == body
        actual = []
        inbox = SimpleNamespace(
            folder=folder,
            arm="E12",
            lock=threading.RLock(),
            notes=[],
            done=threading.Event(),
            event=lambda actor, kind, rid="": actual.append(dict(event=kind, id=rid)),
        )
        f = Future()
        inbox.results = {"req-1": ("builder", f)}
        receipts.track(inbox, "builder", "req-1", f, {"target_scope": "torch::relu"})
        f.set_result(record)
        receipts.wait_receipts(inbox)
        actual.extend([dict(event="submitted", id="req-1"), dict(event="submitted", id="req-2")])
        counts = receipts.summarize_funnel(actual, [{"attempt": result}])
        assert counts["without_attempt"] == counts["never_closed"] == ["req-2"]
        assert inbox.notes[0]["accepted"] is False
    print("FLOW_OK")


if __name__ == "__main__":
    check()
