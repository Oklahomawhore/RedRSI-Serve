"""Linux preflight for frozen measurements, the tool gateway and inbox contracts."""

import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from redrsi_serve.baseline_pack import MODE, check_launch, check_patch, lock, measured

from ..agents.candidate import validate_inbox_payload
from ..agents.freehand.team import roster
from ..gateway.meter import Meter
from ..gateway.protocol import deepseek_request
from ..gateway.server import exchange


def rejects(error, fn, *args):
    try:
        fn(*args)
    except error:
        return
    raise AssertionError("Expected rejection")


def verify():
    assert [len(roster(arm)) for arm in ("G1", "E12")] == [1, 12]
    launch = dict(enforce_eager=False, compilation_config={"cudagraph_mode": MODE})
    check_launch(launch)
    rejects(ValueError, check_launch, dict(launch, enforce_eager=True))
    ok, message, req = validate_inbox_payload(
        dict(
            agent_id="general",
            target_scope="launch",
            hypothesis="smoke",
            launch_updates={"compilation_config": {"cudagraph_mode": "NONE"}},
        )
    )
    assert ok, message
    rejects(ValueError, check_patch, req)
    payload = dict(
        model="deepseek-flash",
        messages=[{"role": "user", "content": "test"}],
        tools=[{"type": "function", "function": {"name": "bash"}}],
        max_tokens=2048,
    )
    rejects(ValueError, deepseek_request, dict(payload, response_format={}), "freehand")
    rejects(
        ValueError,
        deepseek_request,
        dict(payload, messages=[dict(role="assistant", tool_calls=[{"id": "job"}])]),
        "freehand",
    )
    with TemporaryDirectory() as root:
        folder = Path(root)
        meter = Meter(50000, folder)
        for reason, content in [("length", "{"), ("stop", ""), ("stop", "DSML")]:

            def reply(path, body):
                return dict(
                    choices=[dict(message={"content": content}, finish_reason=reason)],
                    usage=dict(prompt_tokens=8, completion_tokens=2, total_tokens=10),
                )

            exchange(meter, payload, "freehand", "high", reply)
        assert meter.finish()["charged_tokens"] == 30
        rows = list(map(json.loads, (folder / "api.jsonl").read_text().splitlines()))
        assert rows[0]["finish"] == "length" and rows[1]["blank"] and rows[2]["dsml"]
        assert not any(row["valid_calls"] for row in rows)
        with gzip.open(folder / "history/traffic.jsonl.gz", "rt") as stream:
            history = list(map(json.loads, stream))
        assert [item["ticket"] for item in history] == [1, 1, 2, 2, 3, 3]
        assert history[-1]["body"]["choices"][0]["message"]["content"] == "DSML"
        from ..history import redact

        assert redact({"content": "sample", "reasoning_content": "private"}) == {
            "content": "sample"
        }
        assert redact("Bearer abcdefghijklmn") == "[REDACTED]"
        worker = dict(ok=True, generation="a", graph_mode=MODE, enforce_eager=False, replays=1)
        engine = SimpleNamespace(
            run_dir=folder,
            _generation_id="a",
            best_wave_ms=80,
            _vllm_control=lambda *a, **k: {"results": [worker]},
            _run_speed_once=lambda: dict(latency_ms=100, output_tok_s=100, error_rate=0),
        )
        rejects(RuntimeError, measured, engine, "missing_replay")

        def progress():
            worker["replays"] += 1
            return dict(latency_ms=100, output_tok_s=100, error_rate=0)

        engine._run_speed_once = progress
        pack = folder / "baseline_pack.json"
        info = dict(
            baseline_ms=100,
            baseline_tok_s=100,
            probe_ms=8,
            profiler_report={"hotspots": []},
            roofline={},
        )
        with patch("redrsi_serve.baseline_pack.contract", return_value={"reference": "stable"}):
            lock(engine, info, pack, True)
            for pct in (99, 101, 105):
                arm = lock(engine, dict(info, baseline_tok_s=pct, probe_ms=9), pack, False)
                assert arm["baseline_tok_s"] == 100 and engine.best_probe_ms == 8

            def slower():
                return dict(progress(), output_tok_s=91)

            engine._run_speed_once = slower
            rejects(RuntimeError, lock, engine, dict(info, baseline_tok_s=92), pack, False)
            doc = json.loads(pack.read_text())
            doc["payload"]["baseline_ms"] = 200
            pack.write_text(json.dumps(doc))
            rejects(ValueError, lock, engine, info, pack, False)
    print("FROZEN_CONTRACT_OK")


if __name__ == "__main__":
    verify()
