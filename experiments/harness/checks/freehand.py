"""Offline conformance test with the real pinned FreeHand CLI and a fake upstream."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from ..agents.freehand.client import MODEL, command, configure, package_path
from ..gateway.meter import Meter
from ..gateway.server import solver_gateway


def verify():
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        home = folder / "cfg"
        configure(home, folder)
        requests = []
        meter = Meter(150000, folder)
        env = dict(
            os.environ,
            OPENAI_MODEL=MODEL,
            OPENAI_API_KEY="offline",
            OPENAI_BASE_URL="http://127.0.0.1:1",
        )

        def respond(path, body):
            if path == "/models":
                return {}
            requests.append(body)
            msg = {"role": "assistant", "content": "verified"}
            reason = "stop"
            if len(requests) == 1:
                reason = "tool_calls"
                msg = dict(
                    role="assistant",
                    content=None,
                    reasoning_content="test-fixture",
                    tool_calls=[
                        dict(
                            id=key,
                            type="function",
                            function=dict(
                                name="bash",
                                arguments=json.dumps(dict(command="echo " + key)),
                            ),
                        )
                        for key in ("call_a", "call_b")
                    ],
                )
            return dict(
                choices=[dict(index=0, message=msg, finish_reason=reason)],
                model=MODEL,
                usage=dict(prompt_tokens=90, completion_tokens=10, total_tokens=100),
            )

        with solver_gateway(env, "freehand", "high", meter, transport=respond) as local:
            local.update(
                FREEHAND_GATEWAY_KEY=local.pop("OPENAI_API_KEY"),
                FREEHAND_HOME=str(home),
                PYTHONPATH=package_path(),
            )
            argv = command(local["OPENAI_BASE_URL"])
            assert argv[0] == sys.executable
            (folder / "freehand.py").write_text("raise RuntimeError('workspace shadowed CLI')")
            p = subprocess.run(
                argv,
                cwd=folder,
                env=local,
                text=True,
                input="Use the shell to print the two test markers.",
                timeout=90,
                capture_output=True,
                encoding="utf8",
            )
        assert p.returncode == 0, (
            p.returncode,
            p.stderr.replace(local["FREEHAND_GATEWAY_KEY"], "[REDACTED]"),
            len(requests),
            meter.reason,
        )
        events = [json.loads(line)["type"] for line in p.stdout.splitlines()]
        assert events.count("tool_end") == 2 and events[-1] == "result", events
        assert len(requests) == 2 and meter.finish()["charged_tokens"] == 200
        for req in requests:
            assert req["thinking"]["type"] == "enabled" and req["reasoning_effort"] == "high"
            assert req["tools"] and not req["stream"] and "response_format" not in req
        messages = requests[-1]["messages"]
        assert any(m.get("reasoning_content") == "test-fixture" for m in messages)
        assert [m["tool_call_id"] for m in messages if m["role"] == "tool"] == [
            "call_a",
            "call_b",
        ]
        for m in messages:
            if m["role"] == "tool":
                assert m["tool_call_id"] in m["content"], m["content"][:180]
        print("FREEHAND_OFFLINE_OK")


if __name__ == "__main__":
    verify()
