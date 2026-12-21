"""Embed RedRSI and adapt its existing start options to the benchmark specification."""

import json
import sys
import time
from functools import partial
from pathlib import Path

from redrsi_serve.orchestration.llm_client import OpenAICompatibleLLMClient
from redrsi_serve.run import run_foreground

from ..config import GAIN_PCT, LAUNCH, MODEL, POINTS, WORK
from ..gateway.meter import Meter
from ..gateway.server import solver_gateway
from ..history import redact
from .validation import validate_arm


def controller_args(batch, model, folder, arm):
    bootstrap = arm == "bootstrap"
    args = [
        "--model",
        str(model),
        "--engine-src",
        "auto" if bootstrap else str(batch / "bootstrap/engine"),
        "--engine-kind",
        "vllm",
        "--python-bin",
        sys.executable,
        "--minimal-baseline",
        "--allow-cold-restart",
        "--launch-json",
        json.dumps(LAUNCH),
        "--run-dir",
        str(folder),
        "--baseline-pack",
        str(batch / "baseline_pack.json"),
        "--max-minutes",
        "0",
        "--min-gain-pct",
        str(GAIN_PCT),
        "--sol-stop-ratio",
        "0.99",
    ]
    for key, value in WORK.items():
        args.extend(["--speed-" + key.replace("_", "-"), str(value)])
    if bootstrap:
        return args + ["--bootstrap-only"]
    args += ["--reference-pack", str(batch / "bootstrap/reference_pack.json")]
    if arm != "R0":
        args += ["--disable-workflow-evolution"]
    return args


def inbox_factory(arm, endpoint):
    if arm == "R0":
        return None
    if arm == "G6":
        from ..agents.swarm.host import SwarmInbox

        cls = SwarmInbox
    else:
        from ..agents.freehand.team import FreeHandInbox

        cls = FreeHandInbox
    return partial(cls, arm=arm, endpoint=endpoint)


def add_log_context(exc, folder):
    """Annotate the original exception without replacing its traceback."""
    exc.add_note(f"Run directory: {folder}")
    for path in sorted(Path(folder).rglob("engine-*.log"), key=lambda p: p.stat().st_mtime)[-2:]:
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - 8192))
            lines = stream.read().decode(errors="replace").splitlines()
        safe = [
            redact(line)
            for line in lines
            if not any(
                word in line.lower()
                for word in (
                    "api_key",
                    "secret",
                    "password",
                    "authorization",
                    "reasoning_content",
                    "token=",
                )
            )
        ]
        exc.add_note(f"{path.name}\n" + "\n".join(safe[-32:]))


def bootstrap(batch, model, identity):
    folder = batch / "bootstrap"
    folder.mkdir()
    try:
        run_foreground(controller_args(batch, model, folder, "bootstrap"), identity=identity)
    except Exception as exc:
        add_log_context(exc, folder)
        raise


def run_arm(batch, folder, arm, model, key, limit, identity):
    folder.mkdir(parents=True, mode=0o700)
    meter = Meter(limit, folder, POINTS if limit == POINTS[-1] else ())
    service = dict(
        OPENAI_MODEL=MODEL, OPENAI_API_KEY=key, OPENAI_BASE_URL="https://api.deepseek.com"
    )
    provider = {"R0": "r0", "G6": "swarm"}.get(arm, "freehand")
    next_status = closed = None

    def tick():
        nonlocal next_status, closed
        now = time.monotonic()
        if next_status is None or now >= next_status:
            print(arm, "charged tokens", meter.snapshot()["charged_tokens"], flush=True)
            next_status = now + 10
        if not meter.stop.is_set():
            return None
        reason = meter.snapshot()["stop_reason"]
        if reason not in ("budget_exhausted", "insufficient_for_next_request"):
            raise RuntimeError(f"{arm}: upstream accounting failed ({reason})")
        if arm == "R0":
            return reason
        # External agents close on the gateway's budget response. Allow admitted
        # native trials to complete and return their receipts before teardown.
        closed = closed or now
        if now - closed > 1220:
            raise TimeoutError(f"{arm}: timed out draining admitted trials")
        return None

    print(f"[{folder.parent.name}/{arm}] starting", flush=True)
    try:
        with solver_gateway(service, provider, "high", meter) as local:
            client = OpenAICompatibleLLMClient(
                api_base=local["OPENAI_BASE_URL"], api_key=local["OPENAI_API_KEY"], model=MODEL
            )
            run_foreground(
                controller_args(batch, model, folder, arm),
                identity=identity,
                client=client,
                inbox_factory=inbox_factory(arm, local),
                on_tick=tick,
            )
    except Exception as exc:
        add_log_context(exc, folder)
        raise
    finally:
        budget = meter.finish()
    validate_arm(batch, folder, arm, budget)
    print(arm, "complete", flush=True)
