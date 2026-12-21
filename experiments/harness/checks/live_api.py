"""Opt-in, paid protocol smoke checks. No model weights or accelerator required."""

import gzip
import json
import secrets
import tempfile
from pathlib import Path
from types import SimpleNamespace

from redrsi_serve.orchestration.llm_client import OpenAICompatibleLLMClient

from ..agents.freehand.client import launch
from ..agents.swarm.client import Completion
from ..config import MODEL
from ..gateway.meter import BudgetStop, Meter
from ..gateway.server import solver_gateway
from ..history import record
from ..vendor.swarm import Agent, Swarm
from ..vendor.swarm.types import Result


class SmokeMeter(Meter):
    """Hard request count and generation limits in addition to reported token usage."""

    def __init__(self, folder, calls):
        super().__init__(24000, folder)
        self.calls = calls

    def reserve(self, requested, role="", retry=None):
        with self.condition:
            if self.attempts >= self.calls:
                raise BudgetStop("smoke request limit")
            return super().reserve(min(requested, 1536), role, retry)


def native(endpoint, folder, marker):
    client = OpenAICompatibleLLMClient(
        api_base=endpoint["OPENAI_BASE_URL"], api_key=endpoint["OPENAI_API_KEY"], model=MODEL
    )
    obj, _, _ = client.chat_json_with_stats(
        "Return just a JSON object with action set to finish and summary set to the supplied code.",
        f"Copy this code exactly into summary: {marker}",
        max_tokens=1024,
        agent_id="native_smoke",
        reasoning_effort="high",
    )
    if obj != {"action": "finish", "summary": marker}:
        raise ValueError("Native receipt mismatch")


def freehand(endpoint, folder, marker):
    completed = []

    def event(kind, data):
        record(folder, "sessions", kind, session="reader", data=data)
        if kind == "tool_end":
            completed.append(kind)

    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        path = Path(tmp)
        (path / "receipt.txt").write_text(marker)
        (path / "receipt.txt").chmod(0o444)
        status = launch(
            path,
            1000000 + secrets.randbelow(100000000),
            "Use the Bash tool once to execute exactly cat ../receipt.txt in your working directory. "
            "Return only the short receipt code from stdout. Do not use any other command.",
            path / "unused",
            event,
            lambda proc: None,
            "reader",
            endpoint,
        )
    if not completed or status == "error":
        raise RuntimeError("FreeHand did not execute the read")
    with gzip.open(folder / "history/traffic.jsonl.gz", "rt") as stream:
        replies = [r["body"] for r in map(json.loads, stream) if r["event"] == "response"]
    if marker not in (replies[-1]["choices"][0]["message"].get("content") or ""):
        raise ValueError("FreeHand did not return the receipt")


def swarm(endpoint, folder, marker):
    accepted = []

    def confirm(receipt: str):
        """Confirm the exact code from the last tool output."""
        accepted.append(receipt)
        return "recorded"

    reviewer = Agent(
        name="reviewer",
        model=MODEL,
        functions=[confirm],
        instructions="Call confirm once with the exact code returned by inspect_receipt.",
    )

    def inspect_receipt():
        """Read the receipt code and hand off to the reviewer."""
        return Result(value=marker, agent=reviewer)

    active = Agent(
        name="scout",
        model=MODEL,
        functions=[inspect_receipt],
        instructions="Call inspect_receipt once to obtain a code and transfer control.",
    )
    messages = [
        {
            "role": "user",
            "content": "Inspect the receipt and have the reviewer confirm its code via tools.",
        }
    ]
    for actor, role in (("scout", "worker"), ("reviewer", "verifier")):
        if active.name != actor:
            raise RuntimeError("Swarm handoff failed")
        adapter = Completion(actor, role, endpoint)
        try:
            response = Swarm(client=SimpleNamespace(chat=SimpleNamespace(completions=adapter))).run(
                agent=active, messages=messages, max_turns=1
            )
        finally:
            adapter.client.close()
        messages.extend(response.messages)
        active = response.agent
        record(folder, "sessions", "turn", actor=actor, messages=response.messages)
    if accepted != [marker]:
        raise ValueError("Swarm reviewer receipt mismatch")


def run(key, root, providers=("r0", "freehand", "swarm")):
    if not key:
        raise ValueError("DeepSeek credential required")
    tasks = {"r0": (native, 1), "freehand": (freehand, 2), "swarm": (swarm, 2)}
    service = dict(
        OPENAI_MODEL=MODEL, OPENAI_API_KEY=key, OPENAI_BASE_URL="https://api.deepseek.com"
    )
    report = {}
    for name in dict.fromkeys(providers):
        check, limit = tasks[name]
        folder = Path(root) / name
        folder.mkdir(mode=0o700, parents=True)
        meter = SmokeMeter(folder, limit)
        ok = False
        try:
            with solver_gateway(service, name, "high", meter) as endpoint:
                check(endpoint, folder, secrets.token_hex(6))
            ok = True
        finally:
            budget = meter.finish()
            log = folder / "api.jsonl"
            rows = list(map(json.loads, log.read_text().splitlines())) if log.exists() else []
            calls = sum(r["valid_calls"] for r in rows)
            passed = (
                ok
                and bool(rows)
                and budget["valid"]
                and not budget["missing_usage"]
                and len(rows) == budget["settled_attempts"]
                and not any(r["dsml"] or r["blank"] or r["finish"] == "length" for r in rows)
                and calls == sum(r["tool_calls"] for r in rows)
                and calls >= {"r0": 0, "freehand": 1, "swarm": 2}[name]
            )
            report[name] = dict(
                passed=passed,
                requests=len(rows),
                tools=calls,
                models=[r["model"] for r in rows],
                finish=[r["finish"] for r in rows],
                dsml=sum(r["dsml"] for r in rows),
                missing=budget["missing_usage"],
                tokens=budget["charged_tokens"] if not budget["missing_usage"] else None,
            )
            (Path(root) / "report.json").write_text(json.dumps(report, indent=2))
            print(name, json.dumps(report[name]), flush=True)
        if not passed:
            raise RuntimeError(f"Invalid smoke result for {name}")
    return report
