"""Real Swarm turns for the planner and a task-scoped operator."""

import json
import time
from functools import wraps
from pathlib import Path
from types import SimpleNamespace

from ...config import MODEL
from ...vendor.swarm import Agent, Swarm
from .admission import validate_plan
from .policy import MAX_TURNS, OPERATOR, PLANNER


def compact(value, limit=4000):
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[:limit] + " [truncated]"


def turn(adapter, actor, instructions, tools, messages):
    client = SimpleNamespace(chat=SimpleNamespace(completions=adapter))
    agent = Agent(
        name=actor,
        model=MODEL,
        parallel_tool_calls=False,
        instructions=instructions,
        functions=tools,
    )
    return Swarm(client=client).run(agent=agent, messages=messages, max_turns=1).messages


def decide(adapter, context, emit):
    decision = None

    def plan(
        tasks: list,
        cancel: list,
        parallelism: int,
        refresh_profile: bool,
        finish: bool,
        reason: str,
    ):
        """Assign tasks, cancel IDs, change concurrency, request profiling or finish.
        Pass [] for no tasks or cancellations. Each task contains target, brief and priority."""
        nonlocal decision
        try:
            decision = validate_plan(tasks, cancel, parallelism, refresh_profile, finish, reason)
        except ValueError as exc:
            return str(exc)
        return "plan recorded"

    messages = [{"role": "user", "content": json.dumps(context, ensure_ascii=False, default=str)}]
    for _ in range(2):
        emit("model_call")
        result = turn(adapter, "coordinator", PLANNER, [plan], messages)
        if decision is not None:
            emit("tool_end", tool="plan", decision=decision)
            return decision
        if len(result) >= 2:
            messages.extend(result)
        messages.append(
            {"role": "user", "content": "Correct the invalid plan. Call plan exactly once."}
        )
    raise RuntimeError("Coordinator did not return a valid plan")


def operate(task, snapshot, adapter, rpc, registry, stop):
    """A worker can only submit on its assigned revision. Drain all admitted tickets."""
    actor, source = task.actor, Path(snapshot["source"]).resolve()
    outcome = None
    seen = set()
    submitted = 0

    def emit(kind, **kw):
        rpc(actor, "event", dict(kind=kind, task_id=task.id, **kw))

    def cancelled():
        return stop.is_set() or task.cancelled.is_set()

    def wait_for(ticket):
        deadline = time.monotonic() + 1200
        while not stop.is_set() and time.monotonic() < deadline:
            row = rpc(actor, "result", dict(id=ticket, wait=True))
            if not row.get("pending"):
                return row
        raise TimeoutError(f"Missing scheduler receipt for {ticket}")

    def search(text: str, path_filter: str = ""):
        """Search committed files for literal text and optionally filter by path."""
        if len(text) < 3:
            return "Use at least three characters"
        hits = []
        for p in source.rglob("*"):
            rel = p.relative_to(source).as_posix()
            if path_filter not in rel or p.suffix not in (".py", ".cu", ".cuh", ".cpp", ".h"):
                continue
            if not p.is_file() or p.is_symlink():
                continue
            for n, line in enumerate(p.read_text(errors="replace").splitlines(), 1):
                if text.casefold() in line.casefold():
                    hits.append(f"{rel}:{n} {line[:170]}")
                    if len(hits) == 18:
                        return compact(hits)
        return compact(hits)

    def read(path: str, start: int, count: int = 60):
        """Read up to 120 committed source lines, one based."""
        p = (source / path).resolve()
        if not p.is_relative_to(source) or not p.is_file() or start < 1 or count < 1:
            return "Invalid source path or range"
        return compact(
            "".join(
                p.read_text(errors="replace").splitlines(True)[
                    start - 1 : start - 1 + min(count, 120)
                ]
            ),
            8500,
        )

    def probe(spec: dict):
        """Native operator_compare microbenchmark with a complete operator probe spec."""
        return compact(wait_for(rpc(actor, "probe", dict(spec, base=task.base))["id"]))

    def blocked(reason: str):
        """Report an actionable blocker to the coordinator."""
        nonlocal outcome
        outcome = dict(status="blocked", reason=reason[:800])
        return "recorded"

    def submit_patch(target_scope: str, hypothesis: str, launch_updates: dict, edits: list):
        """Return a PatchRequest to the native scheduler for measurement."""
        nonlocal submitted, outcome
        draft = dict(
            target_scope=target_scope,
            hypothesis=hypothesis,
            launch_updates=launch_updates,
            edits=edits,
        )
        if not (edits or launch_updates) or len(json.dumps(draft)) > 24000:
            return "Provide a nonempty patch below 24000 characters"
        key = registry.admit(task.base, draft)
        if not key:
            return "Duplicate candidate on this revision. Change it or report blocked."
        try:
            ticket = rpc(actor, "submit", dict(draft, base=task.base))["id"]
        except ValueError:
            registry.release(key)
            raise
        submitted += 1
        emit("gpu_ticket", id=ticket)
        row = wait_for(ticket)
        verdict = {k: row.get(k) for k in ("accepted", "reject_reason", "apply_mode", "git_commit")}
        verdict["reject_reason"] = compact(verdict["reject_reason"] or "", 800)
        emit("receipt", id=ticket, verdict=verdict)
        if "rate gate" in verdict["reject_reason"].lower():
            registry.release(key)
        if verdict["accepted"] or submitted >= 2 or cancelled():
            outcome = dict(
                status="accepted" if verdict["accepted"] else "rejected", ticket=ticket, **verdict
            )
        return compact(verdict) + " Repair only with new evidence, otherwise call blocked."

    def guarded(fn):
        @wraps(fn)
        def invoke(**kwargs):
            if cancelled():
                return "Task cancelled"
            key = json.dumps([fn.__name__, kwargs], sort_keys=True)
            if key in seen:
                return "Duplicate action. Use previous results."
            seen.add(key)
            try:
                return fn(**kwargs)
            except (ValueError, KeyError, TypeError) as exc:
                return "Check arguments: " + str(exc)[:400]

        return invoke

    lead = {
        "role": "user",
        "content": compact(
            dict(
                task=task.summary(),
                brief=task.brief,
                launch=snapshot.get("current_launch"),
                allowed=snapshot.get("your_allowed_acl"),
            ),
            5200,
        ),
    }
    history = []
    invalid = 0
    for i in range(MAX_TURNS):
        if cancelled():
            return dict(status="cancelled")
        tools = [submit_patch, blocked]
        if i < MAX_TURNS - 2:
            tools.extend([search, read, probe])
        emit("model_call")
        result = turn(
            adapter,
            actor,
            OPERATOR,
            [guarded(fn) for fn in tools],
            [lead] + [m for pair in history[-5:] for m in pair],
        )
        if len(result) < 2:
            invalid += 1
            if invalid >= 3:
                break
            history.append([dict(role="user", content="Use exactly one valid tool call.")])
            continue
        invalid = 0
        history.append(result)
        emit("tool_end", tool=result[-1].get("tool_name", ""))
        if outcome is not None:
            return outcome
    emit("stalled")
    return dict(status="stalled", attempts=submitted)
