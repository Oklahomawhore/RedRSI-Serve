"""Event-driven G6 control. Native scheduling owns all measurement and rollback."""

import concurrent.futures as cf
import json
from collections import deque
from pathlib import Path

from openai import RateLimitError

from ...history import record
from ..inbox import Inbox
from .admission import Registry, ResearchTask, normalize
from .client import Completion
from .policy import COORDINATOR, INITIAL_PARALLELISM, OPERATORS, PLANNING_SHARE
from .team import compact, decide, operate


class SwarmInbox(Inbox):
    def dispatch(self, actor, op, args):
        if actor not in self.active or not isinstance(args, dict):
            raise ValueError("Unknown participant or arguments")
        args = dict(args)
        if op == "event":
            self.event(actor, args["kind"], args.get("id", args.get("task_id", "")))
            record(self.folder, "sessions", args["kind"], actor=actor, session=actor, data=args)
            return True
        if actor == COORDINATOR:
            if op not in ("status", "profile", "request_profile", "current_commit"):
                raise ValueError("Only an operator may submit work")
        elif op not in ("probe", "submit", "result"):
            raise ValueError("Operator tool not allowed")
        if op == "current_commit":
            return self.board.current_commit
        if op in ("probe", "submit") and args.pop("base", None) != self.board.current_commit:
            raise ValueError("Stale task. Return blocked for re-planning.")
        if op == "request_profile":
            result = self.scheduler.request_profile()
        else:
            result = self.serve(actor, "global_coordinator", op, args)
        record(
            self.folder, "controller", op, actor=actor, session=actor, payload=args, result=result
        )
        return result

    def run(self):
        self.active = set(OPERATORS) | {COORDINATOR}
        planner = ResearchPlan(self.dispatch, self.endpoint, self.cancel_workers, self.folder)
        try:
            planner.run()
        finally:
            planner.close()


class ResearchPlan:
    """One owner of the plan, backlog and active jobs. Operators communicate via Futures."""

    def __init__(self, rpc, endpoint, stop, folder, *, objective=""):
        self.rpc, self.endpoint, self.stop = rpc, endpoint, stop
        self.folder = Path(folder)
        self.objective = objective
        self.registry = Registry()
        self.clients = {}
        self.jobs = {}
        self.queue = []
        self.recent = deque(maxlen=16)
        self.seq = 0
        self.parallelism = INITIAL_PARALLELISM
        self.finishing = False
        self.snapshot = {}
        self.version = ""
        self.last_plan = ""
        self.profile = {}
        self.signals = ["start"]

    def client(self, actor):
        if actor not in self.clients:
            role = "coordinator" if actor == COORDINATOR else "worker"
            self.clients[actor] = Completion(actor, role, self.endpoint)
            self.rpc(actor, "event", dict(kind="session", role=role))
        return self.clients[actor]

    def close(self):
        for adapter in self.clients.values():
            adapter.client.close()

    def emit(self, kind, **fields):
        self.rpc(COORDINATOR, "event", dict(kind=kind, **fields))

    def budget(self):
        return json.loads((self.folder / "budget.json").read_text())

    def refresh(self):
        self.snapshot = self.rpc(COORDINATOR, "status", {})
        current = self.snapshot["current_commit"]
        if current != self.version:
            if self.version:
                self.cancel({t.id for t in self.tasks()}, "revision changed")
                self.signals.append("accepted revision changed")
            self.version = current
        self.profile = self.rpc(COORDINATOR, "profile", {})
        self.emit(
            "profile_read",
            source_commit=self.profile.get("source_commit"),
            current_commit=self.version,
        )

    def tasks(self):
        return [*self.jobs.values(), *self.queue]

    def cancel(self, ids, reason):
        for t in self.tasks():
            if t.id in ids and not t.cancelled.is_set():
                t.cancelled.set()
                self.emit("task_cancelled", task_id=t.id, reason=reason)
        self.queue = [t for t in self.queue if not t.cancelled.is_set()]

    def apply(self, decision):
        self.last_plan = decision["reason"]
        self.cancel(set(decision["cancel"]), self.last_plan)
        if decision["finish"]:
            self.finishing = True
            self.cancel({t.id for t in self.tasks()}, self.last_plan)
            self.emit("finish", reason=self.last_plan)
            return
        if decision["refresh_profile"]:
            self.emit("profile_requested", status=self.rpc(COORDINATOR, "request_profile", {}))
        if self.seq:
            self.parallelism = decision["parallelism"]
        else:
            self.parallelism = min(INITIAL_PARALLELISM, decision["parallelism"])
        active = {normalize(t.target) for t in self.tasks() if not t.cancelled.is_set()}
        for item in sorted(decision["tasks"], key=lambda x: x["priority"]):
            key = normalize(item["target"])
            if key in active or len(self.queue) >= 22:
                self.emit("task_skipped", target=item["target"])
                continue
            active.add(key)
            self.seq += 1
            task = ResearchTask(f"T{self.seq:04d}", self.version, **item)
            self.queue.append(task)
            self.emit("planned", task_id=task.id, task=task.summary())
        self.queue.sort(key=lambda t: t.priority)

    def replan(self, budget):
        context = dict(
            events=self.signals,
            previous_plan=self.last_plan,
            objective=self.objective
            or "Optimize verified throughput; investigate supported launch options and operators.",
            state={k: v for k, v in self.snapshot.items() if k != "source"},
            profile=compact(self.profile, 4800),
            tasks=[t.summary() for t in self.tasks()],
            results=list(self.recent),
            parallelism=self.parallelism,
            max_operators=len(OPERATORS),
            budget={
                k: budget.get(k)
                for k in ("limit", "remaining_tokens", "role_tokens", "crossed_targets")
            },
            planning_target=int(budget["limit"] * PLANNING_SHARE),
        )
        decision = decide(self.client(COORDINATOR), context, self.emit)
        self.signals.clear()
        self.apply(decision)

    def dispatch(self, pool):
        busy = {t.actor for t in self.jobs.values()}
        for actor in OPERATORS:
            if not self.queue or len(self.jobs) >= self.parallelism:
                break
            if actor in busy:
                continue
            task = self.queue.pop(0)
            task.actor = actor
            self.emit("assigned", task_id=task.id, task=task.summary())
            job = pool.submit(
                operate, task, self.snapshot, self.client(actor), self.rpc, self.registry, self.stop
            )
            self.jobs[job] = task

    def collect(self):
        ready, _ = cf.wait(self.jobs, timeout=5, return_when=cf.FIRST_COMPLETED)
        for job in ready:
            task = self.jobs.pop(job)
            try:
                result = job.result()
            except RateLimitError as exc:
                if "arm token budget closed" not in str(exc):
                    raise
                result = dict(status="budget_closed")
            summary = dict(task=task.id, target=task.target, base=task.base, **result)
            self.recent.append(summary)
            self.signals.append(result["status"])
            self.emit("task_done", task_id=task.id, result=summary)

    def run(self):
        idle = 0
        checkpoints = []
        with cf.ThreadPoolExecutor(max_workers=len(OPERATORS)) as pool:
            try:
                while not self.stop.is_set():
                    budget = self.budget()
                    if budget["stop_reason"] or self.finishing:
                        self.cancel({t.id for t in self.tasks()}, "closed")
                        if not self.jobs:
                            break
                        self.collect()
                        continue
                    if budget["crossed_targets"] != checkpoints:
                        self.signals.append("checkpoint")
                        checkpoints = budget["crossed_targets"]
                    if (
                        not self.signals
                        and self.rpc(COORDINATOR, "current_commit", {}) != self.version
                    ):
                        self.signals.append("new version")
                    if self.signals:
                        self.refresh()
                        planning = budget.get("role_tokens", {}).get("coordinator", 0)
                        # Draw down queued research before borrowing from the operator share.
                        need_plan = not self.tasks() or not self.seq or "checkpoint" in self.signals
                        if need_plan or (
                            not self.queue
                            and len(self.jobs) < self.parallelism
                            and planning < budget["limit"] * PLANNING_SHARE
                        ):
                            try:
                                self.replan(budget)
                            except RateLimitError as exc:
                                if "arm token budget closed" not in str(exc):
                                    raise
                                self.finishing = True
                            if self.finishing:
                                continue
                        else:
                            self.signals.clear()
                    self.dispatch(pool)
                    if self.jobs:
                        idle = 0
                        self.collect()
                    else:
                        idle += 1
                        if idle >= 3:
                            raise RuntimeError(
                                "No actionable research plan after three idle events"
                            )
                        self.signals.append("No tasks active. Assign specific work or finish.")
            finally:
                for task in self.tasks():
                    task.cancelled.set()
