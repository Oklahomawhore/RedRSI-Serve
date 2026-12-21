"""Task identity and admission rules. No model or GPU access."""

import hashlib
import json
import threading
from dataclasses import dataclass, field

from .policy import OPERATORS


@dataclass
class ResearchTask:
    id: str
    base: str
    target: str
    brief: str
    priority: int
    actor: str = ""
    cancelled: threading.Event = field(default_factory=threading.Event)

    def summary(self):
        return dict(
            id=self.id,
            target=self.target,
            brief=self.brief[:300],
            priority=self.priority,
            actor=self.actor,
            base=self.base,
        )


def normalize(value):
    return " ".join(value.casefold().split())


def validate_plan(tasks, cancel, parallelism, refresh_profile, finish, reason):
    """Validate the entire decision before mutating the running queue."""
    if not 1 <= parallelism <= len(OPERATORS) or not reason.strip():
        raise ValueError("Provide parallelism between 1 and 11 and a reason")
    if len(tasks) > 22 or (finish and tasks):
        raise ValueError("Use up to 22 tasks or finish without new tasks")
    if not all(isinstance(t, str) for t in cancel):
        raise ValueError("Cancel by task ID")
    for item in tasks:
        if not isinstance(item, dict) or set(item) != {"target", "brief", "priority"}:
            raise ValueError("Each task needs target, brief and priority")
        if type(item["priority"]) is not int or item["priority"] not in (0, 1, 2):
            raise ValueError("Invalid priority")
        for key, size in (("target", 180), ("brief", 1600)):
            if not isinstance(item[key], str) or not item[key].strip() or len(item[key]) > size:
                raise ValueError(f"Invalid {key}")
    return dict(
        tasks=tasks,
        cancel=cancel,
        parallelism=parallelism,
        refresh_profile=refresh_profile,
        finish=finish,
        reason=reason[:800],
    )


class Registry:
    """Suppress identical patches against the same source revision across all operators."""

    def __init__(self):
        self.lock = threading.Lock()
        self.fingerprints = set()

    def admit(self, base, draft):
        data = [base, draft["edits"], draft["launch_updates"]]
        key = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
        with self.lock:
            if key in self.fingerprints:
                return None
            self.fingerprints.add(key)
            return key

    def release(self, key):
        with self.lock:
            self.fingerprints.discard(key)
