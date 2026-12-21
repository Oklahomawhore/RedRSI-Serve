"""Shared versioned claims, duplicate filtering and selector queue."""

import concurrent.futures as cf
import hashlib
import json
import queue
import threading
import time

from ...config import MODEL
from ...vendor.swarm import Agent, Swarm
from .policy import RULES


class Registry:
    """Version-scoped leases and candidate deduplication shared by all four teams."""

    def __init__(self):
        self.lock = threading.Lock()
        self.claims = {}
        self.fingerprints = set()

    def take(self, base, topic, owner):
        with self.lock:
            key = (base, " ".join(topic.casefold().split()))
            current, expiry = self.claims.get(key, ("", 0))
            if current != owner and expiry > time.monotonic():
                return False
            self.claims[key] = owner, time.monotonic() + 240
            return True

    def admit(self, base, draft):
        payload = {k: draft.get(k) for k in ("edits", "launch_updates")}
        digest = hashlib.sha256(json.dumps([base, payload], sort_keys=True).encode()).hexdigest()
        with self.lock:
            if digest in self.fingerprints:
                return None
            self.fingerprints.add(digest)
            return digest

    def release(self, key):
        with self.lock:
            self.fingerprints.discard(key)


def choose(drafts, send, client):
    """Give approved contemporaneous alternatives to the upstream Swarm runtime."""
    picks = []

    def select(index: int, reason: str):
        """Choose a single candidate by zero-based index and explain the tradeoff."""
        if 0 <= index < len(drafts):
            picks.append(index)
            send(
                "selector",
                "event",
                dict(kind="choice", index=index, reason=reason[:600]),
            )
        return "recorded"

    agent = Agent(
        name="selector",
        model=MODEL,
        parallel_tool_calls=False,
        functions=[select],
        instructions=RULES
        + "\nCall select once. Prefer independent evidence, expected benefit and low risk.",
    )
    Swarm(client=client).run(agent, [{"role": "user", "content": json.dumps(drafts)}], max_turns=1)
    if not picks:
        send("selector", "event", dict(kind="fallback_fifo"))
    return picks[0] if picks else 0


class Admissions:
    def __init__(self, send, get_client, window=2.0):
        self.send, self.get_client, self.window = send, get_client, window
        self.pending = queue.Queue()
        self.end = threading.Event()

    def request(self, actor, draft):
        fut = cf.Future()
        self.pending.put((actor, draft, fut))
        return fut.result(timeout=900)

    def serve_batch(self, items):
        try:
            win = 0
            if len(items) > 1:
                win = choose(
                    [d for _, d, _ in items],
                    self.send,
                    self.get_client("selector", "aggregator"),
                )
            for i, (actor, draft, future) in enumerate(items):
                if i != win:
                    self.send(actor, "event", dict(kind="deferred"))
                    future.set_result({"deferred": True})
            actor, draft, future = items[win]
            future.set_result(self.send(actor, "submit", draft))
        except Exception as exc:
            for _, _, fut in items:
                if not fut.done():
                    fut.set_exception(exc)

    def run(self):
        while not self.end.is_set() or not self.pending.empty():
            try:
                items = [self.pending.get(timeout=0.2)]
            except queue.Empty:
                continue
            until = time.monotonic() + self.window
            while len(items) < 3 and time.monotonic() < until:
                try:
                    items.append(self.pending.get(timeout=max(0, until - time.monotonic())))
                except queue.Empty:
                    break
            self.serve_batch(items)
