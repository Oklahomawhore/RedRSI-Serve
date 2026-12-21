"""G6 runs the official Swarm SDK in-process with restricted, explicit tool functions."""

import concurrent.futures as cf
import threading
from types import SimpleNamespace

from openai import RateLimitError

from ...history import record
from ..inbox import Inbox
from .admission import Admissions, Registry
from .client import Completion
from .policy import TOPICS
from .team import Lane

TEAMS = tuple(TOPICS)
ROLES = ("scout", "builder", "reviewer")


class SwarmInbox(Inbox):
    def dispatch(self, op, data):
        actor, args = data["actor"], data["args"]
        if actor not in self.active or not isinstance(args, dict):
            raise ValueError("Unknown actor or arguments")
        args = dict(args)  # Do not mutate a draft shared across lanes.
        if op == "event":
            kind = args["kind"]
            self.event(actor, kind, args.get("id", ""))
            record(self.folder, "sessions", kind, actor=actor, session=actor, data=args)
            return True
        if op not in ("status", "profile", "result", "probe", "share", "submit"):
            raise ValueError("Unsupported tool")
        if op == "submit":
            if not actor.endswith("_reviewer"):
                raise ValueError("Only a reviewer can admit a candidate")
            if args.pop("base", None) != self.board.current_commit:
                raise ValueError("Base changed, refresh status and review against current source")
        result = self.serve(actor, "global_coordinator", op, args)
        record(
            self.folder,
            "controller",
            op,
            actor=actor,
            session=actor,
            payload=args,
            result=result,
        )
        return result

    def run(self):
        self.active = {a + "_" + r for a in TEAMS for r in ROLES} | {"selector"}
        run_teams(self.dispatch, self.endpoint, self.cancel_workers)


def run_teams(dispatch, endpoint, stop):
    def rpc(actor, op, args):
        if stop.is_set():
            raise cf.CancelledError("Swarm stopped")
        return dispatch(op, dict(actor=actor, args=args))

    clients = {}

    def get_client(actor, role):
        if actor not in clients:
            adapter = Completion(actor, role, endpoint)
            clients[actor] = SimpleNamespace(chat=SimpleNamespace(completions=adapter))
            rpc(actor, "event", dict(kind="session", role=role))
        return clients[actor]

    registry = Registry()
    admissions = Admissions(rpc, get_client)
    selector = threading.Thread(target=admissions.run, daemon=True)
    selector.start()
    try:
        with cf.ThreadPoolExecutor(max_workers=4) as pool:
            jobs = [pool.submit(Lane(t, rpc, registry, admissions, get_client).run) for t in TOPICS]
            for job in cf.as_completed(jobs):
                try:
                    job.result()
                except Exception:
                    stop.set()
                    raise
    except RateLimitError as exc:
        if "arm token budget closed" not in str(exc):
            raise
    finally:
        admissions.end.set()
        selector.join(timeout=5)
        for client in clients.values():
            client.chat.completions.client.close()
