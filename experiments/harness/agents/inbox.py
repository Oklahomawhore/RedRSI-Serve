"""The only path from an external harness to the native scheduler."""

import concurrent.futures as cf
import dataclasses
import json
import shutil
import tempfile
import threading
import time
import uuid
from pathlib import Path

from . import receipts
from .candidate import validate_inbox_payload


def export_sources(engine_dir, revision, target):
    """Read the committed tree directly. Do not follow symlinks or export runtime files."""
    import pygit2

    repo = pygit2.Repository(str(engine_dir))

    def copy_tree(tree, dest):
        for obj in tree:
            path = dest / obj.name
            if obj.filemode == pygit2.GIT_FILEMODE_TREE:
                copy_tree(obj, path)
            elif obj.filemode in (
                pygit2.GIT_FILEMODE_BLOB,
                pygit2.GIT_FILEMODE_BLOB_EXECUTABLE,
            ):
                if path.suffix in (".py", ".cpp", ".cuh", ".cu", ".h"):
                    dest.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(obj.data)
                    path.chmod(0o444)

    copy_tree(repo.revparse_single(revision).tree, target)
    if not any(target.rglob("*.py")):
        raise RuntimeError(f"Missing engine Python sources at {revision}")
    for directory in target.rglob("*"):
        if directory.is_dir():
            directory.chmod(0o755)
    target.chmod(0o755)


class Inbox:
    def __init__(self, folder, scheduler, board, *, arm, endpoint):
        self.folder, self.scheduler, self.board = folder, scheduler, board
        self.arm, self.endpoint = arm, endpoint
        self.failure = None
        self.cancel_workers = threading.Event()
        self.lock = threading.RLock()
        self.done = threading.Event()
        self.procs, self.results, self.notes = {}, {}, []
        self.active = set()
        self.root = Path(tempfile.mkdtemp(prefix="fh-", dir="/tmp"))
        self.root.chmod(0o711)
        self.index = 0
        self.source = None

    def event(self, actor, kind, rid=""):
        with self.lock, (self.folder / "events.jsonl").open("a", encoding="utf8") as f:
            print(
                json.dumps(dict(ts=time.time(), actor=actor, event=kind, id=rid)),
                file=f,
            )

    def budget_ended(self):
        try:
            return json.loads((self.folder / "budget.json").read_text()).get("stop_reason") in (
                "budget_exhausted",
                "insufficient_for_next_request",
            )
        except (OSError, ValueError):
            return False

    def snapshot(self):
        # Publish only committed source. Never expose the controller's mutable engine checkout.
        with self.lock:
            rev = self.board.current_commit
            target = self.root / rev
            if self.source != target:
                if not target.exists():
                    staging = Path(tempfile.mkdtemp(dir=self.root))
                    export_sources(self.scheduler.engine.engine_dir, rev, staging)
                    staging.rename(target)
                self.source = target
            return str(target)

    def serve(self, actor, role, operation, data):
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object")
        if operation == "status":
            b = self.board.snapshot_for_agent(role)
            if data.get("detail") in (
                "current_launch",
                "recent_failures",
                "your_allowed_acl",
                "notes",
            ):
                key = data["detail"]
                if key in ("current_launch", "your_allowed_acl") and isinstance(
                    data.get("fields"), list
                ):
                    obj = b.get(key) or {}
                    return {key: {k: obj.get(k) for k in data["fields"][:16] if isinstance(k, str)}}
                return {key: self.notes[-16:] if key == "notes" else b.get(key)}

            def brief(value, size):
                raw = json.dumps(value, ensure_ascii=False, default=str)
                return value if len(raw) <= size else raw[:size] + "…"

            launch = b.get("current_launch") or {}
            return dict(
                source=self.snapshot(),
                notes=brief(self.notes[-4:], 1200),
                current_launch={
                    k: launch[k]
                    for k in (
                        "max_model_len",
                        "enforce_eager",
                        "compilation_config",
                        "speculative_config",
                        "max_num_seqs",
                        "max_num_batched_tokens",
                    )
                    if k in launch
                },
                recent_failures=brief(b.get("recent_failures"), 600),
                your_allowed_acl=brief(b.get("your_allowed_acl"), 700),
                **{k: b.get(k) for k in ("current_commit", "baseline_tok_s", "current_best_tok_s")},
            )
        if operation == "profile":
            report = self.board.profiler_report or {}
            return {
                k: report.get(k)
                for k in (
                    "source_commit",
                    "sample",
                    "hotspots",
                    "stage_waterfall",
                    "capture_status",
                    "profile_error",
                )
            }
        if operation in ("handoff", "share"):
            if self.arm not in ("E12", "G6") or (operation == "handoff" and self.arm != "G6"):
                raise ValueError("Not available in this arm")
            if operation == "handoff" and data.get("to") not in self.active.difference({actor}):
                raise ValueError("Choose another active worker: " + str(sorted(self.active)))
            self.notes.append(dict(actor=actor, operation=operation, note=json.dumps(data)[:1800]))
            self.event(actor, operation)
            return "published"
        if operation == "result":
            owner, future = self.results[data["id"]]
            if owner != actor:
                raise ValueError("Different worker")
            if data.get("wait") and not future.done():
                cf.wait([future], timeout=45)
            if not future.done():
                return {"pending": True}
            value = future.result()
            self.event(actor, "result_received", data["id"])
            return dataclasses.asdict(value) if dataclasses.is_dataclass(value) else value
        if operation not in ("probe", "submit"):
            raise ValueError("Unsupported operation")
        rid = uuid.uuid4().hex
        if operation == "probe":
            future = self.scheduler.submit_probe(actor, role, data)
        else:
            data.update(req_id=rid, agent_id=actor, role=role)
            if set(data) - {
                "req_id",
                "agent_id",
                "role",
                "target_scope",
                "hypothesis",
                "edits",
                "launch_updates",
                "env_updates",
                "schema_version",
            }:
                raise ValueError("Unexpected candidate field")
            ok, message, req = validate_inbox_payload(data)
            if not ok:
                raise ValueError(message)
            for edit in req.edits:
                path = Path(edit.file_path)
                if path.is_absolute() or ".." in path.parts or not edit.search_code:
                    raise ValueError("Use relative paths and exact nonempty search_code")
            if self.arm == "G6":
                self.event(actor, "selected", rid)
            future = self.scheduler.submit(req)
            self.event(actor, "submitted", rid)
            receipts.track(self, actor, rid, future, data)
        self.results[rid] = (actor, future)
        self.event(actor, operation, rid)
        return {"id": rid}

    def run(self):
        raise NotImplementedError

    def _supervise(self):
        try:
            self.run()
            receipts.wait_receipts(self)
            if not self.done.is_set():
                self.board.request_manual_stop(f"{self.arm} sessions finished")
        except Exception as exc:
            if not self.done.is_set():
                self.failure = exc
                self.done.set()

    def start(self):
        self.thread = threading.Thread(target=self._supervise, name=self.arm, daemon=True)
        self.thread.start()

    def check(self):
        if self.failure is not None:
            raise self.failure

    def stop(self):
        with self.lock:
            self.done.set()
            self.cancel_workers.set()
            for proc in self.procs.values():
                if proc.poll() is None:
                    proc.terminate()
        self.thread.join(timeout=10)
        if not self.thread.is_alive():
            shutil.rmtree(self.root)
