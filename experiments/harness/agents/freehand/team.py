"""E12 and G1 session orchestration. The CLI owns reasoning, tools and history."""

import concurrent.futures as cf
import json
import os
import shutil
import socketserver
import threading
import uuid
from pathlib import Path

from ...history import record
from ..inbox import Inbox
from .client import FreeHandError, launch
from .policy import FREEHAND_TASK

FOCUS = {
    "schedule": ("batch admission", "chunked prefill and cache", "async scheduling"),
    "model_layer": ("W8A8 GEMM", "norm and quantization", "logits and sampling"),
    "kernel_attn": ("GDN recurrence", "attention and KV cache", "RoPE and prefill"),
    "spec_graph": (
        "CUDA graph execution",
        "compile fusion",
        "runtime overhead and MTP",
    ),
}


def roster(arm):
    if arm in ("G1", "smoke"):
        return [("general", "global_coordinator", "independent full-stack search")]
    if arm == "E12":
        return [
            (f"{role}_{i}", role, topic)
            for role, topics in FOCUS.items()
            for i, topic in enumerate(topics)
        ]
    raise ValueError(arm)


class Request(socketserver.StreamRequestHandler):
    def handle(self):
        self.request.settimeout(30)
        try:
            op, data = json.loads(self.rfile.readline(2**20))
            result = self.server.dispatch(op, data)
            reply = dict(ok=True, result=result)
        except Exception as exc:
            reply = dict(ok=False, error=type(exc).__name__, detail=str(exc)[:500])
        self.wfile.write((json.dumps(reply, default=str) + "\n").encode())


class FreeHandInbox(Inbox):
    def start(self):
        tool = self.root / "rsi.py"
        shutil.copyfile(Path(__file__).with_name("tools.py"), tool)
        tool.chmod(0o644)
        super().start()

    def session(self, actor, role, task):
        with self.lock:
            if self.done.is_set():
                raise RuntimeError("Controller stopping")
            self.index += 1
            idx = self.index
        uid = 1000000 + int(uuid.uuid4().hex[:7], 16)
        path = self.root / f"a{idx}"
        path.mkdir(mode=0o700)
        sock = self.root / f"s{idx}"
        tool = "python3 " + str(self.root / "rsi.py")
        prompt = (
            f"""You are {actor}. Use Bash and the experiment CLI {tool} OP [json-file or - for stdin].
Read committed engine source at {self.snapshot()}. Work only in your scratch directory.
status returns current source path, permissions, measurements and shared notes. profile returns
short GPU samples. Never divide sample durations by full benchmark time. Keep FULL_AND_PIECEWISE
and eager off. Preserve numerical fidelity. Never access credentials or change the evaluator.
"""
            + task
        )
        prompt += (
            "\nUse this exact CLI for all operations: "
            + tool
            + " OP [argument]. Source: "
            + self.snapshot()
        )

        def dispatch(op, data):
            result = self.serve(actor, role, op, data)
            record(
                self.folder,
                "controller",
                op,
                actor=actor,
                session=session_id,
                payload=data,
                result=result,
            )
            return result

        def register(proc):
            with self.lock:
                self.procs[idx] = proc
                if self.done.is_set():
                    proc.terminate()

        session_id = f"{actor}_{idx}"
        record(
            self.folder,
            "sessions",
            "assignment",
            session=session_id,
            actor=actor,
            task=prompt,
        )

        def observe(kind, event):
            self.event(actor, kind)
            record(
                self.folder,
                "sessions",
                kind,
                session=session_id,
                actor=actor,
                data=event,
            )

        with socketserver.UnixStreamServer(str(sock), Request) as server:
            server.dispatch = dispatch
            os.chown(sock, uid, uid)
            sock.chmod(0o600)
            thread = threading.Thread(target=server.serve_forever, args=(0.1,), daemon=True)
            thread.start()
            try:
                return launch(
                    path,
                    uid,
                    prompt,
                    sock,
                    observe,
                    register,
                    session_id,
                    self.endpoint,
                )
            finally:
                server.shutdown()
                thread.join()
                with self.lock:
                    self.procs.pop(idx, None)

    def worker(self, spec):
        actor, role, topic = spec
        task = f"""Optimize measured output throughput. Focus on {topic}.
Use status and profile, grep or read the relevant source, and test grounded changes.
For fuller status pass {{"detail":"current_launch"}} or recent_failures, your_allowed_acl, notes.
probe accepts probe_kind="operator_compare" with reference_module, reference_symbol, candidate_source
(def candidate), arguments [{{"tensor":{{"shape":[16,128],"dtype":"float16"}}}}] or
{{"value":1}} per scalar. submit accepts {{"target_scope":"module::symbol","hypothesis":"...",
"edits":[{{"file_path":"relative.py","symbol_name":"symbol","search_code":"exact",
"replace_code":"new"}}],"launch_updates":{{}},"env_updates":{{}}}}. Can submit launch changes alone.
Both return an id. Poll result ID until complete and use feedback. Do not repeat failed probes.
Continue while you have testable ideas. End with a brief summary."""
        if self.arm == "E12":
            task += " Use share with a JSON note for new evidence. Consult status before picking a new task."
        if self.arm in ("G1", "E12"):
            task += FREEHAND_TASK
        if self.arm == "smoke":
            task = """Only perform a short smoke test. Use Bash to grep for a Python function and read
ten lines from the matched file. Then use the CLI with probe - and this exact JSON on stdin:
{"probe_kind":"operator_compare","reference_module":"torch","reference_symbol":"relu","candidate_source":"def candidate(x): return torch.clamp_min(x, 0)","arguments":[{"tensor":{"shape":[16,128],"dtype":"float16"}}]}
Poll result ID in a shell loop with sleep 2 while pending. Verify success. Then use submit - with
{"target_scope":"launch","hypothesis":"verify unchanged max_model_len is rejected","launch_updates":{"max_model_len":4096}}
Poll result ID until rejection and finish immediately. For both commands read the id from result.id.
Use one Bash command per stage. No other changes, investigations or tuning."""
        try:
            self.session(actor, role, task)
        finally:
            with self.lock:
                self.active.discard(actor)

    def run(self):
        specs = roster(self.arm)
        self.active = {s[0] for s in specs}
        with cf.ThreadPoolExecutor(len(specs)) as pool:
            jobs = [pool.submit(self.worker, spec) for spec in specs]
            for job in cf.as_completed(jobs):
                try:
                    job.result()
                except Exception as exc:
                    if not isinstance(exc, FreeHandError) or not self.budget_ended():
                        with self.lock:
                            for proc in self.procs.values():
                                if proc.poll() is None:
                                    proc.terminate()
                        raise
