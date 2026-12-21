"""Crash-resilient exports of the visible solver conversation and tool events."""

import gzip
import hashlib
import json
import os
import re
import threading
import time
import zipfile
from pathlib import Path

_LOCK = threading.Lock()
_PRIVATE = {
    "reasoning_content",
    "reasoning",
    "reasoning_details",
    "thinking_content",
    "chain_of_thought",
    "authorization",
    "api_key",
    "access_token",
    "refresh_token",
    "password",
    "cookie",
    "set-cookie",
}
_TOKEN = re.compile(r"(?i)\bbearer\s+[\w.~/+=-]{10,}|\bsk-[a-z0-9_-]{12,}|\bAIza[\w-]{20,}")
_ASSIGN = re.compile(
    r"""(?i)(\b(?:[a-z_]*api[_-]?key|password|authorization|access_token|refresh_token)\b["']?\s*[:=]\s*["']?)[^\s"',;}{]{8,}"""
)


def redact(value, secrets=()):
    if isinstance(value, dict):
        return {
            key: redact(item, secrets) for key, item in value.items() if key.lower() not in _PRIVATE
        }
    if isinstance(value, (tuple, list)):
        return [redact(item, secrets) for item in value]
    if isinstance(value, str):
        for secret in secrets:
            if secret:
                value = value.replace(secret, "[REDACTED]")
        value = re.sub(r"(?is)<think>.*?(?:</think>|\Z)", "[REDACTED]", value)
        return _ASSIGN.sub(r"\1[REDACTED]", _TOKEN.sub("[REDACTED]", value))
    return value


def record(folder, stream, event, **fields):
    if folder is None:
        return
    secrets = [
        os.environ.get(k) for k in ("DEEPSEEK_API_KEY", "OPENAI_API_KEY", "FREEHAND_GATEWAY_KEY")
    ]
    data = redact(dict(ts_ns=time.time_ns(), event=event, **fields), secrets)
    raw = (json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
    packed = gzip.compress(raw, compresslevel=3)
    with _LOCK:
        directory = Path(folder) / "history"
        directory.mkdir(mode=0o700, exist_ok=True)
        with (directory / (stream + ".jsonl.gz")).open("ab") as handle:
            handle.write(packed)


def archive(batch, arms):
    """No raw session directories, auth headers, or arbitrary run files enter the archive."""
    manifest = {
        "schema": 1,
        "scope": "Visible API conversations, tools and controller feedback. "
        "Private reasoning and credentials excluded.",
        "files": {},
    }
    target = batch / "conversations.zip"
    with zipfile.ZipFile(target.with_suffix(".partial"), "w", allowZip64=True) as output:
        for folder in [
            batch / "pilot/smoke",
            *(batch / "pilot" / a for a in arms),
            *(batch / a for a in arms),
        ]:
            tickets, replies = set(), set()
            for stream in ("traffic", "sessions", "controller"):
                file = folder / "history" / (stream + ".jsonl.gz")
                if not file.exists():
                    if stream == "traffic" or (stream == "sessions" and folder.name != "R0"):
                        raise RuntimeError(f"Missing conversation file: {file}")
                    continue
                count = 0
                with gzip.open(file, "rt", encoding="utf8") as src:
                    for line in src:
                        row = json.loads(line)
                        count += 1
                        if stream == "traffic":
                            found = tickets if row["event"] == "request" else replies
                            if row["ticket"] in found:
                                raise RuntimeError("Duplicate history ticket")
                            found.add(row["ticket"])
                name = file.relative_to(batch).as_posix()
                with file.open("rb") as src:
                    checksum = hashlib.file_digest(src, "sha256").hexdigest()
                manifest["files"][name] = {"rows": count, "sha256": checksum}
                output.write(file, name)
            expected = json.loads((folder / "budget.json").read_bytes())["settled_attempts"]
            if tickets != replies or tickets != set(range(1, expected + 1)):
                raise RuntimeError(f"History does not reconcile with meter: {folder}")
            for filename in ("budget_events.jsonl", "api.jsonl", "events.jsonl"):
                file = folder / filename
                if file.is_file():
                    output.write(
                        file,
                        file.relative_to(batch).as_posix(),
                        compress_type=zipfile.ZIP_DEFLATED,
                    )
        output.writestr("manifest.json", json.dumps(manifest, indent=2))
        output.write(batch / "protocol.json", "protocol.json")
    with zipfile.ZipFile(target.with_suffix(".partial")) as z:
        if z.testzip() is not None:
            raise RuntimeError("Bad conversation archive")
    target.with_suffix(".partial").replace(target)
    with target.open("rb") as src:
        checksum = hashlib.file_digest(src, "sha256").hexdigest()
    (batch / "conversations.sha256").write_text(checksum + "  " + target.name + "\n")
    print("Conversation archive", target.name, target.stat().st_size, checksum, flush=True)
