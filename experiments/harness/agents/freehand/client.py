"""Launch upstream FreeHand in print mode, retaining only safe event metadata."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from ...config import MODEL
from ...history import redact


def configure(home, cwd):
    home.mkdir(mode=0o700, exist_ok=True)
    # FreeHand 6c7f58f filters top-level stream out of session.USER_SETTINGS.
    # Its chat provider applies request_extra last. Our gateway drops stream_options.
    from .policy import COMPACTION

    config = dict(
        provider="openai-chat",
        model=MODEL,
        max_output_tokens=32768,
        send_reasoning=True,
        reasoning_effort="high",
        workdir=str(cwd),
        compaction=COMPACTION,
        request_extra={
            "stream": False,
            "thinking": {"type": "enabled"},
            "reasoning_effort": "high",
        },
        shell_environment_policy={
            "inherit": "all",
            "exclude": ["FREEHAND_GATEWAY_KEY"],
        },
    )
    (home / "config.json").write_text(json.dumps(config), encoding="utf8")


def package_path():
    """Only the child sees the optional pip --target directory."""
    target = os.environ.get("RSI_FREEHAND_PACKAGES")
    if not target:
        return ""
    root = Path(target)
    if (
        not root.is_absolute()
        or os.pathsep in target
        or not (root / "freehand" / "__main__.py").is_file()
    ):
        raise ValueError(f"Expected FreeHand packages in an absolute directory: {target}")
    return str(root.resolve())


def command(endpoint):
    return [
        sys.executable,
        "-sP",
        "-m",
        "freehand",
        "--provider",
        "openai-chat",
        "--api-base",
        endpoint,
        "--api-key-env",
        "FREEHAND_GATEWAY_KEY",
        "--model",
        MODEL,
        "--effort",
        "high",
        "-p",
        "-",
        "--json",
    ]


def launch(folder, uid, prompt, socket_path, on_event, register, session, endpoint):
    work = folder / "work"
    work.mkdir()
    home = folder / ".freehand"
    configure(home, work)
    for item in (folder, home, home / "config.json", work):
        os.chown(item, uid, uid)
    env = dict(
        HOME=str(folder),
        FREEHAND_HOME=str(home),
        PATH="/usr/local/bin:/usr/bin:/bin",
        FREEHAND_GATEWAY_KEY=endpoint["OPENAI_API_KEY"],
        RSI_SOCKET=str(socket_path),
        USER="freehand",
        LOGNAME="freehand",
        LANG="C.UTF-8",
        PYTHONPATH=package_path(),
        PYTHONDONTWRITEBYTECODE="1",
    )
    status = None
    with (
        tempfile.TemporaryFile(mode="w+t", encoding="utf-8", errors="replace") as errors,
        subprocess.Popen(
            command(endpoint["OPENAI_BASE_URL"] + "/sessions/" + session),
            cwd=work,
            env=env,
            user=uid,
            group=uid,
            extra_groups=[],
            start_new_session=True,
            text=True,
            encoding="utf8",
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=errors,
        ) as proc,
    ):
        register(proc)
        secrets = [env["FREEHAND_GATEWAY_KEY"]]
        try:
            proc.stdin.write(prompt)
            proc.stdin.close()
            for line in proc.stdout:
                event = json.loads(line)
                kind = event.get("type")
                if kind in (
                    "session",
                    "model_call",
                    "tool_start",
                    "tool_end",
                    "retry",
                    "result",
                ):
                    on_event(kind, event)
                if kind == "result":
                    status = event["status"]
                    if status == "error":
                        raise FreeHandError(
                            redact(str(event.get("error", "session failed")), secrets)
                        )
            if proc.wait() != 0 or status is None:
                raise FreeHandError(f"exit={proc.returncode} status={status}")
        except Exception as exc:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            errors.seek(0)
            detail = redact(errors.read(), secrets)
            exc.add_note(f"FreeHand session={session} cwd={work} exit={proc.returncode}\n{detail}")
            raise
    return status


class FreeHandError(RuntimeError):
    """A sandboxed FreeHand CLI session failed."""
