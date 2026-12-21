"""Keep engine and gateway failure details on the original Python traceback."""

import traceback
from pathlib import Path

from .history import redact


def safe_text(value, secrets=()):
    if isinstance(value, bytes):
        value = value.decode(errors="replace")
    lines = redact(value, secrets).splitlines()
    hidden = (
        "api_key",
        "secret",
        "password",
        "authorization",
        "reasoning_content",
        "token=",
    )
    return "\n".join(line for line in lines if not any(word in line.lower() for word in hidden))


def gateway_trace(exc, provider, actor, secrets):
    # No locals, HTTP headers, message bodies or credential-bearing URLs.
    frames = traceback.format_tb(exc.__traceback__)
    return safe_text(
        f"{provider} session={actor}\n{''.join(frames)}{type(exc).__name__}: {exc}",
        secrets,
    )


def add_log_context(exc, folder):
    """Never let a missing or rotating engine log hide the first failure."""
    exc.add_note(f"Run directory: {folder}")
    for name in ("stdout", "stderr"):
        captured = getattr(exc, name, None)
        if isinstance(captured, (str, bytes)) and captured:
            exc.add_note(f"{name}\n{safe_text(captured)}")
    try:
        paths = sorted(Path(folder).rglob("engine-*.log"), key=lambda p: p.stat().st_mtime)
        for path in paths[-2:]:
            with path.open("rb") as stream:
                stream.seek(max(0, path.stat().st_size - 131072))
                detail = safe_text(stream.read())
            # Preserve chained worker exceptions and omit uneventful startup output.
            start = detail.find("Traceback (most recent call last)")
            excerpt = detail[start:] if start >= 0 else "\n".join(detail.splitlines()[-60:])
            exc.add_note(f"{path}\n{excerpt}")
    except OSError as problem:
        exc.add_note(f"Unable to read engine logs: {problem}")
