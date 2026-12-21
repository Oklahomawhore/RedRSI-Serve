"""Loopback-only chat gateway. The upstream key stays in this process."""

import contextlib
import hmac
import json
import secrets
import threading
import urllib.error
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from ..diagnostics import gateway_trace
from .meter import BudgetStop
from .protocol import deepseek_request, observe


def exchange(meter, payload, provider, effort, send, role="", retry=None, actor=None):
    """One client HTTP attempt. send has no internal model retries."""
    maximum = payload["max_tokens"]
    if provider not in ("r0", "freehand", "swarm") or effort != "high":
        raise ValueError("Unsupported provider or effort")
    ticket, cap = meter.reserve(maximum, role, retry)
    usage, error, result = None, "", None
    audit = provider in ("freehand", "r0", "swarm") and meter.folder is not None
    recorded = False
    try:
        body = deepseek_request(dict(payload, max_tokens=cap), provider)
        if provider == "freehand":
            from ..agents.freehand.policy import steer

            body = steer(body, meter, actor)
        if audit:
            from ..history import record

            record(
                meter.folder,
                "traffic",
                "request",
                ticket=ticket,
                actor=actor or role,
                retry=retry,
                body=body,
            )
            recorded = True
        result = send("/chat/completions", body)
        usage = result.get("usage")
        observe(meter, ticket, result, body, provider)
        return result
    except urllib.error.HTTPError as exc:
        error = "http_" + str(exc.code)
        raise
    except Exception:
        error = "missing_usage" if result is not None else "transport_or_response_error"
        raise
    finally:
        try:
            if recorded:
                record(
                    meter.folder,
                    "traffic",
                    "response" if result is not None else "error",
                    ticket=ticket,
                    actor=actor or role,
                    body=result,
                    error=error,
                )
        finally:
            meter.settle(ticket, usage, error)


class _Server(ThreadingHTTPServer):
    daemon_threads = False  # join outstanding upstream requests before finalizing the ledger
    request_queue_size = 64

    def handle_error(self, request, client_address):
        pass  # never log request bodies, headers or credentials


@contextlib.contextmanager
def solver_gateway(env, provider, effort, meter, *, transport=None):
    """Expose one private controller endpoint. The child gets an ephemeral credential."""
    base = env["OPENAI_BASE_URL"].rstrip("/")
    model = env["OPENAI_MODEL"]
    key = env["OPENAI_API_KEY"]
    bearer = secrets.token_urlsafe(32)
    failures = deque(maxlen=1)
    headers = {"Content-Type": "application/json"}
    headers["Authorization"] = "Bearer " + key

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args):
            return None

    def send(path, body):
        if transport is not None:
            return transport(path, body)
        data = json.dumps(body, ensure_ascii=False).encode() if body is not None else None
        req = urllib.request.Request(base + path, data=data, headers=headers)
        with urllib.request.build_opener(NoRedirect()).open(
            req, timeout=240 if data else 7
        ) as resp:
            return json.loads(resp.read()) if data else {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, code, data):
            buf = json.dumps(data).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(buf)))
            self.end_headers()
            self.wfile.write(buf)

        def authorized(self):
            return hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer " + bearer)

        def do_GET(self):
            if self.path != "/models" or not self.authorized():
                return self.reply(403, {})
            try:
                send("/models", None)
            except urllib.error.HTTPError as exc:
                return self.reply(exc.code, {})
            except Exception:
                return self.reply(502, {})
            return self.reply(200, {"data": [{"id": model}]})

        def do_POST(self):
            import re

            actor = None
            if provider in ("freehand", "swarm"):
                m = re.fullmatch(r"/sessions/([a-zA-Z0-9_-]{1,90})/chat/completions", self.path)
                actor = m.group(1) if m else None
            elif provider == "r0":
                actor = self.headers.get("X-RSI-Actor", "native")
            if not self.authorized() or (
                self.path != "/chat/completions"
                and not (provider in ("freehand", "swarm") and actor)
            ):
                return self.reply(403, {})
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 16 * 1024 * 1024:
                    raise ValueError("Invalid content length")
                data = json.loads(self.rfile.read(length))
                if data.get("model") != model or data.get("stream") or data.get("n", 1) != 1:
                    raise ValueError("Unexpected model or request type")
                # The pinned clients send only these fields. Disallow hidden generation multipliers.
                fields = (
                    "model",
                    "messages",
                    "temperature",
                    "reasoning_effort",
                    "response_format",
                    "max_tokens",
                )
                if provider in ("freehand", "swarm"):
                    fields += (
                        "tools",
                        "tool_choice",
                        "thinking",
                        "stream",
                        "parallel_tool_calls",
                    )
                payload = {k: data[k] for k in fields if k in data}
                role = self.headers.get("X-Frontier-Role", "native")
                if role not in ("verifier", "aggregator", "worker", "coordinator"):
                    role = "native"
                attempt = self.headers.get("X-Frontier-Retry", "")
                result = exchange(
                    meter,
                    payload,
                    provider,
                    effort,
                    send,
                    role,
                    int(attempt) if attempt in ("0", "1", "2") else None,
                    actor,
                )
            except BudgetStop:
                return self.reply(429, {"error": "arm token budget closed"})
            except urllib.error.HTTPError as exc:
                failures.append(gateway_trace(exc, provider, actor, (key, bearer)))
                hint = "upstream rejected request"
                if exc.code == 400 and b"reasoning_effort" in exc.read(8192):
                    hint = "reasoning_effort"
                return self.reply(exc.code, {"error": hint})
            except Exception as exc:
                failures.append(gateway_trace(exc, provider, actor, (key, bearer)))
                if meter.limit:
                    with meter.condition:
                        meter._close("gateway_error")
                return self.reply(502, {"error": "invalid request, response, or token usage"})
            return self.reply(200, result)

    child = dict(env)
    for k in (
        "GEMINI_API_KEY",
        "ANTHROPIC_API_KEY",
        "DEEPSEEK_API_KEY",
        "REDRSI_LLM_API_KEY",
        "ORSI_LLM_API_KEY",
        "REDRSI_LLM_API_BASE",
        "ORSI_LLM_API_BASE",
    ):
        child.pop(k, None)
    with _Server(("127.0.0.1", 0), Handler) as server:
        child.update(
            OPENAI_BASE_URL=f"http://127.0.0.1:{server.server_port}",
            OPENAI_API_KEY=bearer,
        )
        thread = threading.Thread(target=server.serve_forever, args=(0.1,), daemon=True)
        thread.start()
        try:
            yield child
        except Exception as exc:
            if failures:
                exc.add_note(failures[0])
            raise
        finally:
            meter.close_admissions()
            server.shutdown()
            thread.join()
    if meter.limit and failures:
        raise RuntimeError(failures[0])
