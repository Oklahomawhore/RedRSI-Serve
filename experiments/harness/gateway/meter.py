"""Per-arm solver budget and checkpoint accounting. Only stdlib is required.

The controller talks to a loopback endpoint. Each upstream attempt must hold its
own reservation, including malformed responses followed by a client-side retry.
Only usage metadata goes to the ledger. Never persist keys or request bodies.
"""

import json
import threading
import time


class BudgetStop(Exception):
    pass


def usage_counts(usage):
    """Keep cached input and hidden reasoning once, even for a total-only reply."""
    if not isinstance(usage, dict):
        raise ValueError("missing usage")

    def count(key):
        value = usage.get(key)
        if type(value) is not int or value < 0:
            raise ValueError("invalid token count")
        return value

    total = count("total_tokens") if "total_tokens" in usage else 0
    if "prompt_tokens" in usage and "completion_tokens" in usage:
        prompt, output = count("prompt_tokens"), count("completion_tokens")
        total = max(total, prompt + output)
    elif total:
        prompt = output = None
    else:
        raise ValueError("incomplete usage")
    if not total:
        raise ValueError("zero usage")
    return prompt, output, total


def cache_counts(usage, prompt):
    """Read is a subset of billed input. An absent counter is not a cache miss."""
    if prompt is None:
        return None, None
    details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details")
    nested = details.get("cached_tokens") if isinstance(details, dict) else None

    def valid(value):
        return type(value) is int and 0 <= value <= prompt

    reads = next(
        (
            v
            for v in (
                nested,
                usage.get("cache_read_input_tokens"),
                usage.get("prompt_cache_hit_tokens"),
                usage.get("cachedContentTokenCount"),
                usage.get("total_cached_tokens"),
                usage.get("cached_content_token_count"),
            )
            if valid(v)
        ),
        None,
    )
    writes = usage.get("cache_creation_input_tokens")
    return reads, writes if valid(writes) else None


def checkpoint_label(target):
    return f"{target // 1000000}M" if target % 1000000 == 0 else str(target)


class Meter:
    def __init__(self, limit=None, folder=None, checkpoints=()):
        if limit is not None and (type(limit) is not int or limit <= 0):
            raise ValueError("Invalid per-arm token limit")
        self.limit, self.folder = limit, folder
        self.condition = threading.Condition()
        self.stop = threading.Event()
        self.accepting = True
        self.reason = ""
        self.spent = self.held = self.high_water = 0
        self.attempts = self.settled = self.unknown = 0
        self.pending = {}
        self.roles = {}
        self.role_tokens = {}
        self.targets = tuple(checkpoints)
        if (
            any(type(t) is not int or t < 1 for t in self.targets)
            or tuple(sorted(set(self.targets))) != self.targets
        ):
            raise ValueError("Checkpoints must be strictly increasing positive integers")
        self.points = {}
        self.input_tokens = self.output_tokens = self.split_attempts = 0
        self.reads = self.writes = self.covered = self.read_attempts = self.write_attempts = 0
        self.opened = time.monotonic()
        self._record({"event": "start"})

    def snapshot(self):
        with self.condition:
            return dict(
                mode="tokens" if self.limit else "time",
                limit=self.limit,
                charged_tokens=self.spent,
                reserved_tokens=self.held,
                accounting="usage_only",
                overrun_tokens=max(0, self.spent - self.limit) if self.limit else 0,
                remaining_tokens=None
                if not self.limit or self.unknown
                else max(0, self.limit - self.spent - self.held),
                peak_committed_tokens=self.high_water,
                upstream_attempts=self.attempts,
                settled_attempts=self.settled,
                missing_usage=self.unknown,
                prompt_tokens=self.input_tokens,
                completion_tokens=self.output_tokens,
                attempts_with_split=self.split_attempts,
                cached_input_tokens=self.reads if self.read_attempts else None,
                cache_write_tokens=self.writes if self.write_attempts else None,
                cache_reported_prompt_tokens=self.covered,
                cache_reporting_attempts=self.read_attempts,
                cache_hit_pct=round(100 * self.reads / self.covered, 3) if self.covered else None,
                crossed_targets=[t for t, p in self.points.items() if p["status"] == "crossed"],
                in_flight=len(self.pending),
                role_tokens=dict(self.role_tokens),
                stop_reason=self.reason,
                valid=(
                    not self.unknown
                    and not self.pending
                    and self.reason in ("", "budget_exhausted", "insufficient_for_next_request")
                ),
            )

    def _board_at_settlement(self):
        if self.folder is None:
            return None
        try:
            board = json.loads((self.folder / "shared_board.json").read_text(encoding="utf8"))
            if not isinstance(board, dict):
                return None
            return {
                k: board.get(k)
                for k in (
                    "status",
                    "baseline_tok_s",
                    "current_best_tok_s",
                    "base_commit",
                    "current_commit",
                    "current_launch",
                    "accepted_count",
                    "rejected_count",
                    "wall_sec",
                )
            }
        except (OSError, ValueError):
            return None

    def _checkpoint(self, target, status, previous=None, ticket=None):
        # Called inside the settlement lock, before the triggering reply is
        # returned to the worker. Never backfill history from the final board.
        point = dict(
            target_tokens=target,
            status=status,
            charged_tokens=self.spent,
            delta_tokens=self.spent - target,
            previous_tokens=previous,
            ticket=ticket,
            settled_attempts=self.settled,
            in_flight=len(self.pending),
            reserved_tokens=self.held,
            stop_reason=self.reason,
            missing_usage=self.unknown,
            cache_hit_pct=self.snapshot()["cache_hit_pct"],
            cached_input_tokens=self.reads if self.read_attempts else None,
            cache_reported_prompt_tokens=self.covered,
            cache_reporting_attempts=self.read_attempts,
            prompt_tokens=self.input_tokens,
            completion_tokens=self.output_tokens,
            attempts_with_split=self.split_attempts,
        )
        if self.folder is not None:
            point.update(
                ts=time.time(),
                elapsed_s=round(time.monotonic() - self.opened, 3),
                board=self._board_at_settlement() if status in ("crossed", "budget_tail") else None,
            )
            try:
                sub = self.folder / "checkpoints"
                sub.mkdir(exist_ok=True)
                path = sub / (checkpoint_label(target) + ".json")
                temp = path.with_suffix(".json.tmp")
                temp.write_text(json.dumps(point, indent=2), encoding="utf8")
                temp.replace(path)
            except OSError:
                self._close("checkpoint_log_error")
                raise
        self.points[target] = point

    def _record(self, event):
        if self.folder is None:
            return
        try:
            with (self.folder / "budget_events.jsonl").open("a", encoding="utf8") as log:
                log.write(json.dumps(dict(event, ts=time.time())) + "\n")
            tmp = self.folder / "budget.json.tmp"
            tmp.write_text(json.dumps(self.snapshot(), indent=2), encoding="utf8")
            tmp.replace(self.folder / "budget.json")
        except OSError:
            self.reason = "budget_log_error"
            self.stop.set()
            raise

    def _close(self, reason):
        if not self.reason or self.reason in (
            "budget_exhausted",
            "insufficient_for_next_request",
        ):
            self.reason = reason
        self.stop.set()
        self.condition.notify_all()

    def reserve(self, requested, role="", retry=None):
        if type(requested) is not int or requested < 1:
            raise ValueError("Expected a positive output limit")
        # In receipt mode only the requested completion ceiling is held for
        # concurrency control. Neither input bytes nor this ceiling are billed.
        with self.condition:
            while True:
                if not self.accepting or self.stop.is_set():
                    raise BudgetStop(self.reason)
                available = requested if not self.limit else self.limit - self.spent - self.held
                if self.pending and available < requested:
                    self.condition.wait()
                    continue
                if available >= min(requested, 1024):
                    break
                if not self.pending:
                    self._close("insufficient_for_next_request")
                    self._record(dict(event="denied", output_ceiling=requested))
                    raise BudgetStop(self.reason)
                # Pending requests may return unused allowance. Do not end the
                # arm early or let waiting workers spend the same balance.
                self.condition.wait()
            cap = min(requested, available)
            self.attempts += 1
            ticket = self.attempts
            self.pending[ticket] = cap
            self.roles[ticket] = role
            self.held += cap
            self.high_water = max(self.high_water, self.held + self.spent)
            self._record(
                dict(
                    event="reserved",
                    ticket=ticket,
                    output_limit=cap,
                    role=role,
                    retry=retry,
                )
            )
            return ticket, cap

    def settle(self, ticket, usage, error=""):
        with self.condition:
            reserved = self.pending.pop(ticket)
            role = self.roles.pop(ticket)
            self.held -= reserved
            self.settled += 1
            previous = self.spent
            reads = writes = None
            try:
                prompt, output, actual = usage_counts(usage)
                if "total_tokens" in usage:
                    actual = usage["total_tokens"]
                    if actual <= 0:
                        raise ValueError("Invalid provider total")
            except ValueError:
                self.unknown += 1
                prompt = output = actual = None
                if self.limit:
                    self._close(error or "missing_usage")
            else:
                self.spent += actual
                self.role_tokens[role] = self.role_tokens.get(role,0) + actual
                if prompt is not None:
                    self.input_tokens += prompt
                    self.output_tokens += output
                    self.split_attempts += 1
                reads, writes = cache_counts(usage, prompt)
                if reads is not None:
                    self.reads += reads
                    self.covered += prompt
                    self.read_attempts += 1
                if writes is not None:
                    self.writes += writes
                    self.write_attempts += 1
                self.high_water = max(self.high_water, self.spent + self.held)
                if self.limit and self.spent >= self.limit:
                    self._close("budget_exhausted")
            if error and self.limit:
                self._close(error)
            self.condition.notify_all()
            for target in self.targets:
                if previous < target <= self.spent:
                    ok = not self.unknown and self.reason in ("", "budget_exhausted")
                    self._checkpoint(target, "crossed" if ok else "invalid", previous, ticket)
            self._record(
                dict(
                    event="settled",
                    role=role,
                    ticket=ticket,
                    usage_reported=actual is not None,
                    prompt_tokens=prompt,
                    completion_tokens=output,
                    total_tokens=actual,
                    error=error,
                    cached_input_tokens=reads,
                    cache_write_tokens=writes,
                    charged_tokens=self.spent,
                )
            )

    def close_admissions(self):
        # A blocked handler must never dispatch more work after the controller exits.
        with self.condition:
            self.accepting = False
            self.condition.notify_all()

    def finish(self):
        with self.condition:
            self.close_admissions()
            for target in self.targets:
                if target not in self.points:
                    status = "not_reached"
                    if not self.snapshot()["valid"]:
                        status = "invalid"
                    elif target == self.limit and self.reason == "insufficient_for_next_request":
                        status = "budget_tail"
                    self._checkpoint(target, status)
            self._record(dict(event="closed", **self.snapshot()))
            return self.snapshot()
