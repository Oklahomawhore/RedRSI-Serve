"""Metering metadata only. FreeHand owns the conversation and tool execution."""

import json
import re


def deepseek_request(payload, provider):
    body = dict(payload, reasoning_effort="high", thinking={"type": "enabled"})
    if provider in ("freehand", "swarm"):
        if body.get("stream") or "response_format" in body:
            raise ValueError("Expected non-streaming native FreeHand tools")
        body["stream"] = False
        pending = set()
        for message in body["messages"]:
            if message["role"] == "tool":
                pending.remove(message["tool_call_id"])
            elif pending:
                raise ValueError("Unpaired tool calls")
            elif message.get("tool_calls"):
                ids = [c["id"] for c in message["tool_calls"]]
                if not all(ids) or len(set(ids)) != len(ids):
                    raise ValueError("Ambiguous tool calls")
                pending.update(ids)
                message.setdefault("reasoning_content", "")
        if pending:
            raise ValueError("Missing tool output")
    return body


def observe(meter, ticket, response, body, provider):
    choice = response["choices"][0]
    msg = choice.get("message") or {}
    calls = msg.get("tool_calls") or []
    allowed = {t["function"]["name"] for t in body.get("tools", [])}
    reason = choice.get("finish_reason")
    valid = set()
    for call in calls:
        try:
            fn = call["function"]
            args = json.loads(fn["arguments"])
            if (
                call["id"]
                and fn["name"] in allowed
                and isinstance(args, dict)
                and (fn["name"] != "bash" or isinstance(args.get("command"), str))
            ):
                valid.add(call["id"])
        except (ValueError, KeyError, TypeError):
            pass
    if meter.folder:

        def label(value):
            return (
                value
                if isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9_.:/-]{1,96}", value)
                else None
            )

        row = dict(
            ticket=ticket,
            requested=body["model"],
            model=label(response.get("model")),
            fingerprint=label(response.get("system_fingerprint")),
            provider=provider,
            finish=label(reason),
            tool_calls=len(calls),
            valid_calls=len(valid),
            blank=not (msg.get("content") or "").strip() and not calls,
            dsml="DSML" in (msg.get("content") or ""),
        )
        with (
            meter.condition,
            (meter.folder / "api.jsonl").open("a", encoding="utf8") as f,
        ):
            print(json.dumps(row), file=f)
