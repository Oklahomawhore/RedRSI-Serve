"""OpenAI SDK adapter for the metered chat endpoint."""

import json

import httpx
from openai import OpenAI

FIELDS = ("role", "content", "tool_calls", "tool_call_id", "reasoning_content")


class Completion:
    """Only the loopback gateway can reach DeepSeek. Strip Swarm-only message fields."""

    def __init__(self, actor, role, endpoint):
        base = endpoint["OPENAI_BASE_URL"].rstrip("/")
        if not base.startswith("http://127.0.0.1:"):
            raise ValueError("Metered local endpoint required")
        self.client = OpenAI(
            api_key=endpoint["OPENAI_API_KEY"],
            base_url=base + "/sessions/" + actor,
            max_retries=0,
            http_client=httpx.Client(trust_env=False, timeout=300),
            timeout=300,
            default_headers={"X-Frontier-Role": role},
        )
        self.actor = actor
        self.invalid = 0

    def create(self, **kw):
        kw["messages"] = [
            {k: v for k, v in msg.items() if k in FIELDS and v is not None}
            for msg in kw["messages"]
        ]
        kw.pop("parallel_tool_calls", None)
        if not kw.get("tool_choice"):
            kw.pop("tool_choice", None)
        for tool in kw["tools"]:
            properties = tool["function"]["parameters"]["properties"]
            if tool["function"]["name"] == "plan":
                properties["tasks"]["items"] = dict(
                    type="object",
                    properties={
                        "target": {"type": "string"},
                        "brief": {"type": "string"},
                        "priority": {"type": "integer", "enum": [0, 1, 2]},
                    },
                    required=["target", "brief", "priority"],
                    additionalProperties=False,
                )
                properties["cancel"]["items"] = {"type": "string"}
            if "edits" in properties:
                fields = ("file_path", "symbol_name", "search_code", "replace_code")
                properties["edits"]["items"] = dict(
                    type="object",
                    properties={k: {"type": "string"} for k in fields},
                    required=list(fields),
                )
        out = self.client.chat.completions.create(max_tokens=32768, **kw)
        choice = out.choices[0]
        calls = choice.message.tool_calls or []
        schemas = {t["function"]["name"]: t["function"]["parameters"] for t in kw["tools"]}
        valid = choice.finish_reason != "length" and len(calls) == 1
        if valid:
            try:
                fn = calls[0].function
                doc = schemas[fn.name]
                args = json.loads(fn.arguments)
                valid = (
                    bool(calls[0].id)
                    and isinstance(args, dict)
                    and set(doc["required"]) <= set(args) <= set(doc["properties"])
                    and all(
                        type(v)
                        is {
                            "integer": int,
                            "object": dict,
                            "boolean": bool,
                            "array": list,
                            "string": str,
                        }[doc["properties"][k]["type"]]
                        for k, v in args.items()
                    )
                )
            except (ValueError, KeyError, TypeError, AttributeError):
                valid = False
        if not valid:
            self.invalid += 1
            choice.message.tool_calls = None
            choice.message.content = "Invalid or missing tool invocation."
        return out
