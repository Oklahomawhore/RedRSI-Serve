#!/usr/bin/env python3
"""Submit one local request and print its result. Run inside the private agent directory."""

import argparse
import json
import os
import socket
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "operation", choices=["status", "profile", "probe", "submit", "result", "share"]
)
parser.add_argument("argument", nargs="?", help="result id, or JSON filename (- reads stdin)")
if __name__ == "__main__":
    args = parser.parse_args()
    try:
        arg = (args.argument or "").strip()
        if arg == "-":
            payload = json.load(sys.stdin)
        elif arg.startswith("{"):
            payload = json.loads(arg)
        elif args.operation == "result":
            payload = {"id": arg}
        elif arg:
            with open(arg, encoding="utf8") as src:
                payload = json.load(src)
        else:
            payload = {}
        if not isinstance(payload, dict):
            raise ValueError("Expected one JSON object")
        if args.operation == "result":
            if not isinstance(payload.get("id"), str) or not payload["id"]:
                raise ValueError("Use result REQUEST_ID or result - with a JSON id")
            payload["wait"] = True
    except (ValueError, OSError) as exc:
        print(
            json.dumps(
                dict(
                    ok=False,
                    error=type(exc).__name__,
                    detail=str(exc)[:180],
                    hint="Use literal JSON, file path or '-' for stdin. result takes a ticket id.",
                )
            )
        )
        raise SystemExit(1)
    with socket.socket(socket.AF_UNIX) as client:
        client.settimeout(1200)
        client.connect(os.environ["RSI_SOCKET"])
        client.sendall(json.dumps([args.operation, payload]).encode() + b"\n")
        line = client.makefile("rb").readline()
        if not line:
            raise SystemExit("Controller disconnected")
        print(line.decode(), end="")
        if not json.loads(line)["ok"]:
            raise SystemExit(1)
