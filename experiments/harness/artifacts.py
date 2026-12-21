"""JSON artifacts exchanged between stages."""

import json


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    if path.exists():
        for line in path.read_bytes().splitlines():
            if line:
                yield json.loads(line)


def write(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
    )
