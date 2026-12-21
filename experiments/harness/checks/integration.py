"""No GPU or provider. Check real Git objects, loopback errors and receipt accounting."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pygit2

from ..agents.inbox import export_sources
from ..evaluation.retest import checkout
from ..gateway.meter import Meter
from ..gateway.server import solver_gateway


def check_snapshot(root):
    engine = root / "original"
    repo = pygit2.init_repository(str(engine), bare=False)
    author = pygit2.Signature("fixture", "fixture@example.invalid")
    for version in ("first", "second"):
        (engine / "operator.py").write_text(version)
        (engine / "internal.json").write_text("{}")
        repo.index.add_all()
        repo.index.write()
        parents = [] if repo.head_is_unborn else [repo.head.target]
        oid = repo.create_commit("HEAD", author, author, version, repo.index.write_tree(), parents)
        if not parents:
            frozen = str(oid)

    checkout(engine, root / "retest", frozen)
    export_sources(engine, frozen, root / "visible")
    assert (engine / "operator.py").read_text() == "second"
    assert (root / "retest/operator.py").read_text() == "first"
    assert (root / "visible/operator.py").read_text() == "first"
    assert not (root / "visible/internal.json").exists()


def check_failure(root):
    config = dict(
        OPENAI_MODEL="fixture",
        OPENAI_API_KEY="fake-secret-value",
        OPENAI_BASE_URL="https://example.invalid",
    )
    meter = Meter(50000, root)

    def fail(path, body):
        raise ValueError("mock transport rejection " + config["OPENAI_API_KEY"])

    try:
        with solver_gateway(config, "r0", "high", meter, transport=fail) as endpoint:
            data = json.dumps(dict(model="fixture", messages=[], max_tokens=2048)).encode()
            req = Request(
                endpoint["OPENAI_BASE_URL"] + "/chat/completions",
                data=data,
                headers={"Authorization": "Bearer " + endpoint["OPENAI_API_KEY"]},
            )
            try:
                with urlopen(req, timeout=5):
                    raise AssertionError("Expected a gateway rejection")
            except HTTPError as error:
                assert error.code == 502
                error.close()
    except RuntimeError as exc:
        assert "mock transport rejection" in str(exc)
        assert config["OPENAI_API_KEY"] not in str(exc)
    else:
        raise AssertionError("Lost gateway traceback")
    result = meter.finish()
    assert result["charged_tokens"] == 0 and not result["valid"]


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        check_snapshot(Path(directory))
        check_failure(Path(directory))
    print("INTEGRATION_OK")
