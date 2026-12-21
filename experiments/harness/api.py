"""Public, synchronous entry points for Python, Colab and the command line."""

import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from redrsi_serve.reference_pack import digest

from .artifacts import read, write
from .config import ARMS, MODEL_ID, PILOT_LIMIT, POINTS, WEIGHTS, protocol
from .history import archive


def download_model(cache: Path) -> Path:
    from huggingface_hub import snapshot_download

    dest = Path(cache).resolve() / WEIGHTS / MODEL_ID.split("/")[-1]
    snapshot_download(
        MODEL_ID,
        revision=WEIGHTS,
        local_dir=dest,
        token=False,
        allow_patterns=["*.safetensors", "*.json", "*.txt", "*.model", "*.jinja"],
    )
    return dest


@contextmanager
def _engine_environment():
    """Keep ambient API credentials out of engine children and restore the caller's environment."""
    injected = {
        "GIT_AUTHOR_NAME": "RedRSI benchmark",
        "GIT_COMMITTER_NAME": "RedRSI benchmark",
        "GIT_AUTHOR_EMAIL": "benchmark@example.invalid",
        "GIT_COMMITTER_EMAIL": "benchmark@example.invalid",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
    }
    hidden = {
        k: v
        for k, v in os.environ.items()
        if k.startswith(
            (
                "OPENAI_",
                "REDRSI_LLM",
                "ORSI_LLM",
                "OPEN_RSI_LLM",
                "DEEPSEEK_",
                "GEMINI_",
                "ANTHROPIC_",
                "HF_TOKEN",
            )
        )
        or k in injected
    }
    try:
        for key in hidden:
            os.environ.pop(key, None)
        os.environ.update(injected)
        yield
    finally:
        for key in injected:
            os.environ.pop(key, None)
        os.environ.update(hidden)


@dataclass(frozen=True)
class Experiment:
    """A batch directory owns exactly one common baseline and one set of four runs."""

    batch: Path
    model: Path

    def __post_init__(self):
        for field in ("batch", "model"):
            object.__setattr__(self, field, Path(getattr(self, field)).resolve())

    def _protocol(self):
        config = protocol(self.model)
        if config != read(self.batch / "protocol.json"):
            raise RuntimeError("Batch source, hardware or settings changed since bootstrap")
        return config

    def bootstrap(self):
        from .evaluation.controller import bootstrap

        config = protocol(self.model)
        self.batch.mkdir(mode=0o700, parents=True)
        write(self.batch / "protocol.json", config)
        with _engine_environment():
            bootstrap(self.batch, self.model, digest(config))
        return read(self.batch / "baseline_pack.json")["sha256"]

    def _run(self, key, *, pilot):
        from .evaluation.controller import run_arm

        if not key:
            raise ValueError("Missing DeepSeek credential")
        config = self._protocol()
        identity = digest(config)
        root = self.batch / "pilot" if pilot else self.batch
        if not pilot and read(self.batch / "pilot_ok.json")["protocol"] != identity:
            raise ValueError("Successful pilot required")
        arms = (["smoke"] if pilot else []) + config["order"]
        for arm in arms:
            if (root / arm).exists():
                raise FileExistsError(
                    f"{root / arm} already exists. Inspect the run before retrying."
                )
        with _engine_environment():
            for arm in arms:
                run_arm(
                    self.batch,
                    root / arm,
                    arm,
                    self.model,
                    key,
                    PILOT_LIMIT if pilot else POINTS[-1],
                    identity,
                )
        return identity

    def pilot(self, key):
        identity = self._run(key, pilot=True)
        write(self.batch / "pilot_ok.json", {"protocol": identity})

    def _commits(self):
        return {a: read(self.batch / a / "shared_board.json")["current_commit"] for a in ARMS}

    def search(self, key):
        self._run(key, pilot=False)
        write(self.batch / "frozen.json", self._commits())
        archive(self.batch, ARMS)

    def retest(self):
        from .evaluation.retest import retest
        from .reporting.results import report

        config = self._protocol()
        if read(self.batch / "frozen.json") != self._commits():
            raise RuntimeError("Frozen candidates changed")
        with _engine_environment():
            retest(self.batch, self.model, config["order"])
        return report(self.batch)
