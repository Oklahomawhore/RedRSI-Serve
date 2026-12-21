"""Shared, fixed four-arm comparison inputs. Changes invalidate a frozen run."""

import hashlib
import importlib.metadata as meta
import random
from pathlib import Path

from redrsi_serve.baseline_pack import MODE
from redrsi_serve.reference_pack import digest

MODEL = "deepseek-flash"
FREEHAND = "6c7f58f374badb8b1636b99f519088097da3039f"
SWARM = "6af0b4caf37dca4526dfd98e9fbd8ce36e7eeb22"
MODEL_ID = "RedHatAI/Qwen3.5-4B-quantized.w8a8"
PILOT_LIMIT = 300_000
GAIN_PCT = 0.5
BASE = "eb234efd27864f8658d367b31259852d7ae29716"
WEIGHTS = "e41482b5ac35fbcf872dd95413e08736049f5413"
ARMS = ["R0", "E12", "G1", "G6"]
POINTS = (1000000, 2000000, 4000000, 6000000)
LAUNCH = dict(
    max_model_len=4096,
    language_model_only=True,
    enforce_eager=False,
    compilation_config={"cudagraph_mode": MODE},
)
WORK = dict(requests=32, concurrency=16, input_len=1024, output_len=128)


def gpu_identity():
    import pynvml as nv

    nv.nvmlInit()
    try:
        if nv.nvmlDeviceGetCount() != 1:
            raise RuntimeError("Expected one GPU")
        device = nv.nvmlDeviceGetHandleByIndex(0)
        name = nv.nvmlDeviceGetName(device)
        if "L4" not in name.split():
            raise RuntimeError(f"Expected NVIDIA L4, found {name}")
        return dict(
            name=name,
            uuid=nv.nvmlDeviceGetUUID(device),
            driver=nv.nvmlSystemGetDriverVersion(),
        )
    finally:
        nv.nvmlShutdown()


def source_digest():
    root = Path(__file__).resolve().parents[2]
    files = [
        p
        for folder in ("redrsi_serve", "experiments/harness")
        for p in (root / folder).rglob("*.py")
    ]
    return digest(
        {
            p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(files)
        }
    )


def protocol(model):
    version = meta.version("vllm")
    if version.split("+")[0] != "0.19.1":
        raise RuntimeError(f"Unexpected vLLM version: {version}")
    if model.parent.name != WEIGHTS or not any(model.glob("*.safetensors")):
        raise RuntimeError(f"Expected a downloaded snapshot of {MODEL_ID} at {WEIGHTS}")
    order = list(ARMS)
    random.Random(42).shuffle(order)
    return dict(
        schema=1,
        upstream=BASE,
        order=order,
        model_revision=WEIGHTS,
        model=str(model),
        solver=MODEL,
        effort="high",
        freehand=FREEHAND,
        openai_swarm=SWARM,
        gpu=gpu_identity(),
        torch=meta.version("torch"),
        vllm=version,
        openai=meta.version("openai"),
        code=source_digest(),
        launch=LAUNCH,
        workload=WORK,
        min_gain_pct=GAIN_PCT,
        seed=42,
        tokens_per_arm=POINTS[-1],
    )
