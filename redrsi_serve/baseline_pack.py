"""Opt-in frozen performance reference for single-L4 comparisons."""
import json
import math
import pathlib
import time

from redrsi_serve.measurement import require_complete_measurement
from redrsi_serve.reference_pack import digest

MODE = "FULL_AND_PIECEWISE"


def check_launch(launch):
    config = launch.get("compilation_config") or {}
    if isinstance(config, str):
        config = json.loads(config)
    if (launch.get("enforce_eager", False) is not False or
            config.get("cudagraph_mode") != MODE or
            launch.get("cudagraph_mode", MODE) != MODE):
        raise ValueError("Frozen experiment requires FULL_AND_PIECEWISE and eager off")


def check_patch(req):
    for updates in (req.launch_updates, req.prefill_launch_updates, req.decode_launch_updates, req.env_updates):
        for key in updates:
            name = key.lower().replace("-", "_").replace("_", "")
            if any(field in name for field in ("eager", "graph", "compilationconfig", "torchcompile",
                                                "torchdynamo", "optimizationlevel", "workerextension")):
                raise ValueError(f"Frozen execution setting: {key}")


def graph_state(engine):
    workers = engine._vllm_control("ping", count_replays=True)["results"]
    if len(workers) != 1:
        raise RuntimeError("Expected a single L4 worker")
    w = workers[0]
    if (not w.get("ok") or w.get("enforce_eager") is not False or
            w["graph_mode"].split(".")[-1] != MODE or w["generation"] != engine._generation_id):
        raise RuntimeError("Effective graph policy or generation mismatch")
    return w["generation"], int(w["replays"])


def measured(engine, label):
    generation, before = graph_state(engine)
    result = require_complete_measurement(engine._run_speed_once(), label)
    after_generation, after = graph_state(engine)
    delta = after - before
    with (engine.run_dir / "graph_replays.jsonl").open("a", encoding="utf8") as out:
        print(json.dumps(dict(window=label, generation=generation, mode=MODE,
                              replays=delta, ts=time.time())), file=out)
    if generation != after_generation or delta <= 0:
        raise RuntimeError("No confirmed CUDA graph replay in measured workload")
    return result


def contract(engine):
    check_launch(engine.launch_cfg)
    launch = json.loads(json.dumps(engine.launch_cfg))
    # Each worker writes its own trace directory.
    if isinstance(launch.get("profiler_config"), dict):
        launch["profiler_config"].pop("torch_profiler_dir", None)
    from pygit2 import Repository
    tree = str(Repository(str(engine.engine_dir)).revparse_single("HEAD").tree.id)
    return dict(reference=engine.reference_pack_sha256, tree=tree, engine=engine.engine_kind,
                launch=launch, gpu=engine.gpu_name, gain=engine.frozen_gain_pct,
                environment=engine.frozen_environment)


def lock(engine, info, path, create):
    path = pathlib.Path(path)
    identity = contract(engine)
    if create:
        data = dict(schema=1, identity=identity, baseline_ms=info["baseline_ms"],
                    baseline_tok_s=info["baseline_tok_s"], probe_ms=info["probe_ms"],
                    wave_ms=engine.best_wave_ms, profiler_report=info["profiler_report"],
                    roofline=info["roofline"])
        with path.open("x", encoding="utf8") as f:
            json.dump(dict(payload=data, sha256=digest(data)), f, allow_nan=False)
    else:
        doc = json.loads(path.read_text(encoding="utf8"))
        data = doc["payload"]
        if (doc["sha256"] != digest(data) or data["schema"] != 1 or
                digest(identity) != digest(data["identity"])):
            raise ValueError("Baseline pack integrity, runtime, or workload mismatch")
        for key in ("baseline_ms", "baseline_tok_s", "probe_ms", "wave_ms"):
            if not math.isfinite(data[key]) or data[key] <= 0:
                raise ValueError("Invalid frozen " + key)
        samples = []
        for attempt in range(2):
            if attempt == 0:
                tps = info["baseline_tok_s"]
            else:
                require_complete_measurement(engine._run_speed_once(), "drift_warmup")
                tps = sorted(measured(engine, "drift_retry")["output_tok_s"] for _ in range(5))[2]
            drift = 100 * (tps / data["baseline_tok_s"] - 1)
            samples.append(dict(local_tok_s=tps, drift_pct=drift))
            (engine.run_dir / "drift.json").write_text(json.dumps(samples))
            if math.isfinite(drift) and abs(drift) <= 2.0:
                break
        else:
            raise RuntimeError("Baseline drift exceeds 2% after re-warmup. Batch cannot be ranked")
        for key in ("baseline_ms", "baseline_tok_s", "probe_ms", "profiler_report", "roofline"):
            info[key] = data[key]
        info["hotspots"] = data["profiler_report"]["hotspots"]
        engine.profiler_report = info["profiler_report"]
        engine.best_probe_ms = data["probe_ms"]
        engine.best_wave_ms = data["wave_ms"]
    info["baseline_pack_sha256"] = digest(data)
    return info
