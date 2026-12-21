"""Clean 5x Repeated Primary + Hold-out Generalization Re-Evaluator (Zero LLM)."""

from __future__ import annotations

import json
import pathlib
import statistics
import sys
from typing import Any, Dict, List

import pygit2

from redrsi_serve.baseline_pack import check_launch, measured
from redrsi_serve.engine import ResidentSGLangEngine
from redrsi_serve.measurement import require_complete_measurement

from ..diagnostics import add_log_context


def _iqr(vals: List[float]) -> float:
    if len(vals) < 2:
        return 0.0
    s = sorted(vals)
    q1 = s[len(s) // 4]
    q3 = s[(3 * len(s)) // 4]
    return round(q3 - q1, 2)


def _git_show_json(repo: pathlib.Path, commit: str, fname: str, default: Any = None) -> Any:
    tree = pygit2.Repository(str(repo)).revparse_single(commit).tree
    return json.loads(tree[fname].data) if fname in tree else default


def checkout(source, dest, revision):
    # Use a fresh clone with independent objects, including a detached accepted commit.
    import shutil

    shutil.copytree(source / ".git", dest / ".git", symlinks=True)
    repository = pygit2.Repository(str(dest))
    oid = repository.revparse_single(revision).id
    repository.set_head(oid)
    repository.checkout_head(strategy=pygit2.GIT_CHECKOUT_FORCE)


def _build_holdout_buckets(
    engine: ResidentSGLangEngine, bucket_lens: List[int], n_reqs: int
) -> List[List[int]]:
    base_corpus: List[int] = []
    for ids, _ in engine.golden_acc_inputs:
        base_corpus.extend(ids)
    if len(base_corpus) < 64:
        base_corpus = list(range(512, 2560))

    def _seq(target_len: int, offset: int) -> List[int]:
        rep = (target_len // len(base_corpus)) + 2
        buf = base_corpus * rep
        st = (offset * 53) % len(base_corpus)
        return buf[st : st + target_len]

    return [_seq(bucket_lens[i % len(bucket_lens)], i) for i in range(n_reqs)]


def evaluate_candidate(
    *,
    label: str,
    source_engine_dir: pathlib.Path,
    commit: str,
    launch_cfg: Dict[str, Any],
    env_overrides: Dict[str, str],
    model_dir: pathlib.Path,
    python_bin: str,
    ref_pack: pathlib.Path,
    out_dir: pathlib.Path,
    repeats: int,
    run_holdout: bool,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    actual = out_dir / "eval_run" / "engine"
    checkout(source_engine_dir, actual, commit)

    def check_revision():
        repo = pygit2.Repository(str(actual))
        if repo.head.target != repo.revparse_single(commit).id or repo.status(untracked_files="no"):
            raise RuntimeError(f"{label} engine differs from requested commit {commit}")
        return str(repo.head.target)

    check_revision()
    pack_doc = json.loads(ref_pack.read_text(encoding="utf-8"))
    wl = pack_doc["payload"]["workload"]
    clean_launch = {
        k: v
        for k, v in (launch_cfg or {}).items()
        if k not in ("worker_extension_cls", "profiler_config") and not str(k).startswith("_")
    }
    check_launch(clean_launch)
    eng = ResidentSGLangEngine(
        run_dir=out_dir / "eval_run",
        model_path=model_dir,
        source_engine_dir=actual,
        python_bin=python_bin,
        speed_requests=int(wl["requests"]),
        speed_concurrency=int(wl["concurrency"]),
        speed_input_len=int(wl["input_len"]),
        speed_output_len=int(wl["output_len"]),
        engine_kind="vllm",
        initial_launch_overrides=clean_launch,
        reference_pack=str(ref_pack),
        strict_measurement=True,
        minimal_baseline=True,
        disable_hot_runtime=False,
        skip_runtime_profiling=True,
    )
    eng.env_overrides = dict(env_overrides or {})
    try:
        eng.setup_workspace_and_start(collect_profile=False, calibrate_performance=False)
        acc_ok, acc_reason, _, _ = eng._run_golden_accuracy(
            record_reference=False, allow_bf16_ulp=True
        )

        # Warmup full shape distribution once outside timed repeats (matches retest.py)
        if not acc_ok:
            raise RuntimeError(acc_reason)
        require_complete_measurement(eng._run_speed_once(), "warmup")

        primary_rows: List[Dict[str, Any]] = []
        for r_idx in range(repeats):
            res = measured(eng, "clean")
            primary_rows.append(
                {
                    "repeat": r_idx + 1,
                    "output_tok_s": res["output_tok_s"],
                    "latency_ms": res["latency_ms"],
                    "e2e_p95_ms": res.get("e2e_p95_ms"),
                    "error_rate": res["error_rate"],
                }
            )

        toks = [r["output_tok_s"] for r in primary_rows if r["error_rate"] == 0]
        out: Dict[str, Any] = {
            "label": label,
            "commit": commit,
            "lossless_ok": bool(acc_ok),
            "lossless_reason": acc_reason,
            "primary_repeats": primary_rows,
            "primary_median_tok_s": round(statistics.median(toks), 2) if toks else None,
            "primary_iqr_tok_s": _iqr(toks),
            "all_zero_error": all(r["error_rate"] == 0 for r in primary_rows),
        }

        if run_holdout and acc_ok:
            # Hold-out 1: Long-decode memory-bandwidth stress (32 req, 24 conc, 512 in, 256 out)
            bw_inputs = _build_holdout_buckets(eng, [512], 32)
            bw_res = eng._run_speed_subset(bw_inputs, concurrency=24, max_tokens_override=256)
            # Hold-out 2: Mixed heterogeneous length buckets (32 req, 16 conc, [256,1024,2048,3072], 128 out)
            mix_inputs = _build_holdout_buckets(eng, [256, 1024, 2048, 3072], 32)
            mix_res = eng._run_speed_subset(mix_inputs, concurrency=16, max_tokens_override=128)
            require_complete_measurement(bw_res, "bandwidth")
            require_complete_measurement(mix_res, "mixed")
            out["holdout_bandwidth_tok_s"] = (
                bw_res["output_tok_s"] if bw_res["error_rate"] == 0 else None
            )
            out["holdout_mixed_tok_s"] = (
                mix_res["output_tok_s"] if mix_res["error_rate"] == 0 else None
            )
            out["holdout_errors"] = int(bw_res.get("errors", 0)) + int(mix_res.get("errors", 0))
        out["engine_head"] = check_revision()
        return out
    except Exception as exc:
        add_log_context(exc, out_dir)
        raise
    finally:
        eng.stop_server()


def retest(batch, model_dir, arms, repeats=5):
    """Measure the frozen versions with no gateway or solver."""
    ref_pack = batch / "bootstrap/reference_pack.json"
    eval_root = batch / "clean_reeval"
    eval_root.mkdir(exist_ok=True)

    # Pick first valid arm's engine dir as clean baseline source
    first_arm = batch / arms[0]
    first_board = json.loads((first_arm / "shared_board.json").read_text())
    first_init = json.loads((first_arm / "baseline_initialization.json").read_text())
    base_commit = first_board["base_commit"]
    base_launch = first_init["launch"]

    rows: List[Dict[str, Any]] = []
    # 1. Clean Baseline (5x)
    rows.append(
        evaluate_candidate(
            label="Baseline_Minimal",
            source_engine_dir=first_arm / "engine",
            commit=base_commit,
            launch_cfg=base_launch,
            env_overrides={},
            model_dir=model_dir,
            python_bin=sys.executable,
            ref_pack=ref_pack,
            out_dir=eval_root / "Baseline_Minimal",
            repeats=repeats,
            run_holdout=True,
        )
    )

    # 3. Every completed search arm's final accepted commit & launch
    for arm in arms:
        arm_dir = batch / arm
        if not (arm_dir / "shared_board.json").is_file():
            raise FileNotFoundError(arm_dir / "shared_board.json")
        b = json.loads((arm_dir / "shared_board.json").read_text())
        eng_dir = arm_dir / "engine"
        commit = b.get("current_commit") or b.get("base_commit")
        acc_launch = _git_show_json(
            eng_dir,
            commit,
            "orsi_accepted_launch.json",
            b.get("current_launch") or base_launch,
        )
        acc_stage = _git_show_json(eng_dir, commit, "orsi_accepted_stage_overrides.json", {}) or {}
        rows.append(
            evaluate_candidate(
                label=arm,
                source_engine_dir=eng_dir,
                commit=commit,
                launch_cfg=acc_launch,
                env_overrides=acc_stage.get("env") or {},
                model_dir=model_dir,
                python_bin=sys.executable,
                ref_pack=ref_pack,
                out_dir=eval_root / arm,
                repeats=repeats,
                run_holdout=True,
            )
        )

    base_med = rows[0].get("primary_median_tok_s") or 1.0
    for r in rows:
        if r.get("primary_median_tok_s"):
            r["clean_speedup_x"] = round(r["primary_median_tok_s"] / base_med, 3)
        else:
            r["clean_speedup_x"] = None

    (batch / "clean_reeval_summary.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    return rows
