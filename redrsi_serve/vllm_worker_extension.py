"""Native vLLM & vLLM-Ascend worker inspection and safe out-of-graph Python hot-swap extension."""
import enum
import importlib
import inspect
import json
import os
import pathlib
import sys
import time
import traceback
from typing import Any, Callable, Dict, List, Optional, Tuple

_VLLM_ACTIVE_RESTORERS: List[Callable[[], None]] = []
_VLLM_GRAPH_RECAPTURED_DIRTY: bool = False


class RSIWorkerExtension:
    def _vllm_uses_captured_graphs(self) -> bool:
        if bool(getattr(getattr(self, "model_config", None), "enforce_eager", False)):
            return False
        g_mode = str(getattr(getattr(self, "compilation_config", None), "cudagraph_mode", "NONE") or "NONE").upper()
        return g_mode not in ("NONE", "0", "CUDAGRAPHMODE.NONE", "")

    def _clear_and_recapture_vllm_graphs(self) -> Tuple[bool, List[str]]:
        """Clear CUDAGraphWrapper / ACLGraphWrapper cached entries and recapture in-place (0s weight reload)."""
        if not self._vllm_uses_captured_graphs():
            return False, []
        runner = getattr(self, "model_runner", None)
        if runner is None or not hasattr(runner, "capture_model"):
            return False, []

        import gc

        cleared_wrappers = 0
        cg_mod = sys.modules.get("vllm.compilation.cuda_graph")
        if cg_mod is not None and hasattr(cg_mod, "CUDAGraphWrapper"):
            cls_cg = getattr(cg_mod, "CUDAGraphWrapper")
            if hasattr(cls_cg, "clear_all_graphs"):
                cls_cg.clear_all_graphs()
                cleared_wrappers += 1

        acg_mod = sys.modules.get("vllm_ascend.compilation.acl_graph")
        if acg_mod is not None and hasattr(acg_mod, "_acl_graph_wrappers"):
            for w in list(getattr(acg_mod, "_acl_graph_wrappers", ()) or ()):
                entries = getattr(w, "concrete_aclgraph_entries", None)
                if isinstance(entries, dict):
                    entries.clear()
                    w.first_run_finished = False
                    cleared_wrappers += 1

        for obj in gc.get_objects():
            t_name = type(obj).__name__
            if t_name in ("CUDAGraphWrapper", "ACLGraphWrapper"):
                for attr_n in ("concrete_cudagraph_entries", "concrete_aclgraph_entries"):
                    d = getattr(obj, attr_n, None)
                    if isinstance(d, dict) and d:
                        d.clear()
                        cleared_wrappers += 1
                if hasattr(obj, "first_run_finished"):
                    try:
                        obj.first_run_finished = False
                    except Exception:
                        pass
            elif "cudagraphmanager" in t_name.lower() or "aclgraphmanager" in t_name.lower():
                d_g = getattr(obj, "graphs", None)
                if isinstance(d_g, dict) and d_g:
                    d_g.clear()
                    cleared_wrappers += 1

        # ModelRunner V2 (`vllm/v1/worker/gpu/cudagraph_utils.py`) stores `BatchExecutionDescriptor -> CUDAGraph` in `runner.cudagraph_manager.graphs`
        for mgr_attr in ("cudagraph_manager", "aclgraph_manager", "graph_manager"):
            mgr = getattr(runner, mgr_attr, None)
            if mgr is not None:
                for g_attr in ("graphs", "concrete_cudagraph_entries", "concrete_aclgraph_entries"):
                    d = getattr(mgr, g_attr, None)
                    if isinstance(d, dict) and d:
                        d.clear()
                        cleared_wrappers += 1

        enc_mgr = getattr(runner, "encoder_cudagraph_manager", None)
        if enc_mgr is not None:
            for attr_n in ("graphs", "concrete_cudagraph_entries"):
                d = getattr(enc_mgr, attr_n, None)
                if isinstance(d, dict):
                    d.clear()

        # Critical for Ascend `torch_npu` (`NPUCachingAllocator`): freeing all previous NPUGraph instances
        # drops the C++ graph pool `use_count` to 0 and releases the pool handle. Allocate a fresh global
        # graph pool handle before `capture_model()` so `capture_pool(self.pool)` never hits `use_count > 0` assert!
        gc.collect()
        plat_mod = sys.modules.get("vllm.platforms")
        cur_plat = getattr(plat_mod, "current_platform", None) if plat_mod is not None else None
        if cur_plat is not None and hasattr(cur_plat, "graph_pool_handle"):
            try:
                cur_plat.__class__._global_graph_pool = None
                fresh_pool = cur_plat.get_global_graph_pool()
                for mgr_attr in ("cudagraph_manager", "aclgraph_manager", "graph_manager"):
                    mgr = getattr(runner, mgr_attr, None)
                    if mgr is not None and hasattr(mgr, "pool") and getattr(mgr, "pool", None) is not None:
                        mgr.pool = fresh_pool
                for obj in gc.get_objects():
                    if type(obj).__name__ in ("ACLGraphWrapper", "CUDAGraphWrapper") or "cudagraphmanager" in type(obj).__name__.lower():
                        if hasattr(obj, "graph_pool") and getattr(obj, "graph_pool", None) is not None:
                            obj.graph_pool = fresh_pool
                        if hasattr(obj, "pool") and getattr(obj, "pool", None) is not None:
                            obj.pool = fresh_pool
            except Exception:
                pass

        runner.capture_model()
        g_mode = str(getattr(getattr(self, "compilation_config", None), "cudagraph_mode", "GRAPH"))
        return True, [f"vllm:{g_mode}(cleared={cleared_wrappers})"]

    def _hot_code_vllm(self, command: Dict[str, Any]) -> Dict[str, Any]:
        global _VLLM_ACTIVE_RESTORERS, _VLLM_GRAPH_RECAPTURED_DIRTY
        from redrsi_serve.sglang_hot_hook import (
            _CALL_COUNTS,
            _ColdImportRequiredError,
            _EAGER_CALL_COUNTS,
            _changed_module_code,
            _wrap_callable_with_counter,
        )

        _CALL_COUNTS.clear()
        _EAGER_CALL_COUNTS.clear()
        importlib.invalidate_caches()
        t0 = time.monotonic()
        restorers: List[Callable[[], None]] = []
        rebound_symbols: List[str] = []
        touched_classes: List[str] = []
        modules_payload = list(command.get("modules") or [])
        want_recapture = bool(command.get("recapture_decode_graph", True))

        # Make vLLM `@CustomOp.register(name)` / `@PluggableLayer.register(name)` idempotent during hot-rebind `exec`
        # so modifying a method inside a registered CustomOp subclass never fails with `AssertionError: Duplicate op name`.
        reg_patches: List[Tuple[Any, str, Any]] = []
        custom_op_mod = sys.modules.get("vllm.model_executor.custom_op")
        if custom_op_mod is not None:
            mod_op_reg = getattr(custom_op_mod, "op_registry", None)
            mod_oot_reg = getattr(custom_op_mod, "op_registry_oot", None)
            for reg_cls_name in ("CustomOp", "PluggableLayer"):
                reg_cls = getattr(custom_op_mod, reg_cls_name, None)
                if reg_cls is None:
                    continue
                orig_reg_fn = getattr(reg_cls, "__dict__", {}).get("register")
                op_reg_dict = getattr(reg_cls, "op_registry", None)
                if not isinstance(op_reg_dict, dict):
                    op_reg_dict = mod_op_reg
                if orig_reg_fn is not None and isinstance(op_reg_dict, dict):
                    def _idempotent_register(cls, name: str, *args, _orig=orig_reg_fn, _d=op_reg_dict, **kwargs):
                        if name in _d:
                            def _noop(subcls):
                                try:
                                    subcls.name = name
                                except Exception:
                                    pass
                                return subcls
                            return _noop
                        return _orig.__get__(None, cls)(name, *args, **kwargs)

                    setattr(reg_cls, "register", classmethod(_idempotent_register))
                    reg_patches.append((reg_cls, "register", orig_reg_fn))
                orig_oot_fn = getattr(reg_cls, "__dict__", {}).get("register_oot")
                oot_reg_dict = getattr(reg_cls, "op_registry_oot", None)
                if not isinstance(oot_reg_dict, dict):
                    oot_reg_dict = mod_oot_reg
                if orig_oot_fn is not None and isinstance(oot_reg_dict, dict):
                    def _idempotent_register_oot(cls, _decorated=None, name=None, *args, _orig=orig_oot_fn, _d=oot_reg_dict, **kwargs):
                        def _decorator(subcls):
                            reg_name = name if name is not None else cls.__name__
                            if reg_name in _d:
                                try:
                                    subcls.name = reg_name
                                except Exception:
                                    pass
                                return subcls
                            return _orig.__get__(None, cls)(name=name, *args, **kwargs)(subcls)
                        if isinstance(_decorated, type):
                            return _decorator(_decorated)
                        return _decorator

                    setattr(reg_cls, "register_oot", classmethod(_idempotent_register_oot))
                    reg_patches.append((reg_cls, "register_oot", orig_oot_fn))

        try:
            for m_entry in modules_payload:
                mod_name = str(m_entry["module_name"])
                new_source = str(m_entry["new_source"])
                mod = sys.modules.get(mod_name)
                if mod is None:
                    mod = importlib.import_module(mod_name)
                file_path = getattr(mod, "__file__", mod_name) or mod_name
                old_mod_dict = dict(mod.__dict__)
                exec_ns = dict(mod.__dict__)
                original_source = m_entry.get("original_source")
                code_obj = (
                    _changed_module_code(original_source, new_source, file_path)
                    if original_source is not None
                    else compile(new_source, file_path, "exec")
                )
                exec(code_obj, exec_ns)
                for name, new_val in exec_ns.items():
                    if name.startswith("__") and name.endswith("__"):
                        continue
                    old_val = old_mod_dict.get(name, inspect.Parameter.empty)
                    if old_val is new_val:
                        continue
                    if inspect.isclass(old_val) and inspect.isclass(new_val):
                        if issubclass(old_val, enum.Enum):
                            continue
                        cls_full = f"{mod_name}.{name}"
                        for attr_k, attr_v in new_val.__dict__.items():
                            if attr_k in ("__dict__", "__weakref__", "__doc__", "__module__", "__annotations__", "__slots__"):
                                continue
                            had_attr = attr_k in old_val.__dict__
                            prev_attr = old_val.__dict__.get(attr_k)
                            if prev_attr is attr_v:
                                continue
                            sym_tag = f"{mod_name.rsplit('.', 1)[-1]}:{name}.{attr_k}"
                            wrapped_attr = _wrap_callable_with_counter(attr_v, sym_tag)
                            try:
                                setattr(old_val, attr_k, wrapped_attr)
                            except (AttributeError, TypeError):
                                continue
                            rebound_symbols.append(sym_tag)
                            touched_classes.append(cls_full)

                            def _restore_cls(c=old_val, k=attr_k, had=had_attr, pv=prev_attr) -> None:
                                if had:
                                    setattr(c, k, pv)
                                else:
                                    try:
                                        delattr(c, k)
                                    except AttributeError:
                                        pass

                            restorers.append(_restore_cls)
                            if attr_k in ("forward_cuda", "forward_native", "forward_hip", "forward_cpu", "forward_xpu", "forward_tpu", "forward_oot"):
                                _live_model = getattr(getattr(self, "model_runner", None), "model", None)
                                if _live_model is not None and hasattr(_live_model, "modules"):
                                    for _sub_m in _live_model.modules():
                                        if isinstance(_sub_m, old_val):
                                            _prev_fm = getattr(_sub_m, "_forward_method", None)
                                            if getattr(_prev_fm, "__name__", None) == attr_k:
                                                _sub_m._forward_method = getattr(_sub_m, attr_k)

                                                def _restore_fm(inst=_sub_m, pfm=_prev_fm) -> None:
                                                    inst._forward_method = pfm

                                                restorers.append(_restore_fm)
                        continue

                    sym_tag = f"{mod_name.rsplit('.', 1)[-1]}:{name}"
                    bound_val = _wrap_callable_with_counter(new_val, sym_tag)
                    mod.__dict__[name] = bound_val
                    rebound_symbols.append(sym_tag)

                    def _restore_mod(m=mod, k=name, ov=old_val) -> None:
                        if ov is inspect.Parameter.empty:
                            m.__dict__.pop(k, None)
                        else:
                            m.__dict__[k] = ov

                    restorers.append(_restore_mod)
                    if old_val is not inspect.Parameter.empty and (callable(old_val) or hasattr(old_val, "run")):
                        for sm_name, sm_obj in list(sys.modules.items()):
                            if sm_obj is None or sm_obj is mod or not sm_name.startswith(("vllm", "sglang")):
                                continue
                            sm_dict = getattr(sm_obj, "__dict__", None)
                            if isinstance(sm_dict, dict) and sm_dict.get(name) is old_val:
                                sm_dict[name] = bound_val

                                def _restore_alias(td=sm_dict, k=name, ov=old_val) -> None:
                                    td[k] = ov

                                restorers.append(_restore_alias)

            graph_recaptured = False
            graph_stages: List[str] = []
            if want_recapture and self._vllm_uses_captured_graphs():
                graph_recaptured, graph_stages = self._clear_and_recapture_vllm_graphs()
                if graph_recaptured:
                    _VLLM_GRAPH_RECAPTURED_DIRTY = True

                # Distinguish VLLM_COMPILE FX-inlined active layer vs genuine dead branch:
                # If an instantiated `nn.Module` class in `runner.model` was modified, `capture_model()` ran
                # dummy forwards, yet `_CALL_COUNTS` is still 0 while `VLLM_COMPILE` is active, FX traced the old bytecode!
                comp_mode = getattr(getattr(self, "compilation_config", None), "mode", 0)
                comp_active = str(comp_mode) not in ("0", "NONE", "CompilationMode.NONE", "")
                if (
                    comp_active
                    and rebound_symbols
                    and touched_classes
                    and all(_CALL_COUNTS.get(s, 0) == 0 for s in rebound_symbols)
                ):
                    model = getattr(getattr(self, "model_runner", None), "model", None)
                    live_cls_names = set()
                    if model is not None and hasattr(model, "modules"):
                        for sub_m in model.modules():
                            c = type(sub_m)
                            live_cls_names.add(f"{c.__module__}.{c.__qualname__}")
                            live_cls_names.add(c.__name__)
                    if any(tc in live_cls_names or tc.rsplit(".", 1)[-1] in live_cls_names for tc in touched_classes):
                        for fn in reversed(restorers):
                            try:
                                fn()
                            except Exception:
                                pass
                        self._clear_and_recapture_vllm_graphs()
                        _VLLM_GRAPH_RECAPTURED_DIRTY = False
                        _CALL_COUNTS.clear()
                        _EAGER_CALL_COUNTS.clear()
                        return {
                            "ok": False,
                            "server_untouched": True,
                            "needs_cold_restart": True,
                            "recovery_required": False,
                            "error": (
                                f"Modified symbol(s) {rebound_symbols[:4]} belong to an FX-inlined VLLM_COMPILE subgraph; "
                                "reverted cleanly in-place for cached reload"
                            ),
                        }
        except _ColdImportRequiredError as exc:
            for fn in reversed(restorers):
                try:
                    fn()
                except Exception:
                    pass
            return {
                "ok": False,
                "server_untouched": True,
                "needs_cold_restart": True,
                "recovery_required": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
        except Exception as exc:
            for fn in reversed(restorers):
                try:
                    fn()
                except Exception:
                    pass
            if _VLLM_GRAPH_RECAPTURED_DIRTY:
                try:
                    self._clear_and_recapture_vllm_graphs()
                    _VLLM_GRAPH_RECAPTURED_DIRTY = False
                except Exception:
                    pass
            return {
                "ok": False,
                "recovery_required": True,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-1200:],
            }
        finally:
            for r_cls, r_attr, r_orig in reversed(reg_patches):
                try:
                    setattr(r_cls, r_attr, r_orig)
                except Exception:
                    pass

        _VLLM_ACTIVE_RESTORERS = list(_VLLM_ACTIVE_RESTORERS) + restorers
        return {
            "ok": True,
            "rebound_symbols": rebound_symbols[:30],
            "graph_recaptured": graph_recaptured,
            "graph_stages_recaptured": graph_stages,
            "elapsed_s": round(time.monotonic() - t0, 3),
        }

    def _revert_vllm(self) -> Dict[str, Any]:
        global _VLLM_ACTIVE_RESTORERS, _VLLM_GRAPH_RECAPTURED_DIRTY
        from sglang_hot_hook import _CALL_COUNTS, _EAGER_CALL_COUNTS
        _CALL_COUNTS.clear()
        _EAGER_CALL_COUNTS.clear()
        errs: List[str] = []
        for fn in reversed(_VLLM_ACTIVE_RESTORERS):
            try:
                fn()
            except Exception as exc:
                errs.append(str(exc))
        _VLLM_ACTIVE_RESTORERS = []
        if _VLLM_GRAPH_RECAPTURED_DIRTY:
            try:
                self._clear_and_recapture_vllm_graphs()
                _VLLM_GRAPH_RECAPTURED_DIRTY = False
            except Exception as exc:
                errs.append(f"graph_revert: {exc}")
        return {"ok": not errs, "errors": errs}

    def orsi_control(self, serialized):
        global _VLLM_ACTIVE_RESTORERS, _VLLM_GRAPH_RECAPTURED_DIRTY
        command = json.loads(serialized)
        root = os.environ.get("OPEN_RSI_V12_CMD_DIR", "")
        if not root or command.get("run_dir") != root:
            raise ValueError("Worker belongs to a different experiment generation")
        generation = os.environ.get("OPEN_RSI_ENGINE_GENERATION", "")
        if not generation or command.get("generation") != generation:
            raise ValueError("Worker process generation mismatch")

        action = command.get("action")
        if action == "profile_detach":
            self.profiler = None
            return {"ok": True, "run_dir": root, "rank": int(self.rank),
                    "dp_rank": int(getattr(self.parallel_config, "data_parallel_rank", 0))}
        if action == "operator_probe":
            from orsi_operator_probe import execute_operator_probe
            result = execute_operator_probe(command["spec"], str(self.device), pathlib.Path(root) / "operator_probe_sources")
            result.update(rank=int(self.rank), dp_rank=int(getattr(self.parallel_config, "data_parallel_rank", 0)))
            return result
        if action == "hot_code":
            return self._hot_code_vllm(command)
        if action == "revert":
            return self._revert_vllm()
        if action == "reset_stats":
            from sglang_hot_hook import _EAGER_CALL_COUNTS
            for k in list(_EAGER_CALL_COUNTS.keys()):
                _EAGER_CALL_COUNTS[k] = 0
            return {"ok": True}
        if action == "freeze_stats":
            from sglang_hot_hook import _CALL_COUNTS, _EAGER_CALL_COUNTS, _disable_call_counters
            _disable_call_counters()
            return {"ok": True, "call_counts": dict(_CALL_COUNTS), "eager_call_counts": dict(_EAGER_CALL_COUNTS)}
        if action == "get_stats":
            from sglang_hot_hook import _CALL_COUNTS, _EAGER_CALL_COUNTS
            mem_gb = 0.0
            torch = sys.modules.get("torch")
            try:
                if torch is not None:
                    if hasattr(torch, "npu") and torch.npu.is_available():
                        mem_gb = round(float(torch.npu.memory_allocated()) / (1024 ** 3), 2)
                    elif hasattr(torch, "cuda") and torch.cuda.is_available():
                        mem_gb = round(float(torch.cuda.memory_allocated()) / (1024 ** 3), 2)
            except Exception:
                pass
            return {"ok": True, "call_counts": dict(_CALL_COUNTS), "eager_call_counts": dict(_EAGER_CALL_COUNTS), "mem_allocated_gb": mem_gb}
        if action == "commit":
            _VLLM_ACTIVE_RESTORERS = []
            _VLLM_GRAPH_RECAPTURED_DIRTY = False
            return {"ok": True, "committed": True}
        if action != "ping":
            raise ValueError("Unsupported worker control action")
        if command.get("count_replays"):
            import torch
            cls = torch.cuda.CUDAGraph
            if not hasattr(cls, "_rsi_replays"):
                original = cls.replay
                cls._rsi_replays = 0

                def counted_replay(graph, *args, **kwargs):
                    result = original(graph, *args, **kwargs)
                    cls._rsi_replays += 1
                    return result

                cls.replay = counted_replay
            return dict(ok=True, generation=generation, replays=cls._rsi_replays,
                        graph_mode=str(self.compilation_config.cudagraph_mode),
                        enforce_eager=bool(self.model_config.enforce_eager))

        pid = os.getpid()
        birth = pathlib.Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19]
        pathlib.Path(root, f"hook_install_{pid}.json").write_text(json.dumps({
            "pid": pid, "starttime": birth, "target": "vllm_worker_extension", "patched": True}))
        parallel = self.parallel_config
        runner = self.model_runner
        cuda_device = None
        if str(self.device).startswith("cuda"):
            torch = sys.modules.get("torch")
            if torch is not None and torch.cuda.is_initialized():
                prop = torch.cuda.get_device_properties(self.device)
                cuda_device = {"name": prop.name, "capability": [prop.major, prop.minor], "memory_bytes": prop.total_memory}
        module_types = {}
        model = getattr(runner, "model", None)
        if model is not None:
            modules = model.modules() if hasattr(model, "modules") else [model]
            for module in modules:
                cls = type(module); name = cls.__module__ + "." + cls.__qualname__
                if name in module_types:
                    continue
                try:
                    source = inspect.getsourcefile(cls)
                except (TypeError, OSError):
                    source = None
                module_types[name] = {"class": name, "source_file": source}
                if len(module_types) >= 128:
                    break
        graph_objects = {}
        for name, value in vars(runner).items():
            if "graph" in name and not name.startswith("__"):
                graph_objects[name] = {"type": type(value).__name__}
                if isinstance(value, (dict, list, tuple)):
                    graph_objects[name]["entries"] = len(value)
                elif isinstance(value, (str, int, bool, type(None))):
                    graph_objects[name]["value"] = value
        return {
            "ok": True, "run_dir": root, "generation": generation, "pid": pid, "starttime": birth,
            "rank": int(self.rank), "local_rank": int(self.local_rank),
            "dp_rank": int(getattr(parallel, "data_parallel_rank", 0)),
            "tensor_parallel_size": int(parallel.tensor_parallel_size),
            "data_parallel_size": int(parallel.data_parallel_size),
            "runner_class": type(runner).__module__ + "." + type(runner).__qualname__,
            "device": str(self.device), "graph_objects": graph_objects,
            "cuda_runtime_device": cuda_device,
            "loaded_module_types": list(module_types.values()),
            "graph_mode": str(self.compilation_config.cudagraph_mode),
            "compilation_mode": str(getattr(self.compilation_config, "mode", "")),
            "enforce_eager": bool(self.model_config.enforce_eager),
            "max_num_seqs": int(self.scheduler_config.max_num_seqs),
            "max_num_batched_tokens": int(self.scheduler_config.max_num_batched_tokens),
            "capabilities": {"inspection": True, "hot_update": True, "graph_recapture": True},
        }
