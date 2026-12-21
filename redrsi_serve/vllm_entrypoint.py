"""vLLM server with authenticated RedRSI worker control, including v0.19.1."""
import asyncio
import hmac
import json
import os
import sys
from typing import Any, Dict

_COLLECTIVE_RPC_ACTIONS = frozenset({
    "ping", "operator_probe", "hot_code", "revert",
    "reset_stats", "freeze_stats", "get_stats", "commit",
})


async def _call_utility_all_async(core: Any, method: str, *args: Any):
    if hasattr(core, "call_utility_all_async"):
        return await core.call_utility_all_async(method, *args)
    engines = getattr(core, "core_engines", None)
    if engines:
        return list(await asyncio.gather(*(core._call_utility_async(method, *args, engine=e) for e in engines)))
    return [await core.call_utility_async(method, *args)]


def attach_control(app: Any) -> Any:
    from fastapi import HTTPException, Request

    token = os.environ.get("OPEN_RSI_CONTROL_TOKEN", "")
    if not token:
        raise RuntimeError("Resident control requires a generation-specific token")

    async def control(request: Request) -> Dict[str, Any]:
        auth_header = request.headers.get("authorization", "")
        if not hmac.compare_digest(auth_header, f"Bearer {token}"):
            raise HTTPException(status_code=401, detail="Invalid experiment control token")

        command = await request.json()
        action = command.get("action")
        client = request.app.state.engine_client
        core = client.engine_core

        if action in _COLLECTIVE_RPC_ACTIONS:
            command["run_dir"] = os.environ["OPEN_RSI_V12_CMD_DIR"]
            command["generation"] = os.environ["OPEN_RSI_ENGINE_GENERATION"]
            result = await asyncio.wait_for(
                _call_utility_all_async(
                    core, "collective_rpc", "orsi_control", 60, (json.dumps(command),), {}
                ),
                timeout=65,
            )
            return {"results": [worker for group in result for worker in group]}

        if action == "flush_cache":
            results = await asyncio.wait_for(
                _call_utility_all_async(core, "reset_prefix_cache"),
                timeout=25,
            )
            return {"results": results}

        if action == "profile_start":
            await client.start_profile(profile_prefix=command.get("profile_prefix"))
            return {"ok": True}

        if action == "profile_stop":
            await client.stop_profile()
            detach = {
                "action": "profile_detach",
                "run_dir": os.environ["OPEN_RSI_V12_CMD_DIR"],
                "generation": os.environ["OPEN_RSI_ENGINE_GENERATION"],
            }
            groups = await _call_utility_all_async(
                core, "collective_rpc", "orsi_control", 20, (json.dumps(detach),), {}
            )
            return {"ok": all(worker.get("ok") for group in groups for worker in group)}

        raise HTTPException(status_code=400, detail="Unsupported control action")

    app.add_api_route("/orsi/control", control, methods=["POST"])
    return app


def _run_headless_worker() -> None:
    from vllm.entrypoints.cli.serve import run_headless
    try:
        from vllm.entrypoints.launchers.cli_args import make_arg_parser, validate_parsed_serve_args
        from vllm.entrypoints.serve.utils.api_utils import cli_env_setup
    except ModuleNotFoundError:
        from vllm.entrypoints.openai.cli_args import make_arg_parser, validate_parsed_serve_args
        from vllm.entrypoints.utils import cli_env_setup
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    import vllm.logger as vllm_logger

    cli_env_setup()
    parser = make_arg_parser(FlexibleArgumentParser(description="vLLM Headless DP/TP Worker"))
    args = parser.parse_args()
    if getattr(args, "api_server_count", None) is None:
        args.api_server_count = 0
    if hasattr(vllm_logger, "configure_logging_from_args"):
        vllm_logger.configure_logging_from_args(args)
    validate_parsed_serve_args(args)
    run_headless(args)


def main() -> None:
    if "--headless" in sys.argv[1:]:
        _run_headless_worker()
        return

    try:
        from vllm.entrypoints.launchers.api_server import entry
    except ModuleNotFoundError:
        import uvloop
        from vllm.entrypoints.openai import api_server as entry
        from vllm.entrypoints.openai.cli_args import make_arg_parser, validate_parsed_serve_args
        from vllm.entrypoints.utils import cli_env_setup
        from vllm.utils.argparse_utils import FlexibleArgumentParser

        original_build_app = entry.build_app
        entry.build_app = lambda *args, **kwargs: attach_control(original_build_app(*args, **kwargs))
        cli_env_setup()
        parser = make_arg_parser(FlexibleArgumentParser(description="vLLM OpenAI-Compatible RESTful API server."))
        args = parser.parse_args()
        validate_parsed_serve_args(args)
        uvloop.run(entry.run_server(args))
        return

    original_build_app = entry.build_app
    entry.build_app = lambda *args, **kwargs: attach_control(original_build_app(*args, **kwargs))
    entry.main()


if __name__ == "__main__":
    main()
