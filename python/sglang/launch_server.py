"""Launch the inference server."""

import asyncio
import os
import sys
import warnings

from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.entrypoints.startup_gc import no_full_gc
from sglang.srt.plugins import load_plugins
from sglang.srt.server_args import prepare_server_args
from sglang.srt.utils import kill_process_tree
from sglang.srt.utils.log_utils import suppress_noisy_warnings
from sglang.srt.utils.weight_page_cache_prefetch import (
    maybe_start_weight_page_cache_prefetch,
)

suppress_noisy_warnings()


def run_server(server_args):
    """Start the server server_args selects: encoder (HTTP or gRPC), Ray, or HTTP."""
    # `prepare_server_args` returns raw input. Resolve it before any server
    # starts, so that its checks, among them that `--grpc-mode` requires
    # `--encoder-only`, run first.
    maybe_start_weight_page_cache_prefetch(server_args)
    with no_full_gc():  # resolving imports what the model's overrides need
        server_args.resolve_once()
    cfg = resolving_view(server_args)

    if cfg.encoder_only:
        # For encoder disaggregation
        if cfg.grpc_mode:
            from sglang.srt.disaggregation.encoder.grpc_server import (
                serve_grpc_encoder,
            )

            asyncio.run(serve_grpc_encoder(server_args))
        else:
            from sglang.srt.disaggregation.encoder.http_server import launch_server

            launch_server(server_args)
    elif cfg.use_ray:
        # Ray mode: HTTP mode with Ray backend.
        try:
            from sglang.srt.ray.http_server import launch_server
        except ImportError:
            raise ImportError(
                "Ray is required for --use-ray mode. "
                "Install it with: pip install 'sglang[ray]'"
            )

        launch_server(server_args)
    else:
        # Default mode: HTTP mode. Hand off to the schedulers before importing
        # http_server (FastAPI, Uvicorn, OpenAI/Anthropic routes) so those
        # imports overlap with scheduler NCCL init, model loading, and graph
        # setup instead of delaying scheduler handoff.
        with no_full_gc():
            from sglang.srt.entrypoints.engine import (
                Engine,
                init_tokenizer_manager,
                reserve_http_socket,
            )
            from sglang.srt.managers.scheduler_entry import (
                run_detokenizer_process,
                run_scheduler_process,
            )
            from sglang.srt.runtime_context import get_parallel

        reserved_socket = reserve_http_socket(server_args)
        reserved_metrics_socket = None
        http_server_mod = None

        def _preload_http_server():
            nonlocal http_server_mod
            with no_full_gc():
                from sglang.srt.entrypoints import http_server as _hs

            http_server_mod = _hs

        try:
            (
                tokenizer_manager,
                template_manager,
                port_args,
                scheduler_init_result,
                subprocess_watchdog,
                _weight_cache_daemon_procs,
            ) = Engine._launch_subprocesses(
                server_args=server_args,
                init_tokenizer_manager_func=init_tokenizer_manager,
                run_scheduler_process_func=run_scheduler_process,
                run_detokenizer_process_func=run_detokenizer_process,
                while_waiting_for_ready=_preload_http_server,
            )
            reserved_metrics_socket = scheduler_init_result.reserved_metrics_socket
            if get_parallel().node_rank >= 1:
                return
            if http_server_mod is None:
                _preload_http_server()
            http_server_mod._limit_tokenizer_intra_op_threads()
            http_server_mod._run_launched_server(
                server_args=server_args,
                tokenizer_manager=tokenizer_manager,
                template_manager=template_manager,
                port_args=port_args,
                scheduler_init_result=scheduler_init_result,
                subprocess_watchdog=subprocess_watchdog,
                reserved_socket=reserved_socket,
                reserved_metrics_socket=reserved_metrics_socket,
            )
        finally:
            if reserved_socket is not None:
                reserved_socket.close()
            if reserved_metrics_socket is not None:
                reserved_metrics_socket.close()


if __name__ == "__main__":
    warnings.warn(
        "'python -m sglang.launch_server' is still supported, but "
        "'sglang serve' is the recommended entrypoint.\n"
        "  Example: sglang serve --model-path <model> [options]",
        UserWarning,
        stacklevel=1,
    )

    load_plugins()

    server_args = prepare_server_args(sys.argv[1:])

    try:
        run_server(server_args)
    finally:
        kill_process_tree(os.getpid(), include_parent=False)
