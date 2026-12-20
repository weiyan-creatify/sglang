"""Lightweight pickleable entrypoints for spawning SGLang worker subprocesses.

Importing ``sglang.srt.managers.scheduler`` or
``sglang.srt.managers.detokenizer_manager`` in the launcher process pulls in
GPU kernel libraries and manager modules that the launcher never executes
directly. Passing these trampolines to ``multiprocessing.Process`` or
``scheduler_prestart`` keeps those imports inside the worker processes.
"""

from typing import Optional


def run_scheduler_process(
    server_args,
    port_args,
    gpu_id: int,
    tp_rank: int,
    pp_rank: int,
    dp_rank: Optional[int],
    pipe_writer,
    display_tp_rank: Optional[int] = None,
    display_dp_rank: Optional[int] = None,
    display_moe_ep_rank: Optional[int] = None,
):
    from sglang.srt.entrypoints.dynamo_startup import (
        install_dynamo_disable_fast_path,
    )

    install_dynamo_disable_fast_path()
    from sglang.srt.managers.scheduler import run_scheduler_process as _run

    return _run(
        server_args,
        port_args,
        gpu_id,
        tp_rank,
        pp_rank,
        dp_rank,
        pipe_writer,
        display_tp_rank=display_tp_rank,
        display_dp_rank=display_dp_rank,
        display_moe_ep_rank=display_moe_ep_rank,
    )


def run_detokenizer_process(server_args, port_args):
    from sglang.srt.managers.detokenizer_manager import run_detokenizer_process as _run

    return _run(server_args, port_args)
