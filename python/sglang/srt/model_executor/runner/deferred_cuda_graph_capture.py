# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Progressive / idle CUDA graph capture for faster cold start.

At startup, only a small core ladder of batch sizes (e.g., ``bs <= 32``, ~8
graphs) is captured synchronously so the server becomes ready immediately.
The remaining batch sizes are captured one per idle scheduler tick in TP
lockstep:

1. Largest batch size first (carves the peak graph-pool allocation once).
2. Coarse power-of-two / 1.5x ladder across ``(startup_max_bs, max_bs]`` so
   every batch size hits a CUDA graph with <= 1.5x padding within ~2-3 s.
3. All remaining fine-grained buckets descending so steady-state reaches
   100% of the full bucket list with zero padding.

Every runner's static input buffers and attention backend metadata remain sized
to ``max_bs`` from startup, and all index buffers are reset to reserved dummy
slot 0 before each idle capture step so live radix-cached KV slots (>= 1) are
never touched.
"""

from __future__ import annotations

import bisect
import contextlib
import logging
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

from sglang.srt.environ import envs
from sglang.srt.model_executor.runner_backend.breakable_cuda_graph_backend import (
    BreakableCudaGraphBackend,
)
from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import (
    FullCudaGraphBackend,
)
from sglang.srt.runtime_context import (
    get_exec,
    get_observability,
    get_parallel,
    get_spec,
)
from sglang.srt.utils.foundry_adapter import get_foundry_adapter

logger = logging.getLogger(__name__)

# Minimum number of batch sizes before deferring makes sense (keeps small test
# suites and explicit tiny --cuda-graph-bs lists completely synchronous).
_MIN_TOTAL_BUCKETS_TO_DEFER = 11
# Wait this long after startup or the last busy batch before starting idle
# capture so readiness probes (/health_generate) and immediate traffic never
# wait behind an idle capture step.
_DEFAULT_IDLE_DELAY_S = 1.0
# Sleep slice while waiting out the idle quiet window so incoming requests are
# ingested within ~20 ms instead of blocking in IdleSleeper.
_IDLE_POLL_SLEEP_S = 0.02


def _is_coarse_ladder_size(bs: int) -> bool:
    """Powers of two and 1.5x midpoints (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, ...)."""
    if bs <= 0:
        return False
    if (bs & (bs - 1)) == 0:
        return True
    if bs % 3 == 0:
        q = bs // 3
        return q > 0 and (q & (q - 1)) == 0
    return False


def split_startup_and_deferred_bs(
    full_capture_bs: Sequence[int],
    *,
    startup_max_bs: int,
    disable_padding: bool = False,
) -> Tuple[List[int], List[int]]:
    """Split sorted ``full_capture_bs`` into ``(startup_bs, deferred_queue)``.

    ``startup_bs`` is returned sorted ascending. ``deferred_queue`` is returned
    in capture order (pop from index 0): peak ``max_bs`` first, then coarse
    ladder descending, then remaining large sizes descending, then remaining
    small sizes descending.
    """
    full = sorted(set(full_capture_bs))
    if (
        startup_max_bs <= 0
        or len(full) < _MIN_TOTAL_BUCKETS_TO_DEFER
        or full[-1] <= startup_max_bs
    ):
        return full, []

    small_all = [bs for bs in full if bs <= startup_max_bs]
    if not small_all:
        small_all = [full[0]]

    if disable_padding:
        startup = list(small_all)
    else:
        # Keep a sparse core ladder (<= 1.5x gap) covering [min, max] of small_all.
        startup_set = {small_all[0], small_all[-1]}
        for bs in small_all:
            if _is_coarse_ladder_size(bs):
                startup_set.add(bs)
        startup = sorted(startup_set)

    remaining = [bs for bs in full if bs not in set(startup)]
    if not remaining:
        return full, []

    # Tier 1: max remaining first (pre-allocates peak graph pool once), then
    # coarse ladder sizes above startup_max_bs descending.
    peak = remaining[-1]
    tier1: List[int] = [peak]
    tier1_set = {peak}
    for bs in reversed(remaining):
        if bs in tier1_set:
            continue
        if bs > startup_max_bs and _is_coarse_ladder_size(bs):
            tier1.append(bs)
            tier1_set.add(bs)

    # Tier 2: remaining large sizes (> startup_max_bs) descending.
    tier2 = [
        bs for bs in reversed(remaining) if bs not in tier1_set and bs > startup_max_bs
    ]
    # Tier 3: remaining fine small sizes (<= startup_max_bs) descending.
    tier3 = [
        bs for bs in reversed(remaining) if bs not in tier1_set and bs <= startup_max_bs
    ]

    return startup, tier1 + tier2 + tier3


def should_defer_cuda_graph_capture(runner: Any) -> bool:
    """Whether ``runner`` is eligible for progressive startup + idle capture."""
    if envs.SGLANG_CUDA_GRAPH_STARTUP_MAX_BS.get() <= 0:
        return False

    # Only allow runner classes that DeferredCudaGraphCapturer knows how to
    # reset buffers for and drive safely during Scheduler.on_idle().
    cls_name = type(runner).__name__
    if cls_name not in (
        "DecodeCudaGraphRunner",
        "EAGLEDraftCudaGraphRunner",
        "EAGLEDraftExtendCudaGraphRunner",
    ):
        return False

    if get_foundry_adapter().enabled:
        return False
    backend = getattr(runner, "backend", None)
    if not isinstance(backend, FullCudaGraphBackend):
        return False
    if getattr(backend, "_reuse_output_buffer", False):
        return False

    if getattr(runner, "ragged_verify_mode", False):
        return False
    if getattr(runner, "enable_profile_cuda_graph", False):
        return False
    if getattr(runner, "enable_two_batch_overlap", False):
        return False
    if getattr(runner, "is_dllm", False):
        return False
    if getattr(runner, "specialized_batches", None):
        return False

    # Lockstep idle capture requires all ranks in the TP group to enter
    # Scheduler.on_idle() on the same iteration (no PP / DP-attention split).
    parallel = get_parallel()
    if (
        parallel.pp_size > 1
        or parallel.attn_dp_enabled
        or getattr(runner, "require_mlp_sync", False)
    ):
        return False

    if get_exec().features.enable_memory_saver:
        return False
    if get_observability().forward_hooks:
        return False
    if get_spec().speculative_adaptive:
        return False
    model_runner = getattr(runner, "model_runner", None)
    if (
        model_runner is None
        or getattr(model_runner, "canary_manager", None) is not None
    ):
        return False

    return True


def plan_startup_and_deferred_capture_bs(runner: Any) -> Tuple[List[int], List[int]]:
    """Return ``(startup_bs, deferred_queue)`` for ``runner``."""
    full_bs = list(runner.capture_bs)
    if not should_defer_cuda_graph_capture(runner):
        return full_bs, []
    return split_startup_and_deferred_bs(
        full_bs,
        startup_max_bs=envs.SGLANG_CUDA_GRAPH_STARTUP_MAX_BS.get(),
        disable_padding=bool(getattr(runner, "disable_padding", False)),
    )


def should_defer_prefill_cuda_graph_capture(runner: Any) -> bool:
    """Whether a ``PrefillCudaGraphRunner`` is eligible for progressive
    startup + idle capture."""
    if envs.SGLANG_CUDA_GRAPH_STARTUP_MAX_BS.get() <= 0:
        return False
    if type(runner).__name__ != "PrefillCudaGraphRunner":
        return False
    if get_foundry_adapter().enabled:
        return False
    backend = getattr(runner, "backend", None)
    if not isinstance(backend, BreakableCudaGraphBackend):
        return False
    if (
        getattr(runner, "enable_cp_bcg_capture", False)
        or getattr(runner, "_dcp_extend_active", False)
        or getattr(runner, "_capture_chunked_prefix", False)
        or getattr(runner, "_capture_lora", False)
        or getattr(runner, "enable_two_batch_overlap", False)
        or getattr(runner, "require_mlp_tp_gather", False)
        or getattr(runner, "require_attn_tp_gather", False)
    ):
        return False

    parallel = get_parallel()
    if parallel.pp_size > 1 or parallel.attn_dp_enabled:
        return False
    if get_exec().features.enable_memory_saver:
        return False
    if get_observability().forward_hooks:
        return False
    model_runner = getattr(runner, "model_runner", None)
    if (
        model_runner is None
        or getattr(model_runner, "canary_manager", None) is not None
    ):
        return False
    if model_runner.attn_tp_sequence_sharded(getattr(runner, "max_num_tokens", 0)):
        return False
    return True


def plan_startup_and_deferred_prefill_tokens(
    runner: Any,
) -> Tuple[List[int], List[int]]:
    """Return ``(startup_num_tokens, deferred_queue)`` for a prefill runner."""
    full_tokens = list(runner.capture_num_tokens)
    if not should_defer_prefill_cuda_graph_capture(runner):
        return full_tokens, []
    return split_startup_and_deferred_bs(
        full_tokens,
        startup_max_bs=envs.SGLANG_CUDA_GRAPH_STARTUP_MAX_BS.get(),
        disable_padding=False,
    )


@dataclass
class _DeferredTask:
    name: str
    runner: Any
    bs: int
    context_factory: Callable[[], contextlib.AbstractContextManager]
    on_captured: Optional[Callable[[int], None]] = None


def _make_draft_capture_context(parallel_layout: Any):
    from sglang.srt.configs.model_execution import draft_model_scope
    from sglang.srt.speculative.spec_utils import (
        draft_pp_context,
        draft_tp_context,
    )

    @contextlib.contextmanager
    def _ctx():
        with (
            draft_pp_context(),
            draft_tp_context(parallel_layout),
            draft_model_scope(),
        ):
            yield

    return _ctx


class DeferredCudaGraphCapturer:
    """Drives pending CUDA graph captures one graph per idle scheduler tick."""

    def __init__(
        self,
        tasks: Sequence[_DeferredTask],
        *,
        idle_delay_s: float = _DEFAULT_IDLE_DELAY_S,
    ) -> None:
        self._queue: Deque[_DeferredTask] = deque(tasks)
        self._total_tasks = len(tasks)
        self._completed_tasks = 0
        self._total_capture_s = 0.0
        self._idle_delay_s = idle_delay_s
        self._last_seen_forward_ct: Optional[int] = None
        self._idle_since: Optional[float] = None
        self._logged_start = False

    @classmethod
    def from_workers(
        cls,
        *,
        tp_worker: Any,
        draft_worker: Any = None,
        idle_delay_s: float = _DEFAULT_IDLE_DELAY_S,
    ) -> DeferredCudaGraphCapturer:
        runner_specs: List[
            Tuple[
                str,
                Any,
                Callable[[], contextlib.AbstractContextManager],
                Optional[Callable[[int], None]],
            ]
        ] = []

        # Draft runners first per batch size (fast, ~0.03-0.05 s each), then
        # target runner (~0.35 s each), keeping all runners aligned on the same
        # batch-size ladder.
        if draft_worker is not None:
            dw = getattr(draft_worker, "_draft_worker", None) or draft_worker
            parallel_layout = getattr(dw, "parallel_layout", None) or getattr(
                draft_worker, "draft_parallel_layout", None
            )
            if parallel_layout is not None:
                draft_ctx_factory = _make_draft_capture_context(parallel_layout)
                for attr, label in (
                    ("cuda_graph_runner", "draft_decode"),
                    ("cuda_graph_runner_for_draft_extend", "draft_extend"),
                ):
                    r = getattr(dw, attr, None)
                    if r is not None and getattr(r, "_pending_capture_bs", None):
                        runner_specs.append((label, r, draft_ctx_factory, None))
                # DFLASH (and TpModelWorker-backed draft workers) attach their
                # DecodeCudaGraphRunner to draft_model_runner instead of dw.
                draft_mr = getattr(draft_worker, "draft_model_runner", None) or getattr(
                    dw, "model_runner", None
                )
                if draft_mr is not None:
                    dr = getattr(draft_mr, "decode_cuda_graph_runner", None)
                    if dr is not None and getattr(dr, "_pending_capture_bs", None):

                        def _sync_draft_mr_bs(bs: int, _mr=draft_mr) -> None:
                            bs_list = getattr(_mr, "decode_cuda_graph_capture_bs", None)
                            if isinstance(bs_list, list) and bs not in bs_list:
                                bisect.insort(bs_list, bs)

                        runner_specs.append(
                            ("draft_decode", dr, draft_ctx_factory, _sync_draft_mr_bs)
                        )

        prefill_specs: List[
            Tuple[
                str,
                Any,
                Callable[[], contextlib.AbstractContextManager],
                Optional[Callable[[int], None]],
            ]
        ] = []
        if tp_worker is not None:
            runners_list = getattr(tp_worker, "model_runner_list", None) or [
                getattr(tp_worker, "model_runner", None)
            ]
            for idx, mr in enumerate(runners_list):
                if mr is None:
                    continue
                r = getattr(mr, "decode_cuda_graph_runner", None)
                if r is not None and getattr(r, "_pending_capture_bs", None):

                    def _sync_mr_bs(bs: int, _mr=mr) -> None:
                        bs_list = getattr(_mr, "decode_cuda_graph_capture_bs", None)
                        if isinstance(bs_list, list) and bs not in bs_list:
                            bisect.insort(bs_list, bs)

                    label = "target" if idx == 0 else f"target_{idx}"
                    runner_specs.append((label, r, contextlib.nullcontext, _sync_mr_bs))
                pr = getattr(mr, "prefill_cuda_graph_runner", None)
                if pr is not None and getattr(pr, "_pending_capture_num_tokens", None):
                    plabel = "prefill" if idx == 0 else f"prefill_{idx}"
                    prefill_specs.append((plabel, pr, contextlib.nullcontext, None))

        # Build interleaved schedule following the priority order of pending bs.
        ordered_bs: List[int] = []
        seen_bs: set[int] = set()
        for _, r, _, _ in runner_specs:
            for bs in r._pending_capture_bs:
                if bs not in seen_bs:
                    seen_bs.add(bs)
                    ordered_bs.append(bs)

        tasks: List[_DeferredTask] = []
        for bs in ordered_bs:
            for label, r, ctx_factory, on_captured in runner_specs:
                if bs in r._pending_capture_bs:
                    tasks.append(
                        _DeferredTask(
                            name=label,
                            runner=r,
                            bs=bs,
                            context_factory=ctx_factory,
                            on_captured=on_captured,
                        )
                    )
        # Capture deferred prefill buckets after decode/draft graphs (decode
        # graphs protect token-by-token latency first; prefill buckets start
        # with max_num_tokens then coarse powers-of-two/1.5x descending).
        for label, pr, ctx_factory, on_captured in prefill_specs:
            for num_tokens in list(pr._pending_capture_num_tokens):
                tasks.append(
                    _DeferredTask(
                        name=label,
                        runner=pr,
                        bs=num_tokens,
                        context_factory=ctx_factory,
                        on_captured=on_captured,
                    )
                )

        total_runners = len(runner_specs) + len(prefill_specs)
        if tasks and get_parallel().tp_rank == 0:
            logger.info(
                "Deferred CUDA graph capture scheduled: %d graph(s) across %d "
                "runner(s) (will capture one per idle tick after %.1f s quiet).",
                len(tasks),
                total_runners,
                idle_delay_s,
            )
        return cls(tasks, idle_delay_s=idle_delay_s)

    def has_pending(self) -> bool:
        return bool(self._queue)

    def _sync_capture_decision(self, want_capture: bool, tp_group: Any) -> bool:
        tp_size = get_parallel().tp_size
        if tp_size <= 1 or tp_group is None:
            return want_capture
        flag = torch.tensor([1 if want_capture else 0], dtype=torch.int32, device="cpu")
        dist.broadcast(flag, src=tp_group.ranks[0], group=tp_group.cpu_group)
        return bool(flag.item())

    def step_on_idle(self, *, forward_ct: int, tp_group: Any) -> bool:
        """Called from ``Scheduler.on_idle()`` when ``is_fully_idle()`` is True.

        Returns ``True`` if a deferred graph was captured this tick, ``False``
        if still waiting out the quiet delay (after a brief sleep).
        """
        if not self._queue:
            return False

        now = time.monotonic()
        if self._last_seen_forward_ct != forward_ct or self._idle_since is None:
            self._last_seen_forward_ct = forward_ct
            self._idle_since = now

        is_rank0 = get_parallel().tp_rank == 0
        want_capture = (
            (now - self._idle_since) >= self._idle_delay_s if is_rank0 else False
        )
        do_capture = self._sync_capture_decision(want_capture, tp_group)
        if not do_capture:
            time.sleep(_IDLE_POLL_SLEEP_S)
            return False

        task = self._queue.popleft()
        if not self._logged_start:
            self._logged_start = True
            if is_rank0:
                logger.info(
                    "Starting idle CUDA graph capture (%d pending graph(s)).",
                    self._total_tasks,
                )

        tic = time.perf_counter()
        try:
            with task.context_factory():
                task.runner.capture_deferred_batch_size(task.bs)
            if task.on_captured is not None:
                task.on_captured(task.bs)
            elapsed = time.perf_counter() - tic
            self._completed_tasks += 1
            self._total_capture_s += elapsed
            if not self._queue and is_rank0:
                logger.info(
                    "Deferred CUDA graph capture finished: %d/%d graph(s) "
                    "captured in %.2f s active time.",
                    self._completed_tasks,
                    self._total_tasks,
                    self._total_capture_s,
                )
        except Exception as exc:
            captured_list = getattr(task.runner, "capture_bs", None)
            if captured_list is None:
                captured_list = getattr(task.runner, "capture_num_tokens", ())
            logger.warning(
                "Deferred CUDA graph capture aborted on %s bs=%d (%s); "
                "continuing with %d already-captured graph(s) and eager fallback.",
                task.name,
                task.bs,
                exc,
                len(captured_list),
            )
            # Clear pending queues on all remaining runners so can_run_graph()
            # stops expecting deferred sizes and serving continues safely.
            for rem in [task, *self._queue]:
                pending_bs = getattr(rem.runner, "_pending_capture_bs", None)
                if pending_bs is not None:
                    pending_bs.clear()
                pending_toks = getattr(rem.runner, "_pending_capture_num_tokens", None)
                if pending_toks is not None:
                    pending_toks.clear()
            self._queue.clear()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return True
