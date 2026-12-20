"""Unit tests for progressive / idle-deferred CUDA graph capture."""

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.environ import envs
from sglang.srt.model_executor.runner import deferred_cuda_graph_capture as mod
from sglang.srt.model_executor.runner.deferred_cuda_graph_capture import (
    DeferredCudaGraphCapturer,
    should_defer_cuda_graph_capture,
    split_startup_and_deferred_bs,
)
from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import (
    FullCudaGraphBackend,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _FakeDecodeRunner:
    def __init__(self, pending_bs, *, fail_on=None):
        self._pending_capture_bs = list(pending_bs)
        self.capture_bs = [1, 2, 4]
        self.captured = []
        self._fail_on = fail_on

    def capture_deferred_batch_size(self, bs: int) -> None:
        if bs == self._fail_on:
            raise RuntimeError(f"boom on {bs}")
        self.captured.append(bs)
        self._pending_capture_bs.remove(bs)
        self.capture_bs.append(bs)


class _FakePrefillRunner:
    def __init__(self, pending_tokens):
        self._pending_capture_num_tokens = list(pending_tokens)
        self.capture_num_tokens = [16, 32]
        self.captured = []

    def capture_deferred_batch_size(self, num_tokens: int) -> None:
        self.captured.append(num_tokens)
        self._pending_capture_num_tokens.remove(num_tokens)
        self.capture_num_tokens.append(num_tokens)


class TestDeferredCudaGraphCapture(CustomTestCase):
    def test_split_startup_and_deferred_bs_invariants(self):
        # Small ladders or startup_max_bs=0 stay completely synchronous.
        tiny = [1, 2, 4, 8, 16, 32, 64]
        self.assertEqual(
            split_startup_and_deferred_bs(tiny, startup_max_bs=32), (tiny, [])
        )
        full = [
            1,
            2,
            4,
            6,
            8,
            12,
            16,
            20,
            24,
            28,
            32,
            40,
            48,
            64,
            80,
            96,
            128,
            192,
            256,
        ]
        self.assertEqual(
            split_startup_and_deferred_bs(full, startup_max_bs=0), (full, [])
        )
        self.assertEqual(
            split_startup_and_deferred_bs(full, startup_max_bs=256), (full, [])
        )

        # Default (padding allowed): startup keeps coarse ladder <= 32, deferred
        # captures peak first, then coarse large sizes, then fine large, then fine small.
        startup, deferred = split_startup_and_deferred_bs(
            full, startup_max_bs=32, disable_padding=False
        )
        self.assertEqual(startup, [1, 2, 4, 6, 8, 12, 16, 24, 32])
        self.assertEqual(sorted(startup + deferred), full)
        self.assertEqual(deferred[0], 256)
        # Coarse large sizes precede fine large sizes (80, 40), which precede fine small (28, 20).
        self.assertLess(deferred.index(192), deferred.index(80))
        self.assertLess(deferred.index(48), deferred.index(40))
        self.assertLess(deferred.index(40), deferred.index(28))

        # disable_padding=True captures every bucket <= startup_max_bs up front.
        startup_nopad, deferred_nopad = split_startup_and_deferred_bs(
            full, startup_max_bs=32, disable_padding=True
        )
        self.assertEqual(startup_nopad, [bs for bs in full if bs <= 32])
        self.assertEqual(sorted(startup_nopad + deferred_nopad), full)
        self.assertEqual(deferred_nopad[0], 256)

    def test_should_defer_eligibility_guards(self):
        class DecodeCudaGraphRunner:
            pass

        backend = FullCudaGraphBackend.__new__(FullCudaGraphBackend)
        backend._reuse_output_buffer = False

        def make_runner(**overrides):
            r = DecodeCudaGraphRunner()
            r.backend = backend
            r.model_runner = SimpleNamespace(canary_manager=None)
            for k, v in overrides.items():
                setattr(r, k, v)
            return r

        with (
            envs.SGLANG_CUDA_GRAPH_STARTUP_MAX_BS.override(32),
            patch.object(
                mod, "get_foundry_adapter", return_value=SimpleNamespace(enabled=False)
            ),
            patch.object(
                mod,
                "get_parallel",
                return_value=SimpleNamespace(pp_size=1, attn_dp_enabled=False),
            ),
            patch.object(
                mod,
                "get_exec",
                return_value=SimpleNamespace(
                    features=SimpleNamespace(enable_memory_saver=False)
                ),
            ),
            patch.object(
                mod,
                "get_observability",
                return_value=SimpleNamespace(forward_hooks=None),
            ),
            patch.object(
                mod,
                "get_spec",
                return_value=SimpleNamespace(speculative_adaptive=False),
            ),
        ):
            self.assertTrue(should_defer_cuda_graph_capture(make_runner()))
            self.assertFalse(
                should_defer_cuda_graph_capture(make_runner(ragged_verify_mode=True))
            )
            self.assertFalse(
                should_defer_cuda_graph_capture(
                    make_runner(model_runner=SimpleNamespace(canary_manager=object()))
                )
            )
            with envs.SGLANG_CUDA_GRAPH_STARTUP_MAX_BS.override(0):
                self.assertFalse(should_defer_cuda_graph_capture(make_runner()))
            with patch.object(
                mod,
                "get_parallel",
                return_value=SimpleNamespace(pp_size=2, attn_dp_enabled=False),
            ):
                self.assertFalse(should_defer_cuda_graph_capture(make_runner()))

    def test_capturer_order_quiet_delay_and_abort_clears_all_pending(self):
        draft_runner = _FakeDecodeRunner([128, 64])
        target_runner = _FakeDecodeRunner([128, 64])
        prefill_runner = _FakePrefillRunner([512])
        target_mr = SimpleNamespace(
            decode_cuda_graph_runner=target_runner,
            decode_cuda_graph_capture_bs=[1, 2, 4],
            prefill_cuda_graph_runner=prefill_runner,
        )
        tp_worker = SimpleNamespace(model_runner_list=[target_mr])
        draft_worker = SimpleNamespace(
            parallel_layout=object(),
            cuda_graph_runner=draft_runner,
            cuda_graph_runner_for_draft_extend=None,
            draft_model_runner=None,
        )

        with (
            patch.object(
                mod,
                "_make_draft_capture_context",
                return_value=contextlib.nullcontext,
            ),
            patch.object(
                mod,
                "get_parallel",
                return_value=SimpleNamespace(tp_rank=0, tp_size=1),
            ),
            patch.object(mod.time, "sleep"),
        ):
            capturer = DeferredCudaGraphCapturer.from_workers(
                tp_worker=tp_worker, draft_worker=draft_worker, idle_delay_s=1.0
            )
            # Draft precedes target for the same bs; prefill runs last.
            self.assertEqual(
                [(t.name, t.bs) for t in capturer._queue],
                [
                    ("draft_decode", 128),
                    ("target", 128),
                    ("draft_decode", 64),
                    ("target", 64),
                    ("prefill", 512),
                ],
            )

            # Quiet window not elapsed yet -> no capture.
            with patch.object(mod.time, "monotonic", side_effect=[10.0, 10.5]):
                self.assertFalse(capturer.step_on_idle(forward_ct=1, tp_group=None))
                self.assertFalse(capturer.step_on_idle(forward_ct=1, tp_group=None))
            # Traffic (forward_ct change) resets the quiet timer.
            with patch.object(mod.time, "monotonic", side_effect=[11.2, 12.3, 12.4]):
                self.assertFalse(capturer.step_on_idle(forward_ct=2, tp_group=None))
                self.assertTrue(capturer.step_on_idle(forward_ct=2, tp_group=None))
                self.assertTrue(capturer.step_on_idle(forward_ct=2, tp_group=None))

            self.assertEqual(draft_runner.captured, [128])
            self.assertEqual(target_runner.captured, [128])
            self.assertEqual(target_mr.decode_cuda_graph_capture_bs, [1, 2, 4, 128])

            # Abort on error must clear every runner's pending list so serving falls back cleanly.
            draft_runner._fail_on = 64
            with patch.object(mod.time, "monotonic", return_value=20.0):
                self.assertTrue(capturer.step_on_idle(forward_ct=2, tp_group=None))
            self.assertFalse(capturer.has_pending())
            self.assertEqual(draft_runner._pending_capture_bs, [])
            self.assertEqual(target_runner._pending_capture_bs, [])
            self.assertEqual(prefill_runner._pending_capture_num_tokens, [])

    def test_prefill_output_capacity_rows_presizes_breakable_backend(self):
        """Regression guard: PrefillCudaGraphRunner.cuda_graph_output_capacity_rows
        must import BreakableCudaGraphBackend and return max_num_tokens only
        when the backend is breakable and neither CP-BCG nor sequence-sharded."""
        from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
            PrefillCudaGraphRunner,
        )
        from sglang.srt.model_executor.runner_backend.breakable_cuda_graph_backend import (
            BreakableCudaGraphBackend,
        )

        breakable = BreakableCudaGraphBackend.__new__(BreakableCudaGraphBackend)
        full = FullCudaGraphBackend.__new__(FullCudaGraphBackend)

        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner.backend = breakable
        runner.max_num_tokens = 2048
        runner.enable_cp_bcg_capture = False
        runner.model_runner = SimpleNamespace(attn_tp_sequence_sharded=lambda n: False)
        self.assertEqual(runner.cuda_graph_output_capacity_rows(None), 2048)

        runner.enable_cp_bcg_capture = True
        self.assertIsNone(runner.cuda_graph_output_capacity_rows(None))

        runner.enable_cp_bcg_capture = False
        runner.backend = full
        self.assertIsNone(runner.cuda_graph_output_capacity_rows(None))

    def test_eagle_draft_and_extend_reset_buffers_for_capture_match_dataclasses(self):
        """Regression guard: _reset_buffers_for_capture on EAGLE draft and
        draft-extend runners must reset every real dataclass buffer field
        (e.g. sampling_seeds) without AttributeError."""
        import torch

        from sglang.srt.speculative.eagle_draft_cuda_graph_runner import (
            EAGLEDraftCudaGraphRunner,
            EagleDraftInputBuffers,
        )
        from sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner import (
            EAGLEDraftExtendCudaGraphRunner,
            EagleDraftExtendInputBuffers,
        )

        max_bs = 4
        draft = EAGLEDraftCudaGraphRunner.__new__(EAGLEDraftCudaGraphRunner)
        draft.max_bs = max_bs
        draft.seq_len_fill_value = 2
        draft.extend_seq_lens_cpu = [99] * max_bs
        draft.temperatures = torch.full((max_bs, 1), 0.5)
        draft.top_ks = torch.zeros((max_bs,), dtype=torch.int32)
        draft.buffers = EagleDraftInputBuffers(
            input_ids=torch.ones(max_bs, dtype=torch.int64),
            req_pool_indices=torch.ones(max_bs, dtype=torch.int32),
            out_cache_loc=torch.ones(max_bs, dtype=torch.int64),
            positions=torch.ones(max_bs, dtype=torch.int64),
            mrope_positions=torch.ones((3, max_bs), dtype=torch.int64),
            rids_int=None,
            bootstrap_room_ids_int=None,
            seq_lens=torch.zeros(max_bs, dtype=torch.int32),
            seq_lens_cpu=torch.zeros(max_bs, dtype=torch.int32),
            extend_seq_lens=torch.full((max_bs,), 7, dtype=torch.int32),
            topk_p=torch.ones((max_bs, 1)),
            topk_index=torch.ones((max_bs, 1), dtype=torch.int64),
            draft_probs=torch.ones((max_bs, 8)),
            sampling_seeds=torch.ones((max_bs,), dtype=torch.int64),
            hidden_states=torch.ones((max_bs, 4)),
            global_num_tokens_gpu=None,
            global_num_tokens_for_logprob_gpu=None,
            dsa_seed_topk=torch.ones((max_bs, 2), dtype=torch.int32),
        )
        draft._reset_buffers_for_capture()
        self.assertTrue(
            torch.equal(
                draft.buffers.seq_lens, torch.full((max_bs,), 2, dtype=torch.int32)
            )
        )
        self.assertTrue(
            torch.equal(
                draft.buffers.sampling_seeds, torch.zeros((max_bs,), dtype=torch.int64)
            )
        )
        self.assertTrue(
            torch.equal(
                draft.buffers.extend_seq_lens, torch.ones((max_bs,), dtype=torch.int32)
            )
        )
        self.assertEqual(draft.extend_seq_lens_cpu, [2] * max_bs)

        ext = EAGLEDraftExtendCudaGraphRunner.__new__(EAGLEDraftExtendCudaGraphRunner)
        ext.max_bs = max_bs
        ext.device = torch.device("cpu")
        ext.seq_len_fill_value = 4
        ext.captured_req_width = 3
        ext.extend_seq_lens_cpu = [99] * max_bs
        ext.buffers = EagleDraftExtendInputBuffers(
            input_ids=torch.ones(max_bs * 3, dtype=torch.int64),
            req_pool_indices=torch.ones(max_bs, dtype=torch.int32),
            mamba_track_indices=None,
            out_cache_loc=torch.ones(max_bs * 3, dtype=torch.int64),
            positions=torch.ones(max_bs * 3, dtype=torch.int64),
            mrope_positions=torch.ones((3, max_bs * 3), dtype=torch.int64),
            hidden_states=torch.ones((max_bs * 3, 4)),
            seq_lens=torch.zeros(max_bs, dtype=torch.int32),
            seq_lens_cpu=torch.zeros(max_bs, dtype=torch.int32),
            extend_seq_lens=torch.zeros(max_bs, dtype=torch.int32),
            num_correct_drafts=torch.zeros(max_bs, dtype=torch.int32),
            num_accept_tokens=torch.zeros(max_bs, dtype=torch.int32),
            select_index=torch.zeros(max_bs, dtype=torch.int64),
            next_token_logits_buffer=torch.zeros((max_bs, 8)),
            global_num_tokens_gpu=None,
            global_num_tokens_for_logprob_gpu=None,
            dsa_seed_topk_capture=torch.zeros((max_bs, 2), dtype=torch.int32),
        )
        ext._reset_buffers_for_capture()
        self.assertEqual(ext.extend_seq_lens_cpu, [3] * max_bs)
        self.assertTrue(
            torch.equal(
                ext.buffers.select_index, torch.tensor([2, 5, 8, 11], dtype=torch.int64)
            )
        )
        self.assertTrue(
            torch.equal(
                ext.buffers.dsa_seed_topk_capture,
                torch.full((max_bs, 2), -1, dtype=torch.int32),
            )
        )

    def test_make_draft_capture_context_enters_real_draft_scopes(self):
        """Regression guard: _make_draft_capture_context must import and enter
        the real draft_pp_context, draft_tp_context, and draft_model_scope."""
        from sglang.srt.speculative import spec_utils

        entered = []

        @contextlib.contextmanager
        def fake_patch_pp(group):
            entered.append(("pp", group))
            yield

        layout = SimpleNamespace(tp_group=None, disable_cp=False)
        with (
            patch.object(spec_utils, "get_self_pp_group", return_value="self_pp"),
            patch.object(
                spec_utils, "patch_pipeline_parallel_group", side_effect=fake_patch_pp
            ),
        ):
            ctx_factory = mod._make_draft_capture_context(layout)
            with ctx_factory():
                entered.append(("body", None))

        self.assertEqual(entered, [("pp", "self_pp"), ("body", None)])


if __name__ == "__main__":
    unittest.main()
