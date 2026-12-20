"""Unit tests for startup diet helpers (startup_gc, dynamo_startup,
package_metadata, and CLI checkpoint prefetch)."""

import gc
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.cli import checkpoint_prefetch
from sglang.srt.entrypoints import dynamo_startup, package_metadata, startup_gc
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestStartupGC(CustomTestCase):
    def setUp(self):
        self._orig_thresholds = gc.get_threshold()
        self._orig_enabled = gc.isenabled()
        startup_gc.resume_full_gc()
        gc.enable()

    def tearDown(self):
        startup_gc.resume_full_gc()
        gc.unfreeze()
        gc.set_threshold(*self._orig_thresholds)
        if not self._orig_enabled:
            gc.disable()

    def test_pause_nested_noop_and_resume_restores_threshold(self):
        """Nested pauses must not reset the saved threshold, and resume must
        restore the original gen2 threshold unless overridden externally."""
        gc.set_threshold(700, 10, 11)
        self.assertTrue(startup_gc.pause_full_gc())
        self.assertTrue(startup_gc.full_gc_is_paused())
        self.assertEqual(gc.get_threshold()[2], startup_gc._NO_FULL_COLLECTION)

        with startup_gc.no_full_gc():
            self.assertTrue(startup_gc.full_gc_is_paused())
        # Inner context manager must not end an outer pause.
        self.assertTrue(startup_gc.full_gc_is_paused())

        startup_gc.resume_full_gc()
        self.assertFalse(startup_gc.full_gc_is_paused())
        self.assertEqual(gc.get_threshold()[2], 11)

        # If caller explicitly changed gen2 threshold during pause, keep it.
        self.assertTrue(startup_gc.pause_full_gc())
        gc.set_threshold(700, 10, 42)
        startup_gc.resume_full_gc()
        self.assertEqual(gc.get_threshold()[2], 42)


class TestDynamoStartup(CustomTestCase):
    def test_should_skip_dynamo_honors_flags_and_explicit_env(self):
        base_env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("TORCHDYNAMO_DISABLE", "SGLANG_ENABLE_TORCH_COMPILE")
        }
        with patch.dict(os.environ, base_env, clear=True):
            self.assertTrue(dynamo_startup.should_skip_dynamo(["--model-path", "m"]))
            self.assertFalse(
                dynamo_startup.should_skip_dynamo(["--enable-torch-compile"])
            )
            self.assertFalse(
                dynamo_startup.should_skip_dynamo(["--enable-torch-compile=true"])
            )
            self.assertFalse(
                dynamo_startup.should_skip_dynamo(["--enable-torch-compile-debug-mode"])
            )

        with patch.dict(
            os.environ, {**base_env, "TORCHDYNAMO_DISABLE": "0"}, clear=True
        ):
            self.assertFalse(dynamo_startup.should_skip_dynamo(["--model-path", "m"]))

        with (
            patch.dict(os.environ, base_env, clear=True),
            envs.SGLANG_ENABLE_TORCH_COMPILE.override(True),
        ):
            self.assertFalse(dynamo_startup.should_skip_dynamo(["--model-path", "m"]))

    def test_fast_path_short_circuits_when_disabled_and_delegates_when_reenabled(self):
        compile_calls = []
        disable_calls = []

        def fake_orig_compile(model=None, *args, **kwargs):
            compile_calls.append((model, kwargs))
            return ("compiled", model)

        def fake_orig_disable(fn=None, recursive=True, *, reason=None):
            disable_calls.append((fn, recursive, reason))
            return ("disabled", fn)

        fake_torch = SimpleNamespace(
            compile=fake_orig_compile,
            compiler=SimpleNamespace(disable=fake_orig_disable),
        )
        dynamo_startup._patch_torch_module(fake_torch)

        def target(x):
            return x + 1

        saved_dynamo = sys.modules.pop("torch._dynamo", None)
        try:
            with patch.dict(os.environ, {"TORCHDYNAMO_DISABLE": "1"}):
                self.assertIs(fake_torch.compile(target), target)
                self.assertIs(fake_torch.compile(fullgraph=True)(target), target)
                self.assertIs(fake_torch.compiler.disable(target), target)
                self.assertIs(
                    fake_torch.compiler.disable(recursive=False)(target), target
                )
                self.assertEqual(compile_calls, [])
                self.assertEqual(disable_calls, [])

            with patch.dict(os.environ, {"TORCHDYNAMO_DISABLE": "0"}):
                self.assertEqual(
                    fake_torch.compile(target, fullgraph=True), ("compiled", target)
                )
                self.assertEqual(
                    fake_torch.compiler.disable(target, recursive=False, reason="test"),
                    ("disabled", target),
                )
                self.assertEqual(len(compile_calls), 1)
                self.assertEqual(len(disable_calls), 1)
        finally:
            if saved_dynamo is not None:
                sys.modules["torch._dynamo"] = saved_dynamo


class TestPackageMetadata(CustomTestCase):
    def test_importable_top_levels_filters_missing_and_dotted_entries(self):
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, "real_pkg"))
            open(os.path.join(root, "single_mod.py"), "w").close()
            open(os.path.join(root, "foo-1.0.dist-info"), "w").close()

            dist = SimpleNamespace(locate_file=lambda rel: os.path.join(root, rel))
            names = package_metadata._importable_top_levels(
                dist,
                [
                    "real_pkg/__init__.py",
                    "real_pkg/sub.py",
                    "single_mod.py",
                    "missing_pkg/__init__.py",
                    "foo-1.0.dist-info/METADATA",
                ],
            )
            self.assertEqual(names, ["real_pkg", "single_mod"])


class TestCheckpointPrefetchCLI(CustomTestCase):
    def test_local_and_hf_cache_resolution_and_bad_extra_config(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            hub = os.path.join(tmpdir, "hub")
            repo = os.path.join(hub, "models--org--demo")
            snap = os.path.join(repo, "snapshots", "abc123")
            os.makedirs(os.path.join(repo, "refs"))
            os.makedirs(snap)
            with open(os.path.join(repo, "refs", "main"), "w") as f:
                f.write("abc123\n")

            self.assertEqual(
                checkpoint_prefetch._local_checkpoint_dir(snap, None), snap
            )
            with patch.dict(os.environ, {"HF_HUB_CACHE": hub}):
                self.assertEqual(
                    checkpoint_prefetch._local_checkpoint_dir("org/demo", None), snap
                )

            # Malformed JSON must not crash CLI prefetch before arg validation.
            self.assertEqual(
                checkpoint_prefetch._presharded_files(
                    ["--model-loader-extra-config", "{not-json"]
                ),
                [],
            )

    def test_start_checkpoint_prefetch_sets_marker_only_when_flag_and_shards_present(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmpdir:
            shard = os.path.join(tmpdir, "model-00001-of-00001.safetensors")
            open(shard, "wb").close()

            with (
                envs.SGLANG_CHECKPOINT_PREFETCH_STARTED.override(False),
                patch.object(checkpoint_prefetch, "_readers", []),
                patch.object(checkpoint_prefetch.subprocess, "Popen") as popen,
            ):
                checkpoint_prefetch.start_checkpoint_prefetch(["--model-path", tmpdir])
                popen.assert_not_called()
                self.assertFalse(envs.SGLANG_CHECKPOINT_PREFETCH_STARTED.get())

                checkpoint_prefetch.start_checkpoint_prefetch(
                    ["--model-path", tmpdir, "--weight-loader-prefetch-checkpoints"]
                )
                self.assertEqual(popen.call_count, 1)
                self.assertTrue(envs.SGLANG_CHECKPOINT_PREFETCH_STARTED.get())


if __name__ == "__main__":
    unittest.main()
