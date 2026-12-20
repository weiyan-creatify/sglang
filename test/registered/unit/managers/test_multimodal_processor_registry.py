"""Unit tests for static-index lazy multimodal processor registration."""

import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import sglang.srt.managers.multimodal_processor as mm_proc
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestLazyMultimodalProcessorRegistry(CustomTestCase):
    def test_extract_static_arch_names_parses_lists_tuples_annotations_and_comments(
        self,
    ):
        src = (
            "class MyProc(BaseMultimodalProcessor):\n"
            "    models: list = [\n"
            "        AlphaForConditionalGeneration,  # IgnoredCommentArch\n"
            "        BetaForCausalLM,\n"
            "    ]\n"
            "class OtherProc(BaseMultimodalProcessor):\n"
            "    models = (GammaVLModel,)\n"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "fake_proc.py")
            with open(path, "w") as f:
                f.write(src)
            self.assertEqual(
                mm_proc._extract_static_arch_names(path),
                ["AlphaForConditionalGeneration", "BetaForCausalLM", "GammaVLModel"],
            )

    def test_lookup_loads_only_requested_arch_while_dict_iteration_hydrates_all(self):
        """get_mm_processor_cls must import only the matching processor module,
        whereas direct inspection of PROCESSOR_MAPPING (e.g. items/len) must
        preserve backward compatibility by hydrating all pending modules."""
        with tempfile.TemporaryDirectory() as tmpdir:
            pkg_dir = os.path.join(tmpdir, "_fake_mm_procs")
            os.makedirs(pkg_dir)
            with open(os.path.join(pkg_dir, "__init__.py"), "w") as f:
                f.write("")
            for mod_name, arch_name in (
                ("proc_a", "FakeArchA"),
                ("proc_b", "FakeArchB"),
            ):
                with open(os.path.join(pkg_dir, f"{mod_name}.py"), "w") as f:
                    f.write(
                        "from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor\n"
                        f"class {arch_name}: pass\n"
                        f"class {arch_name}Processor(BaseMultimodalProcessor):\n"
                        f"    models = [{arch_name}]\n"
                    )

            with (
                patch.object(mm_proc, "_INDEXED_PACKAGES", set()),
                patch.object(mm_proc, "_LOADED_MODULES", set()),
                patch.object(mm_proc, "_ARCH_TO_MODULES", {}),
                patch.object(mm_proc, "_UNINDEXED_MODULES", []),
                patch.object(mm_proc, "_ALL_PENDING_MODULES", []),
                patch.object(
                    mm_proc, "PROCESSOR_MAPPING", mm_proc._LazyProcessorMapping()
                ),
                patch.object(
                    mm_proc,
                    "get_model",
                    return_value=SimpleNamespace(model_impl="sglang"),
                ),
                patch.object(
                    mm_proc,
                    "get_mm",
                    return_value=SimpleNamespace(enable_token_space_processor=False),
                ),
                patch.object(sys, "path", [tmpdir, *sys.path]),
            ):
                try:
                    mm_proc.import_processors("_fake_mm_procs")
                    self.assertNotIn("_fake_mm_procs.proc_a", sys.modules)
                    self.assertNotIn("_fake_mm_procs.proc_b", sys.modules)

                    cls = mm_proc.get_mm_processor_cls(
                        SimpleNamespace(architectures=["FakeArchA"])
                    )
                    self.assertIsNotNone(cls)
                    self.assertEqual(cls.__name__, "FakeArchAProcessor")
                    self.assertIn("_fake_mm_procs.proc_a", sys.modules)
                    self.assertNotIn("_fake_mm_procs.proc_b", sys.modules)

                    # Full dict inspection hydrates the remaining pending module.
                    self.assertEqual(len(mm_proc.PROCESSOR_MAPPING), 2)
                    self.assertIn("_fake_mm_procs.proc_b", sys.modules)
                finally:
                    for key in list(sys.modules):
                        if key == "_fake_mm_procs" or key.startswith("_fake_mm_procs."):
                            sys.modules.pop(key, None)


if __name__ == "__main__":
    unittest.main()
