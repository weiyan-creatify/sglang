"""Unit tests for lazy default-model loading in ``_ModelRegistry``.

With ``SGLANG_EXTERNAL_MODEL_PACKAGE`` set, the registry holds only the external
package's models at import time and imports the built-in ``sglang.srt.models``
package on the first lookup that needs it; an out-of-tree architecture must
resolve without paying for that import.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=7, suite="base-a-test-cpu")

import unittest
from unittest.mock import patch

import torch.nn as nn

from sglang.srt.models import registry as registry_module
from sglang.srt.models.registry import _ModelRegistry
from sglang.test.test_utils import CustomTestCase


class _DefaultModel(nn.Module):
    pass


class _ExternalModel(nn.Module):
    pass


class _ExternalOverride(nn.Module):
    pass


class _RuntimeModel(nn.Module):
    pass


DEFAULT_PACKAGE = "sglang.srt.models"
FAKE_PACKAGES = {
    DEFAULT_PACKAGE: {"DefaultArch": _DefaultModel, "SharedArch": _DefaultModel},
    "another.models": {"DefaultArch": _ExternalModel},
}
EXTERNAL_MODELS = {"ExternalArch": _ExternalModel, "SharedArch": _ExternalOverride}


class TestLazyDefaultModels(CustomTestCase):
    def setUp(self):
        self.import_calls = []
        patcher = patch.object(
            registry_module, "import_model_classes", side_effect=self._fake_import
        )
        self.addCleanup(patcher.stop)
        patcher.start()
        # The state ``registry.py`` builds when SGLANG_EXTERNAL_MODEL_PACKAGE is set.
        self.registry = _ModelRegistry(
            models=dict(EXTERNAL_MODELS), _default_models_loaded=False
        )

    def _fake_import(self, package_name, strict=False):
        self.import_calls.append(package_name)
        return dict(FAKE_PACKAGES[package_name])

    def test_register_class(self):
        self.registry.register_class("DefaultArch", _RuntimeModel, overwrite=True)
        self.assertEqual(self.import_calls, [])
        with self.assertRaisesRegex(ValueError, "already registered"):
            self.registry.register_class("ExternalArch", _RuntimeModel)
        self.assertIs(self.registry.models["ExternalArch"], _ExternalModel)
        # The overwrite wins over the built-in model once the defaults load.
        self.assertIn("DefaultArch", self.registry.get_supported_archs())
        self.assertIs(self.registry.models["DefaultArch"], _RuntimeModel)

    def test_external_arch_resolves_without_importing_defaults(self):
        self.assertTrue(self.registry.is_arch_supported("ExternalArch"))
        model_cls, arch = self.registry.resolve_model_cls(["ExternalArch"])
        self.assertIs(model_cls, _ExternalModel)
        self.assertEqual(arch, "ExternalArch")
        self.assertEqual(self.import_calls, [])

    def test_default_arch_imports_defaults_once(self):
        model_cls, arch = self.registry.resolve_model_cls(["DefaultArch"])
        self.assertIs(model_cls, _DefaultModel)
        self.assertEqual(arch, "DefaultArch")
        self.assertFalse(self.registry.is_arch_supported("MissingArch"))
        self.registry.resolve_model_cls("DefaultArch")
        self.assertEqual(self.import_calls, [DEFAULT_PACKAGE])

    def test_external_models_override_defaults(self):
        self.assertEqual(
            set(self.registry.get_supported_archs()),
            {"ExternalArch", "SharedArch", "DefaultArch"},
        )
        self.assertIs(
            self.registry.resolve_model_cls("SharedArch")[0], _ExternalOverride
        )

    def test_register_checks_duplicates_against_defaults(self):
        with self.assertRaises(ValueError):
            self.registry.register("another.models")
        self.assertEqual(self.import_calls, [DEFAULT_PACKAGE, "another.models"])


class TestIndexedLazyModelRegistry(CustomTestCase):
    def test_indexed_arch_imports_only_its_module_and_falls_back_on_miss(self):
        """An indexed architecture must resolve by importing only its single
        module; an unindexed architecture must fall back to full default loading."""
        import types

        fake_module = types.SimpleNamespace(EntryClass=[_DefaultModel])
        imported_modules = []
        default_loads = []

        def fake_import_module(name):
            imported_modules.append(name)
            return fake_module

        def fake_import_classes(package_name, strict=False):
            default_loads.append(package_name)
            return {"UnindexedArch": _ExternalModel}

        registry = _ModelRegistry(
            _default_models_loaded=False,
            _indexed_modules={"_DefaultModel": "sglang.srt.models.fake_single"},
        )
        with (
            patch.object(
                registry_module.importlib,
                "import_module",
                side_effect=fake_import_module,
            ),
            patch.object(
                registry_module,
                "import_model_classes",
                side_effect=fake_import_classes,
            ),
        ):
            self.assertTrue(registry.is_arch_supported("_DefaultModel"))
            cls, arch = registry.resolve_model_cls(["_DefaultModel"])
            self.assertIs(cls, _DefaultModel)
            self.assertEqual(arch, "_DefaultModel")
            self.assertEqual(imported_modules, ["sglang.srt.models.fake_single"])
            self.assertEqual(default_loads, [])

            cls2, arch2 = registry.resolve_model_cls(["UnindexedArch"])
            self.assertIs(cls2, _ExternalModel)
            self.assertEqual(arch2, "UnindexedArch")
            self.assertEqual(default_loads, [DEFAULT_PACKAGE])

    def test_extract_static_entry_names_handles_forms_and_large_files(self):
        """Static EntryClass scanning must handle single names, lists, tuples,
        and files where EntryClass sits before the last 4096 bytes."""
        import os
        import tempfile

        cases = [
            ("single", "class Foo: pass\nEntryClass = Foo\n", ["Foo"]),
            (
                "list_multiline",
                "EntryClass = [\n    Foo,\n    Bar,\n]\n",
                ["Foo", "Bar"],
            ),
            ("tuple", "EntryClass = (Alpha, Beta)\n", ["Alpha", "Beta"]),
            (
                "before_tail_window",
                "EntryClass = EarlyModel\n" + ("# padding line\n" * 400),
                ["EarlyModel"],
            ),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            for name, src, expected in cases:
                with self.subTest(name=name):
                    path = os.path.join(tmpdir, f"{name}.py")
                    with open(path, "w") as f:
                        f.write(src)
                    self.assertEqual(
                        registry_module._extract_static_entry_names(path), expected
                    )


if __name__ == "__main__":
    unittest.main()
