import unittest

import torch

from sglang.srt.layers.linear import LinearBase
from sglang.srt.layers.quantization.gptq.gptq import CPUGPTQConfig, GPTQLinearMethod
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
register_cpu_ci(est_time=8, suite="extra-test-cpu-intel")


class TestCPUGPTQDynamicConfig(CustomTestCase):
    def test_per_layer_symmetry_override(self):
        """CPU GPTQ must honor layer symmetry without changing other layers."""
        for global_sym, layer_sym in ((True, False), (False, True)):
            with self.subTest(global_sym=global_sym, layer_sym=layer_sym):
                config = CPUGPTQConfig.from_config(
                    {
                        "bits": 4,
                        "group_size": 128,
                        "desc_act": False,
                        "sym": global_sym,
                        "dynamic": {r"+:.*\.gate_proj$": {"sym": layer_sym}},
                    }
                )
                for projection, expected_sym in (
                    ("gate_proj", layer_sym),
                    ("up_proj", global_sym),
                ):
                    with self.subTest(projection=projection):
                        layer = LinearBase(
                            input_size=128,
                            output_size=32,
                            quant_config=config,
                            prefix=f"model.layers.0.mlp.{projection}",
                        )
                        self.assertIsInstance(layer.quant_method, GPTQLinearMethod)
                        self.assertEqual(
                            layer.quant_method.quant_config.is_sym, expected_sym
                        )
                self.assertEqual(config.is_sym, global_sym)

    def test_parallel_lm_head_is_not_selected(self):
        """CPU GPTQ must not assign a LinearBase-only method to ParallelLMHead."""
        layer = ParallelLMHead.__new__(ParallelLMHead)
        torch.nn.Module.__init__(layer)
        for lm_head_quantized in (False, True):
            with self.subTest(lm_head_quantized=lm_head_quantized):
                config = CPUGPTQConfig.from_config(
                    {
                        "bits": 4,
                        "group_size": 128,
                        "desc_act": False,
                        "lm_head": lm_head_quantized,
                    }
                )
                self.assertIsNone(config.get_quant_method(layer, prefix="lm_head"))

    def test_regular_linear_selects_gptq(self):
        config = CPUGPTQConfig.from_config(
            {
                "bits": 4,
                "group_size": 128,
                "desc_act": False,
                "lm_head": True,
                "dynamic": {"-:.*attn.*": {}},
            }
        )
        layer = LinearBase(
            input_size=128,
            output_size=32,
            quant_config=config,
            prefix="model.layers.0.mlp.gate_proj",
        )
        self.assertIsInstance(layer.quant_method, GPTQLinearMethod)

    def test_excluded_tp3_attention_projection(self):
        """Excluded attention projections must not require INT4 block alignment."""
        config = CPUGPTQConfig.from_config(
            {
                "bits": 4,
                "group_size": 128,
                "desc_act": False,
                "sym": True,
                "dynamic": {"-:.*attn.*": {}},
            }
        )
        self.assertTrue(config.is_sym)
        layer = LinearBase(
            input_size=2048,
            output_size=72,
            params_dtype=torch.bfloat16,
            quant_config=config,
            prefix="model.layers.0.linear_attn.in_proj_ba",
        )
        self.assertIsInstance(layer.quant_method, UnquantizedLinearMethod)
        layer.quant_method.create_weights(
            layer=layer,
            input_size_per_partition=2048,
            output_partition_sizes=[12, 12],
            input_size=2048,
            output_size=72,
            params_dtype=torch.bfloat16,
        )
        self.assertEqual(layer.weight.shape, (24, 2048))
        self.assertNotIn("qweight", layer._parameters)


class TestLazyQuantizationRegistry(CustomTestCase):
    def test_override_keys_match_all_subclasses_overriding_method(self):
        """Every built-in quantization class defining its own
        override_quantization_method must be listed in
        _OVERRIDE_QUANTIZATION_METHOD_KEYS so detect_quantization_override
        cannot silently skip it."""
        import importlib

        from sglang.srt.layers.quantization import (
            _BASE_SPECS,
            _OVERRIDE_QUANTIZATION_METHOD_KEYS,
            QuantizationConfig,
            _LazyQuantizationRegistry,
        )

        base_fn = QuantizationConfig.override_quantization_method.__func__
        missing = []
        for key, (mod_name, cls_name) in _BASE_SPECS.items():
            try:
                cls = getattr(importlib.import_module(mod_name), cls_name)
            except Exception:
                continue
            override_fn = getattr(cls, "override_quantization_method", None)
            if (
                override_fn is not None
                and getattr(override_fn, "__func__", override_fn) is not base_fn
                and key not in _OVERRIDE_QUANTIZATION_METHOD_KEYS
            ):
                missing.append((key, cls_name))
        self.assertEqual(missing, [])

        # Accessing a single entry must not resolve unrelated specs.
        reg = _LazyQuantizationRegistry(
            {
                "a": ("sglang.srt.layers.quantization.fp8", "Fp8Config"),
                "b": ("nonexistent.module.should_not_be_imported", "Nope"),
            }
        )
        self.assertIn("a", reg)
        self.assertIn("b", reg)
        self.assertEqual(len(reg), 2)
        self.assertEqual(reg["a"].__name__, "Fp8Config")


if __name__ == "__main__":
    unittest.main()
