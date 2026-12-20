# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://raw.githubusercontent.com/vllm-project/vllm/v0.5.5/vllm/model_executor/layers/quantization/__init__.py
from __future__ import annotations

import importlib
from collections.abc import MutableMapping
from typing import Dict, Iterator, Optional, Tuple, Type

from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.platforms import current_platform
from sglang.srt.utils import (
    cpu_has_amx_support,
    is_cpu,
    is_cuda,
    is_gfx95_supported,
    is_hip,
    is_mps,
    is_npu,
    is_xpu,
)

_is_gfx95_supported = is_gfx95_supported()

_Spec = Tuple[str, str]


class _LazyQuantizationRegistry(MutableMapping[str, Type[QuantizationConfig]]):
    """Mapping from quantization method name to QuantizationConfig class that
    imports each method's module only when that entry is actually accessed."""

    def __init__(self, specs: Dict[str, _Spec]):
        self._specs: Dict[str, _Spec] = dict(specs)
        self._resolved: Dict[str, Type[QuantizationConfig]] = {}
        self._custom_keys: set[str] = set()

    def _load(self, key: str) -> Type[QuantizationConfig]:
        if key in self._resolved:
            return self._resolved[key]
        if key not in self._specs:
            raise KeyError(key)
        mod_name, cls_name = self._specs[key]
        cls = getattr(importlib.import_module(mod_name), cls_name)
        self._resolved[key] = cls
        return cls

    def __getitem__(self, key: str) -> Type[QuantizationConfig]:
        return self._load(key)

    def __setitem__(self, key: str, value: Type[QuantizationConfig]) -> None:
        self._resolved[key] = value
        self._specs.setdefault(key, ("", ""))
        self._custom_keys.add(key)

    def __delitem__(self, key: str) -> None:
        if key not in self._specs and key not in self._resolved:
            raise KeyError(key)
        self._specs.pop(key, None)
        self._resolved.pop(key, None)
        self._custom_keys.discard(key)

    def __iter__(self) -> Iterator[str]:
        return iter(self._specs)

    def __len__(self) -> int:
        return len(self._specs)

    def __contains__(self, key: object) -> bool:
        return key in self._specs

    def copy(self) -> "_LazyQuantizationRegistry":
        clone = _LazyQuantizationRegistry(self._specs)
        clone._resolved.update(self._resolved)
        clone._custom_keys.update(self._custom_keys)
        return clone


_BASE_SPECS: Dict[str, _Spec] = {
    "inkling2": ("sglang.srt.layers.quantization.inkling2", "Inkling2QuantConfig"),
    "fp8": ("sglang.srt.layers.quantization.fp8", "Fp8Config"),
    "mxfp8": ("sglang.srt.layers.quantization.fp8", "Fp8Config"),
    "minimax_m3_nvfp4": (
        "sglang.srt.layers.quantization.minimax_m3_nvfp4",
        "MiniMaxM3Nvfp4Config",
    ),
    "blockwise_int8": (
        "sglang.srt.layers.quantization.blockwise_int8",
        "BlockInt8Config",
    ),
    "modelopt": (
        "sglang.srt.layers.quantization.modelopt_quant",
        "ModelOptFp8Config",
    ),  # Auto-detect, defaults to FP8
    "modelopt_fp8": (
        "sglang.srt.layers.quantization.modelopt_quant",
        "ModelOptFp8Config",
    ),
    "modelopt_fp4": (
        "sglang.srt.layers.quantization.modelopt_quant",
        "ModelOptFp4Config",
    ),
    "nvfp4_online": (
        "sglang.srt.layers.quantization.nvfp4_online",
        "NvFp4OnlineConfig",
    ),
    "modelopt_mixed": (
        "sglang.srt.layers.quantization.modelopt_quant",
        "ModelOptMixedPrecisionConfig",
    ),
    "w8a8_int8": ("sglang.srt.layers.quantization.w8a8_int8", "W8A8Int8Config"),
    "w8a8_fp8": ("sglang.srt.layers.quantization.w8a8_fp8", "W8A8Fp8Config"),
    "awq": ("sglang.srt.layers.quantization.awq", "AWQConfig"),
    "awq_marlin": ("sglang.srt.layers.quantization.awq", "AWQMarlinConfig"),
    "bitsandbytes": (
        "sglang.srt.layers.quantization.bitsandbytes",
        "BitsAndBytesConfig",
    ),
    "gguf": ("sglang.srt.layers.quantization.gguf", "GGUFConfig"),
    "gptq_marlin": ("sglang.srt.layers.quantization.gptq", "GPTQMarlinConfig"),
    "moe_wna16": ("sglang.srt.layers.quantization.moe_wna16", "MoeWNA16Config"),
    "compressed-tensors": (
        "sglang.srt.layers.quantization.compressed_tensors.compressed_tensors",
        "CompressedTensorsConfig",
    ),
    "w4afp8": ("sglang.srt.layers.quantization.w4afp8", "W4AFp8Config"),
    "petit_nvfp4": ("sglang.srt.layers.quantization.petit", "PetitNvFp4Config"),
    "quark": ("sglang.srt.layers.quantization.quark.quark", "QuarkConfig"),
    "quark_mxfp4": ("sglang.srt.layers.quantization.quark.quark", "QuarkConfig"),
    "auto-round": ("sglang.srt.layers.quantization.auto_round", "AutoRoundConfig"),
    "auto-round-int8": ("sglang.srt.layers.quantization.w8a8_int8", "W8A8Int8Config"),
    "modelslim": (
        "sglang.srt.layers.quantization.modelslim.modelslim",
        "ModelSlimConfig",
    ),
    "quark_int4fp8_moe": (
        "sglang.srt.layers.quantization.quark_int4fp8_moe",
        "QuarkInt4Fp8Config",
    ),
    "humming": ("sglang.srt.layers.quantization.humming", "HummingConfig"),
    "mxfp_w4a8": ("sglang.srt.layers.quantization.npu_mxfp4", "Mxfp4W4A8Config"),
    "mistral5_mx": (
        "sglang.srt.layers.quantization.mistral5_mx",
        "Mistral5MxConfig",
    ),
}


# On XPU the OCP-MoE `Mxfp4Config` path is served by the sgl-kernel-xpu grouped
# GEMM, which consumes the packed e2m1 + ue8m0 g32 checkpoint layout directly.
# Other backends without that kernel keep the existing "unknown quantization
# method" error rather than falling through to a bf16 upcast.
if is_cpu() or is_cuda() or _is_gfx95_supported or is_xpu():
    _BASE_SPECS["mxfp4"] = ("sglang.srt.layers.quantization.mxfp4", "Mxfp4Config")


if is_npu():
    _BASE_SPECS["gptq"] = ("sglang.srt.layers.quantization.gptq", "GPTQAscendConfig")
    # On NPU, `mxfp4` means single-level W4A4 MXFP4 for dense LLM (the
    # upstream `Mxfp4Config` OCP-MoE path is only registered on
    # cpu/cuda/hip above, so there is no collision here).
    _BASE_SPECS["mxfp4"] = (
        "sglang.srt.layers.quantization.npu_mxfp4_w4a4",
        "Mxfp4W4A4Config",
    )


if is_cpu():
    # Plain GPTQ is CUDA-only in name: the kernel is gone, but the Intel AMX
    # path below is untouched. `get_quantization_config` rejects anything
    # missing from this registry before it can consult CPU_QUANTIZATION_METHODS,
    # so the key has to exist here for the CPU path to stay reachable.
    _BASE_SPECS["gptq"] = ("sglang.srt.layers.quantization.gptq", "CPUGPTQConfig")


if is_hip():
    _BASE_SPECS["gptq"] = ("sglang.srt.layers.quantization.gptq", "GPTQConfig")


if is_xpu():
    _BASE_SPECS["gptq"] = ("sglang.srt.layers.quantization.gptq", "GPTQXPUConfig")
    _BASE_SPECS["awq"] = ("sglang.srt.layers.quantization.awq", "AWQXPUConfig")


if is_mps():
    _BASE_SPECS["mlx_q4"] = (
        "sglang.srt.layers.quantization.mlx",
        "MlxQuantizationConfig",
    )
    _BASE_SPECS["mlx_q8"] = (
        "sglang.srt.layers.quantization.mlx",
        "MlxQuantizationConfig",
    )

# subset of above quant methods, supported on CPU
_CPU_SPECS: Dict[str, _Spec] = {
    "fp8": ("sglang.srt.layers.quantization.fp8", "Fp8Config"),
    "w8a8_int8": ("sglang.srt.layers.quantization.w8a8_int8", "W8A8Int8Config"),
    "compressed-tensors": (
        "sglang.srt.layers.quantization.compressed_tensors.compressed_tensors",
        "CompressedTensorsConfig",
    ),
    "awq": ("sglang.srt.layers.quantization.awq", "AWQCPUConfig"),
    "gptq": ("sglang.srt.layers.quantization.gptq", "CPUGPTQConfig"),
    "mxfp4": ("sglang.srt.layers.quantization.mxfp4", "Mxfp4Config"),
    "auto-round": ("sglang.srt.layers.quantization.auto_round", "AutoRoundConfig"),
}

BASE_QUANTIZATION_METHODS = _LazyQuantizationRegistry(_BASE_SPECS)
CPU_QUANTIZATION_METHODS = _LazyQuantizationRegistry(_CPU_SPECS)
QUANTIZATION_METHODS = BASE_QUANTIZATION_METHODS.copy()

# Quantization methods whose QuantizationConfig subclass implements a non-default
# `override_quantization_method`. Checking only these (plus any runtime-patched
# entries) avoids importing unrelated backends (e.g. gguf/cv2, compressed_tensors,
# bitsandbytes) during ModelConfig._verify_quantization().
_OVERRIDE_QUANTIZATION_METHOD_KEYS = frozenset(
    {
        "modelopt",
        "modelopt_fp8",
        "modelopt_fp4",
        "modelopt_mixed",
        "awq",
        "awq_marlin",
        "gptq",
        "gptq_marlin",
        "moe_wna16",
        "petit_nvfp4",
        "humming",
        "mlx_q4",
        "mlx_q8",
    }
)

# Back-compat export table for `from sglang.srt.layers.quantization import X`.
_LAZY_EXPORTS: Dict[str, _Spec] = {
    cls_name: (mod_name, cls_name)
    for mod_name, cls_name in (*_BASE_SPECS.values(), *_CPU_SPECS.values())
}
_LAZY_EXPORTS.update(
    {
        "AWQConfig": ("sglang.srt.layers.quantization.awq", "AWQConfig"),
        "AWQCPUConfig": ("sglang.srt.layers.quantization.awq", "AWQCPUConfig"),
        "AWQMarlinConfig": ("sglang.srt.layers.quantization.awq", "AWQMarlinConfig"),
        "AWQXPUConfig": ("sglang.srt.layers.quantization.awq", "AWQXPUConfig"),
        "CPUGPTQConfig": ("sglang.srt.layers.quantization.gptq", "CPUGPTQConfig"),
        "GPTQAscendConfig": ("sglang.srt.layers.quantization.gptq", "GPTQAscendConfig"),
        "GPTQConfig": ("sglang.srt.layers.quantization.gptq", "GPTQConfig"),
        "GPTQMarlinConfig": ("sglang.srt.layers.quantization.gptq", "GPTQMarlinConfig"),
        "GPTQXPUConfig": ("sglang.srt.layers.quantization.gptq", "GPTQXPUConfig"),
        "MlxQuantizationConfig": (
            "sglang.srt.layers.quantization.mlx",
            "MlxQuantizationConfig",
        ),
        "Mxfp4Config": ("sglang.srt.layers.quantization.mxfp4", "Mxfp4Config"),
        "Mxfp4W4A4Config": (
            "sglang.srt.layers.quantization.npu_mxfp4_w4a4",
            "Mxfp4W4A4Config",
        ),
    }
)


def __getattr__(name: str):
    spec = _LAZY_EXPORTS.get(name)
    if spec is not None:
        mod_name, cls_name = spec
        value = getattr(importlib.import_module(mod_name), cls_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def detect_quantization_override(
    quant_cfg: dict, user_quant: Optional[str]
) -> Optional[str]:
    """Run ``override_quantization_method`` without importing unrelated backends.

    Preserves the exact iteration order and override semantics of
    ``QUANTIZATION_METHODS`` while skipping imports of heavy GPU-kernel
    modules (e.g. ``modelopt_quant``/``flashinfer``, ``awq``, ``gptq``,
    ``gguf``/``cv2``, ``compressed_tensors``) whose preconditions cannot match
    ``(quant_cfg, user_quant)``.
    """
    custom_keys = getattr(QUANTIZATION_METHODS, "_custom_keys", ())
    qm = (
        str(quant_cfg.get("quant_method", "")).lower()
        if isinstance(quant_cfg, dict)
        else ""
    )
    uq = user_quant.lower() if isinstance(user_quant, str) else user_quant
    is_modelopt_cfg = isinstance(quant_cfg, dict) and (
        qm.startswith("modelopt")
        or "quant_algo" in quant_cfg
        or (isinstance(uq, str) and uq.startswith("modelopt"))
    )
    for name in QUANTIZATION_METHODS:
        if name in custom_keys:
            method = QUANTIZATION_METHODS[name]
            quantization_override = method.override_quantization_method(
                quant_cfg, user_quant
            )
            if quantization_override:
                return quantization_override
            continue
        if name not in _OVERRIDE_QUANTIZATION_METHOD_KEYS:
            continue
        if name in ("modelopt", "modelopt_fp8", "modelopt_fp4"):
            if not is_modelopt_cfg:
                continue
            # All three delegate directly to QuantizationConfig._modelopt_override_quantization_method,
            # avoiding importing modelopt_quant (flashinfer/cutlass/sgl_kernel) in the launcher.
            quantization_override = (
                QuantizationConfig._modelopt_override_quantization_method(
                    quant_cfg, user_quant
                )
            )
            if quantization_override:
                return quantization_override
            continue
        if name == "modelopt_mixed":
            if qm == "modelopt_mixed":
                return "modelopt_mixed"
            continue
        if name in ("awq", "awq_marlin"):
            if qm != "awq":
                continue
        elif name in ("gptq", "gptq_marlin"):
            if qm != "gptq":
                continue
        elif name == "moe_wna16":
            if uq != "moe_wna16":
                continue
        elif name == "petit_nvfp4":
            if not (is_hip() and qm == "modelopt"):
                continue
        elif name == "humming":
            if uq != "humming":
                continue
        elif name in ("mlx_q4", "mlx_q8"):
            if not (is_mps() and not qm):
                continue
        method = QUANTIZATION_METHODS[name]
        quantization_override = method.override_quantization_method(
            quant_cfg, user_quant
        )
        if quantization_override:
            return quantization_override
    return None


def get_quantization_config(quantization: str) -> Type[QuantizationConfig]:
    if quantization not in QUANTIZATION_METHODS:
        raise ValueError(
            f"Invalid quantization method: {quantization}. "
            f"Available methods: {list(QUANTIZATION_METHODS.keys())}"
        )
    from sglang.srt.utils import is_cpu

    if is_cpu() and cpu_has_amx_support():
        if quantization not in CPU_QUANTIZATION_METHODS:
            raise ValueError(
                f"Invalid quantization method on CPU: {quantization}. "
                f"Available methods on CPU: {list(CPU_QUANTIZATION_METHODS.keys())}"
            )
        else:
            return CPU_QUANTIZATION_METHODS[quantization]

    if current_platform.is_out_of_tree():
        config = current_platform.get_quantization_config(quantization)

        # If the platform has a quantization config, use it else use the default
        if config is not None:
            return config

    return QUANTIZATION_METHODS[quantization]
