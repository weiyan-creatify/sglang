# Copyright 2023-2024 SGLang Team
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
"""Shared helpers used by config, tokenizer, and processor modules."""

import importlib
import os
from collections.abc import MutableMapping
from pathlib import Path
from typing import Dict, Iterator, Optional, Tuple, Type, Union

import torch
from huggingface_hub import snapshot_download

from sglang.srt.configs.cosmos3 import (
    Cosmos3Config,
    Cosmos3EdgeConfig,
    Cosmos3EdgeProjectorConfig,
    Cosmos3EdgeTextConfig,
    Cosmos3EdgeVisionConfig,
)
from sglang.srt.configs.deepseek_v41 import DEEPSEEK_V41_CONFIG_CLASSES
from sglang.srt.configs.qwen4_exp import Qwen4Config, Qwen4MoeConfig
from sglang.srt.configs.zaya import ZayaConfig
from sglang.srt.utils import get_bool_env_var, logger, lru_cache_frozenset
from sglang.srt.utils.hf_transformers_patches import normalize_rope_scaling_compat
from sglang.srt.utils.runai_utils import ObjectStorageModel, is_runai_obj_uri

if get_bool_env_var("SGLANG_USE_MODELSCOPE"):
    from modelscope import AutoConfig
else:
    from transformers import AutoConfig

from transformers.configuration_utils import PretrainedConfig

# ---------------------------------------------------------------------------
# Config registry (lazy: avoids importing 70+ custom configs — including VLM
# configs that pull in AutoProcessor / torchvision / torch._dynamo — until a
# matching model_type is requested).
# ---------------------------------------------------------------------------

_ConfigSpec = Tuple[str, str]

_LAZY_CONFIG_SPECS: Dict[str, _ConfigSpec] = {
    "afmoe": ("sglang.srt.configs.afmoe", "AfmoeConfig"),
    "bailing_hybrid": ("sglang.srt.configs.bailing_hybrid", "BailingHybridConfig"),
    "bailingmm_moe_v2_lite": ("sglang.srt.configs.bailing_moe_v2", "BailingMM2Config"),
    "bailing_moe_v3_vl": ("sglang.srt.configs.bailing_hybrid", "BailingMoeV3VLConfig"),
    "beam": ("sglang.srt.configs.beam", "BeamConfig"),
    "chatglm": ("sglang.srt.configs.chatglm", "ChatGLMConfig"),
    "clover_moe": ("sglang.srt.configs.clover_moe", "CloverMoeConfig"),
    "dbrx": ("sglang.srt.configs.dbrx", "DbrxConfig"),
    "exaone": ("sglang.srt.configs.exaone", "ExaoneConfig"),
    "ernie5_5_moe": ("sglang.srt.configs.ernie55", "Ernie5_5_MoeConfig"),
    "deepseek_vl_v2": ("sglang.srt.configs.deepseekvl2", "DeepseekVL2Config"),
    "multi_modality": ("sglang.srt.configs.janus_pro", "MultiModalityConfig"),
    "kimi_vl": ("sglang.srt.configs.kimi_vl", "KimiVLConfig"),
    "k2_horizon": ("sglang.srt.configs.k2_horizon", "K2HorizonConfig"),
    "locateanything": ("sglang.srt.configs.locate_anything", "LocateAnythingConfig"),
    "internvl_chat": ("sglang.srt.configs.internvl", "InternVLChatConfig"),
    "laguna": ("sglang.srt.configs.laguna", "LagunaConfig"),
    "spark2_5": ("sglang.srt.configs.spark2_5", "Spark2_5Config"),
    "step3_vl": ("sglang.srt.configs.step3_vl", "Step3VLConfig"),
    "longcat_flash": ("sglang.srt.configs.longcat_flash", "LongcatFlashConfig"),
    "olmo3": ("sglang.srt.configs.olmo3", "Olmo3Config"),
    "muse_glimmer": ("sglang.srt.configs.muse_glimmer", "MuseGlimmerConfig"),
    "muse_glimmer_assistant": (
        "sglang.srt.configs.muse_glimmer",
        "MuseGlimmerAssistantConfig",
    ),
    "kimi_k3": ("sglang.srt.configs.kimi_k3", "KimiK3Config"),
    "kimi_k31": ("sglang.srt.configs.kimi_k3", "KimiK31Config"),
    "glm5_next": ("sglang.srt.configs.glm5_next", "Glm5NextConfig"),
    "glm5_next_text": ("sglang.srt.configs.glm5_next", "Glm5NextTextConfig"),
    "kimi_linear": ("sglang.srt.configs.kimi_linear", "KimiLinearConfig"),
    "qwen3_next": ("sglang.srt.configs.qwen3_next", "Qwen3NextConfig"),
    "qwen4_exp": ("sglang.srt.configs.qwen4_exp", "Qwen4ExpConfig"),
    "qwen4_exp_text": ("sglang.srt.configs.qwen4_exp", "Qwen4ExpTextConfig"),
    "falcon_h1": ("sglang.srt.configs.falcon_h1", "FalconH1Config"),
    "falcon_mamba": ("sglang.srt.configs.mamba", "FalconMambaConfig"),
    "mamba2": ("sglang.srt.configs.mamba2", "Mamba2Config"),
    "mamba": ("sglang.srt.configs.mamba", "MambaConfig"),
    "gigachat4": ("sglang.srt.configs.gigachat4", "GigaChat4Config"),
    "gigachat3_5": ("sglang.srt.configs.gigachat35", "GigaChat35Config"),
    "granitemoehybrid": (
        "sglang.srt.configs.granitemoehybrid",
        "GraniteMoeHybridConfig",
    ),
    "hy_v4": ("sglang.srt.configs.hy_v4", "HYV4Config"),
    "hy_v4_vl": ("sglang.srt.configs.hy_v4", "HYV4VLConfig"),
    "hy_v4_flash": ("sglang.srt.configs.hy_v4_flash", "HYV4FlashConfig"),
    "hy_v4_flash_text": ("sglang.srt.configs.hy_v4_flash", "HYV4FlashTextConfig"),
    "dots_vlm": ("sglang.srt.configs.dots_vlm", "DotsVLMConfig"),
    "dots_ocr": ("sglang.srt.configs.dots_ocr", "DotsOCRConfig"),
    "dots3_note": ("sglang.srt.configs.dots3", "Dots3Config"),
    "NemotronH_Nano_VL_V2": (
        "sglang.srt.configs.nano_nemotron_vl",
        "NemotronH_Nano_VL_V2_Config",
    ),
    "NemotronH_Nano_Omni_Reasoning_V3": (
        "sglang.srt.configs.nano_nemotron_vl",
        "NemotronH_Nano_Omni_Reasoning_V3_Config",
    ),
    "nemotron_h_omni": (
        "sglang.srt.configs.nano_nemotron_vl",
        "NemotronH_Omni_Reasoning_V3_Config",
    ),
    "nemotron_h": ("sglang.srt.configs.nemotron_h", "NemotronHConfig"),
    "nemotron_h_puzzle": ("sglang.srt.configs.nemotron_h", "NemotronHPuzzleConfig"),
    "nemotron_labs_diffusion": (
        "sglang.srt.configs.nemotron_labs_diffusion",
        "NemotronLabsDiffusionConfig",
    ),
    "nanbeige": ("sglang.srt.configs.nanbeige", "NanbeigeConfig"),
    "deepseek-ocr": ("sglang.srt.configs.deepseek_ocr", "DeepseekVLV2Config"),
    "qwen3_5": ("sglang.srt.configs.qwen3_5", "Qwen3_5Config"),
    "qwen3_5_moe": ("sglang.srt.configs.qwen3_5", "Qwen3_5MoeConfig"),
    "qwen3_5_text": ("sglang.srt.configs.qwen3_5", "Qwen3_5TextConfig"),
    "qwen3_5_moe_text": ("sglang.srt.configs.qwen3_5", "Qwen3_5MoeTextConfig"),
    "intern_s2_preview": (
        "sglang.srt.configs.interns2preview",
        "InternS2PreviewConfig",
    ),
    "iquest_q1": ("sglang.srt.configs.iquest_q1", "IQuestQ1Config"),
    "iquest_q1_mtp": ("sglang.srt.configs.iquest_q1", "IQuestQ1MTPConfig"),
    "flint": ("sglang.srt.configs.flint", "FlintConfig"),
    "ergo": ("sglang.srt.configs.ergo", "ErgoConfig"),
    "interns2_mobius": (
        "sglang.srt.configs.interns2_mobius",
        "InternS2MobiusConfig",
    ),
    "interns2_mobius_text": (
        "sglang.srt.configs.interns2_mobius",
        "InternS2MobiusTextConfig",
    ),
    "jet_nemotron": ("sglang.srt.configs.jet_nemotron", "JetNemotronConfig"),
    "jet_vlm": ("sglang.srt.configs.jet_vlm", "JetVLMConfig"),
    "kimi_k25": ("sglang.srt.configs.kimi_k25", "KimiK25Config"),
    "step3p5": ("sglang.srt.configs.step3p5", "Step3p5Config"),
    "step3p7": ("sglang.srt.configs.step3p7", "Step3p7Config"),
    "step5": ("sglang.srt.configs.step5", "Step5Config"),
    "step5_vl": ("sglang.srt.configs.step5", "Step5VLConfig"),
    "minicpm5_moe": ("sglang.srt.configs.minicpm5", "MiniCPM5Config"),
    "minicpm_sala": ("sglang.srt.configs.minicpm", "MiniCPMHybridConfig"),
    "minicpmv4_6": ("sglang.srt.configs.minicpmv4_6", "MiniCPMV4_6Config"),
    "minicpmv4_6_vision": (
        "sglang.srt.configs.minicpmv4_6",
        "MiniCPMV4_6VisionConfig",
    ),
    "minicpmv4_7": ("sglang.srt.configs.minicpmv4_7", "MiniCPMV4_7Config"),
    "inkling_model": ("sglang.srt.configs.inkling", "InklingModelConfig"),
    "inkling2": ("sglang.srt.configs.inkling2", "Inkling2MMConfig"),
    "inkling2_loop": ("sglang.srt.configs.inkling2", "Inkling2LoopMMConfig"),
    "inkling2_model": ("sglang.srt.configs.inkling2", "Inkling2ModelConfig"),
    "inkling_audio_model": ("sglang.srt.configs.inkling", "InklingAudioConfig"),
    "inkling_vision_model": ("sglang.srt.configs.inkling", "InklingVisionConfig"),
    "inkling_mm_model": ("sglang.srt.configs.inkling", "InklingMMConfig"),
    "minimax_m3_vl": ("sglang.srt.configs.minimax_vl", "MiniMaxM3VLConfig"),
    "mistral_large_5": (
        "sglang.srt.configs.mistral_large_5",
        "MistralLarge5Config",
    ),
    "mistral_large_5_text": (
        "sglang.srt.configs.mistral_large_5",
        "MistralLarge5TextConfig",
    ),
    "xing4_0": ("sglang.srt.configs.xing4_0", "Xing4_0Config"),
    "xllm": ("sglang.srt.configs.k2_horizon", "XllmConfig"),
}


class _LazyConfigRegistry(MutableMapping[str, Type[PretrainedConfig]]):
    def __init__(self, specs: Dict[str, _ConfigSpec]):
        self._specs: Dict[str, _ConfigSpec] = dict(specs)
        self._factories: Dict[str, object] = {}
        self._resolved: Dict[str, Type[PretrainedConfig]] = {}

    def register_factory(self, key: str, factory) -> None:
        self._factories[key] = factory
        self._specs.setdefault(key, ("", ""))

    def __getitem__(self, key: str) -> Type[PretrainedConfig]:
        if key in self._resolved:
            return self._resolved[key]
        if key in self._factories:
            cls = self._factories[key]()
            if cls is None:
                raise KeyError(key)
            self._resolved[key] = cls
            return cls
        if key not in self._specs:
            raise KeyError(key)
        mod_name, cls_name = self._specs[key]
        cls = getattr(importlib.import_module(mod_name), cls_name)
        self._resolved[key] = cls
        return cls

    def __setitem__(self, key: str, value: Type[PretrainedConfig]) -> None:
        self._resolved[key] = value
        self._factories.pop(key, None)
        self._specs.setdefault(key, ("", ""))

    def __delitem__(self, key: str) -> None:
        if key not in self._specs and key not in self._resolved:
            raise KeyError(key)
        self._specs.pop(key, None)
        self._factories.pop(key, None)
        self._resolved.pop(key, None)

    def __iter__(self) -> Iterator[str]:
        return iter(self._specs)

    def __len__(self) -> int:
        return len(self._specs)

    def __contains__(self, key: object) -> bool:
        return key in self._specs


_CONFIG_REGISTRY: MutableMapping[str, Type[PretrainedConfig]] = _LazyConfigRegistry(
    _LAZY_CONFIG_SPECS
)
_REGISTERED_AUTO_CONFIGS: set[str] = set()
_ALL_CONFIGS_REGISTERED = False


def _register_auto_config(name: str, cls: Type[PretrainedConfig]) -> None:
    if name in _REGISTERED_AUTO_CONFIGS:
        return
    _REGISTERED_AUTO_CONFIGS.add(name)
    try:
        AutoConfig.register(name, cls)
    except ValueError as e:
        err = str(e).lower()
        if "already registered" not in err and "already used" not in err:
            logger.warning("Failed to register config %s: %s", name, e)


def ensure_config_registered(model_type: Optional[str]) -> None:
    """Import and register a single custom config class with AutoConfig on demand."""
    if not model_type or model_type in _REGISTERED_AUTO_CONFIGS:
        return
    if model_type in _CONFIG_REGISTRY:
        try:
            cls = _CONFIG_REGISTRY[model_type]
        except (KeyError, ImportError):
            return
        _register_auto_config(model_type, cls)


def ensure_all_configs_registered() -> None:
    """Import and register all custom config classes with AutoConfig."""
    global _ALL_CONFIGS_REGISTERED
    if _ALL_CONFIGS_REGISTERED:
        return
    _ALL_CONFIGS_REGISTERED = True
    for name in list(_CONFIG_REGISTRY):
        ensure_config_registered(name)


# Eagerly register lightweight alias configs (directly from configuration
# submodules so transformers' modeling_auto / generation / torchvision /
# torch._dynamo are never pulled in at startup).
try:
    from transformers.models.deepseek_v3.configuration_deepseek_v3 import (
        DeepseekV3Config as _HFDeepseekV3Config,
    )

    class _DeepseekV32ConfigAlias(_HFDeepseekV3Config):
        model_type = "deepseek_v32"

    class _DeepseekV4ConfigAlias(_HFDeepseekV3Config):
        model_type = "deepseek_v4"
        hc_pre_from_prev_sublayer = False
        # V4 normalizes each attention query head (weightless rmsnorm) before RoPE.
        q_head_norm = True
        kv_source_layer_ids = ()
        index_source_layer_ids = ()
        candidate_source_layer_id = -1
        candidate_topk_blocks = 0
        candidate_block_size = 0
        engram_layer_ids = ()
        engram_num_embeddings = ()
        engram_max_ngram_size = 1
        engram_vocab_size = 0
        engram_n_heads = 0
        engram_head_dim = 0
        engram_pad_token_id = 2
        engram_compressed_vocab_size = 0

    _CONFIG_REGISTRY["deepseek_v32"] = _DeepseekV32ConfigAlias
    _CONFIG_REGISTRY["deepseek_v4"] = _DeepseekV4ConfigAlias
    _register_auto_config("deepseek_v32", _DeepseekV32ConfigAlias)
    _register_auto_config("deepseek_v4", _DeepseekV4ConfigAlias)
    for _v41_cls in DEEPSEEK_V41_CONFIG_CLASSES:
        _CONFIG_REGISTRY[_v41_cls.model_type] = _v41_cls
        _register_auto_config(_v41_cls.model_type, _v41_cls)

    # For kimi_k25_eagle3
    class _KimiK2ConfigAlias(_HFDeepseekV3Config):
        model_type = "kimi_k2"

    _CONFIG_REGISTRY["kimi_k2"] = _KimiK2ConfigAlias
    _register_auto_config("kimi_k2", _KimiK2ConfigAlias)

    # Built from a native params.json by mistral_utils.adapt_config_dict.
    class _MistralLarge4ConfigAlias(_HFDeepseekV3Config):
        model_type = "mistral_large_4"

    _CONFIG_REGISTRY["mistral_large_4"] = _MistralLarge4ConfigAlias
    _register_auto_config("mistral_large_4", _MistralLarge4ConfigAlias)
except ImportError:
    pass


def _build_mellum_config_cls():
    # Newer transformers versions (>=5.10.2) expose MellumConfig directly,
    # but fallback to Qwen3MoeConfig for older versions.
    try:
        import transformers as _hf_transformers

        _HFMellumConfig = getattr(_hf_transformers, "MellumConfig", None)
        if _HFMellumConfig is not None:
            return _HFMellumConfig
        from transformers.models.qwen3_moe.configuration_qwen3_moe import (
            Qwen3MoeConfig as _HFQwen3MoeConfig,
        )

        class _MellumConfigAlias(_HFQwen3MoeConfig):
            model_type = "mellum"

            def __post_init__(self, **kwargs):
                # Qwen3MoeConfig.__post_init__ wipes sliding_window unless
                # use_sliding_window=True. Mellum gates sliding attention
                # per-layer via layer_types, so preserve sliding_window
                # regardless of the legacy use_sliding_window flag.
                sliding_window = getattr(self, "sliding_window", None)
                super().__post_init__(**kwargs)
                self.sliding_window = sliding_window

        return _MellumConfigAlias
    except ImportError:
        return None


def _build_gemma4_unified_config_cls():
    # Deferred: importing Gemma4Config pulls in transformers.video_utils ->
    # image_utils -> torchvision -> torch._dynamo.
    try:
        from transformers import Gemma4Config as _HFGemma4Config

        class _Gemma4UnifiedConfigAlias(_HFGemma4Config):
            model_type = "gemma4_unified"

        return _Gemma4UnifiedConfigAlias
    except ImportError:
        return None


_CONFIG_REGISTRY.register_factory("mellum", _build_mellum_config_cls)
_CONFIG_REGISTRY.register_factory("gemma4_unified", _build_gemma4_unified_config_cls)

# ZayaConfig registers itself with AutoConfig at import time (no _CONFIG_REGISTRY
# re-parse to fall back on); keep it imported above so CONFIG_MAPPING["zaya"]
# stays populated.
_ = ZayaConfig

for _qwen4_config_cls in (Qwen4MoeConfig, Qwen4Config):
    try:
        AutoConfig.register(_qwen4_config_cls.model_type, _qwen4_config_cls)
    except ValueError as e:
        err = str(e).lower()
        if "already registered" not in err and "already used" not in err:
            logger.warning(
                "Failed to register config %s: %s", _qwen4_config_cls.model_type, e
            )

# Cosmos3 (understanding tower) reuses the Qwen3-VL config schema. Register it
# with AutoConfig only (not `_CONFIG_REGISTRY`), so the nested `text_config` is
# flattened onto the top-level config in `get_config` — the same path the base
# Qwen3-VL config relies on. Adding it to `_CONFIG_REGISTRY` would trigger a
# `from_pretrained` reload that drops that flattening.
#
# transformers owns `cosmos3_omni` as `Cosmos3OmniConfig`, so the name
# constraint above means this registration must lose to it.
try:
    AutoConfig.register(Cosmos3Config.model_type, Cosmos3Config)
except ValueError as e:
    err = str(e).lower()
    if "already registered" not in err and "already used" not in err:
        logger.warning("Failed to register config %s: %s", Cosmos3Config.model_type, e)

# Cosmos3-Edge native text support starts from the checkpoint root config, then
# consumes ``text_config`` in ``sglang.srt.models.cosmos3_edge``. Keep it out of
# `_CONFIG_REGISTRY` so the generic parser can flatten text attributes onto the
# root config after `AutoConfig.from_pretrained`, matching other multimodal
# configs that use a text sub-config.
#
# `exist_ok=True`: no registry re-parse backs these up, so AutoConfig itself
# must resolve to SGLang's. Safe because they reuse the native class names.
for _cosmos3_edge_config_cls in (
    Cosmos3EdgeTextConfig,
    Cosmos3EdgeVisionConfig,
    Cosmos3EdgeProjectorConfig,
    Cosmos3EdgeConfig,
):
    try:
        AutoConfig.register(
            _cosmos3_edge_config_cls.model_type,
            _cosmos3_edge_config_cls,
            exist_ok=True,
        )
    except ValueError as e:
        logger.warning(
            "Failed to register config %s: %s",
            _cosmos3_edge_config_cls.model_type,
            e,
        )


# ---------------------------------------------------------------------------
# Download / path helpers
# ---------------------------------------------------------------------------


def download_from_hf(
    model_path: str,
    allow_patterns: Optional[Union[str, list]] = None,
    revision: Optional[str] = None,
):
    if os.path.exists(model_path):
        return model_path

    if not allow_patterns:
        allow_patterns = ["*.json", "*.bin", "*.model"]

    return snapshot_download(
        model_path, allow_patterns=allow_patterns, revision=revision
    )


def resolve_runai_obj_uri(model_name_or_path: str) -> str:
    if is_runai_obj_uri(model_name_or_path):
        return ObjectStorageModel.get_path(model_name_or_path)
    return model_name_or_path


def _resolve_local_or_cached_file(model_name_or_path, filename, revision=None):
    """Resolve a file from a local directory or HF hub cache (no network)."""
    local_path = Path(model_name_or_path) / filename
    if local_path.is_file():
        return str(local_path)
    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        model_name_or_path, filename, revision=revision, local_files_only=True
    )


def _cached_file_exists(model_name_or_path, filename, revision=None) -> bool:
    """Whether *filename* is available locally or in the HF cache (no network)."""
    try:
        _resolve_local_or_cached_file(model_name_or_path, filename, revision)
        return True
    except Exception:
        return False


def _remote_file_exists(repo_id, filename, revision=None) -> bool:
    """Whether *filename* exists on the HF hub (HEAD request only, no download).

    Returns False on any error (offline, gated, network, invalid id) so callers
    fall back to their default path instead of crashing.
    """
    from huggingface_hub.constants import HF_HUB_OFFLINE

    if HF_HUB_OFFLINE:
        return False
    try:
        from huggingface_hub import HfApi

        return HfApi().file_exists(repo_id, filename, revision=revision)
    except Exception:
        return False


def check_gguf_file(model: Union[str, os.PathLike]) -> bool:
    model = Path(model)
    if not model.is_file():
        return False
    elif model.suffix == ".gguf":
        return True

    with open(model, "rb") as f:
        header = f.read(4)
    return header == b"GGUF"


def resolve_hf_gguf_reference(
    model: str, revision: Optional[str] = None
) -> Optional[str]:
    """Download a .gguf named by Hub reference and return its local path.

    owner/repo/path/inside/repo.gguf   -> exactly that file
    owner/repo:QUANT_TYPE              -> the only matching quantization
    owner/repo                         -> the only .gguf in the repo
    """
    from sglang.srt.utils import is_remote_url

    if not model or os.path.exists(model) or is_remote_url(model):
        return None

    from huggingface_hub import hf_hub_download

    if ":" in model:
        repo_id, _, quant_type = model.rpartition(":")
        if repo_id.count("/") != 1 or not quant_type:
            return None

        from huggingface_hub import HfApi

        files = [
            sibling.rfilename
            for sibling in HfApi().repo_info(repo_id, revision=revision).siblings
        ]
        suffix = f"-{quant_type}.gguf"
        candidates = [filename for filename in files if filename.endswith(suffix)]
        if not candidates:
            available = sorted(
                filename for filename in files if filename.endswith(".gguf")
            )
            raise ValueError(
                f"No file matching quant type {quant_type!r} in {repo_id}. "
                f"Available GGUF files: {available}"
            )
        if len(candidates) > 1:
            raise ValueError(
                f"Quant type {quant_type!r} is ambiguous in {repo_id}: "
                f"{sorted(candidates)}. Pass the full owner/repo/path/file.gguf "
                "reference instead."
            )
        return hf_hub_download(repo_id, candidates[0], revision=revision)

    parts = model.strip("/").split("/")
    if len(parts) < 2:
        return None

    if len(parts) > 2 and model.endswith(".gguf"):
        repo_id = "/".join(parts[:2])
        filename = "/".join(parts[2:])
        return hf_hub_download(repo_id, filename, revision=revision)

    if len(parts) != 2:
        return None

    from huggingface_hub import HfApi

    try:
        files = [
            s.rfilename for s in HfApi().repo_info(model, revision=revision).siblings
        ]
    except Exception:
        return None
    if any(f == "config.json" for f in files):
        return None

    candidates = [f for f in files if f.endswith(".gguf")]
    if not candidates:
        return None
    if len(candidates) > 1:
        listing = "\n  ".join(f"{model}/{f}" for f in sorted(candidates))
        raise ValueError(
            f"{model} contains {len(candidates)} .gguf files; name the one to "
            f"serve:\n  {listing}"
        )
    return hf_hub_download(model, candidates[0], revision=revision)


def gguf_sidecar_dir(
    gguf_path: Union[str, os.PathLike], sentinel: str
) -> Optional[Path]:
    """Directory containing *sentinel* next to a .gguf file, if there is one."""
    directory = Path(gguf_path).parent
    return directory if (directory / sentinel).is_file() else None


# ---------------------------------------------------------------------------
# Rope / text config helpers
# ---------------------------------------------------------------------------


def get_rope_config(config):
    """Get (rope_theta, rope_params) from config, supporting both v4 and v5.

    Trust-remote-code configs or parent configs passed to sub-models may not
    have the v5 ``rope_parameters`` property, so we fall back to the v4-style
    ``config.rope_theta`` / ``config.rope_scaling`` attributes.

    Returns:
        (rope_theta, rope_params): In v5, rope_params is the full
        rope_parameters dict (which subsumes rope_scaling and includes
        rope_theta). In v4, rope_params is the rope_scaling dict or None.
    """
    rope_params = getattr(config, "rope_parameters", None)
    if rope_params is not None:
        rope_theta = rope_params.get("rope_theta", getattr(config, "rope_theta", 10000))
        return rope_theta, rope_params
    return getattr(config, "rope_theta", 10000), getattr(config, "rope_scaling", None)


def _patch_text_config(parent_config: PretrainedConfig, text_config):
    """Synchronize standard attributes between parent config and text sub-config.

    In transformers v5, the "untangle config" refactor removed automatic
    inheritance of top-level PretrainedConfig attributes (pad_token_id,
    tie_word_embeddings, etc.) from sub-configs. Downstream code expects
    these attributes to be present on both configs (some models pass the
    parent directly to the language model, others pass the text sub-config),
    so we propagate in both directions when an attribute is missing.
    (See https://github.com/huggingface/transformers/pull/41541)
    """
    _ATTRS_TO_PROPAGATE = [
        "pad_token_id",
        "bos_token_id",
        "eos_token_id",
        "tie_word_embeddings",
    ]
    for attr in _ATTRS_TO_PROPAGATE:
        parent_has = hasattr(parent_config, attr)
        text_has = hasattr(text_config, attr)
        if parent_has and not text_has:
            setattr(text_config, attr, getattr(parent_config, attr))
        elif text_has and not parent_has:
            setattr(parent_config, attr, getattr(text_config, attr))
    return text_config


def get_hf_text_config(config: PretrainedConfig):
    """Get the "sub" config relevant to llm for multi modal models.
    No op for pure text models.
    """
    if config.architectures is not None:
        class_name = config.architectures[0]
        if class_name.startswith("Llava") and class_name.endswith("ForCausalLM"):
            # We support non-hf version of llava models, so we do not want to
            # read the wrong values from the unused default text_config.
            # NOTE(HandH1998): We set `torch_dtype` of config to `torch.float16` for the weights, as
            # `torch.float16` is default used for image features in `python/sglang/srt/models/llava.py`.
            setattr(config, "dtype", torch.float16)
            return config

    text_config = None

    # Some models (e.g. DeepSeek-OCR) store sub-configs as plain dicts.
    # Convert to PretrainedConfig early so hasattr() checks and asserts work.
    parent_dtype = getattr(config, "dtype", None)
    for _attr in ("text_config", "llm_config", "language_config", "thinker_config"):
        _sub = getattr(config, _attr, None)
        if isinstance(_sub, dict):
            _converted = PretrainedConfig(**_sub)
            if getattr(_converted, "dtype", None) is None and parent_dtype is not None:
                _converted.dtype = parent_dtype
            setattr(config, _attr, _converted)
        elif _sub is not None and parent_dtype is not None:
            # transformers v5 multimodal configs (e.g. Mistral3Config) carry
            # `dtype` only on the top-level config, leaving the sub-configs at
            # None. Without this, _get_and_verify_dtype falls back to float32
            # and then "auto" downcasts to float16, which overflows the Pixtral
            # vision tower on real images and produces NaN features.
            if getattr(_sub, "dtype", None) is None:
                _sub.dtype = parent_dtype

    # Priority: thinker_config > llm_config > language_config > text_config
    if hasattr(config, "thinker_config"):
        # qwen2.5 omni
        thinker_config = config.thinker_config
        if hasattr(thinker_config, "text_config"):
            setattr(
                thinker_config.text_config,
                "dtype",
                getattr(thinker_config, "dtype", None),
            )
            text_config = thinker_config.text_config
        else:
            text_config = thinker_config
    elif hasattr(config, "llm_config"):
        # PointsV1.5 Chat Model
        assert hasattr(config.llm_config, "num_attention_heads")
        text_config = config.llm_config
    elif hasattr(config, "language_config"):
        text_config = config.language_config
    elif hasattr(config, "text_config"):
        # The code operates under the assumption that text_config should have
        # `num_attention_heads` (among others). Assert here to fail early
        # if transformers config doesn't align with this assumption.
        assert hasattr(config.text_config, "num_attention_heads")
        text_config = config.text_config

    # Ensure rope_scaling dicts have "type" for remote-code compat (v5).
    normalize_rope_scaling_compat(config)

    if text_config is not None:
        return _patch_text_config(config, text_config)
    return config


# ---------------------------------------------------------------------------
# Model-specific helpers
# ---------------------------------------------------------------------------


def _ensure_sub_configs(config: PretrainedConfig, *attr_names: str) -> None:
    """Convert dict-valued sub-configs to proper AutoConfig objects in-place."""
    for attr in attr_names:
        sub = getattr(config, attr, None)
        if sub is not None and isinstance(sub, dict):
            setattr(config, attr, AutoConfig.for_model(**sub))


def _is_deepseek_ocr_model(config: PretrainedConfig) -> bool:
    # TODO: Remove this workaround once AutoConfig correctly identifies deepseek-ocr.
    # Hugging Face's AutoConfig currently misidentifies it as deepseekvl2.
    auto_map = getattr(config, "auto_map", None) or {}
    return auto_map.get("AutoModel") == "modeling_deepseekocr.DeepseekOCRForCausalLM"


def _is_deepseek_ocr2_model(config: PretrainedConfig) -> bool:
    auto_map = getattr(config, "auto_map", None) or {}
    return auto_map.get("AutoModel") == "modeling_deepseekocr2.DeepseekOCR2ForCausalLM"


def _override_v_head_dim_if_zero(config: PretrainedConfig, patch: int = 128) -> None:
    patched = False
    for attr in ("text_config", "language_config"):
        sub = getattr(config, attr, None)
        if sub is None:
            continue
        if isinstance(sub, dict):
            if sub.get("v_head_dim") == 0:
                sub["v_head_dim"] = patch
                patched = True
        elif getattr(sub, "v_head_dim", None) == 0:
            sub.v_head_dim = patch
            patched = True
    if patched:
        logger.warning(
            f"Overriding v_head_dim from 0 to {patch} to avoid potential issues."
        )


# ---------------------------------------------------------------------------
# Context length / generation config
# ---------------------------------------------------------------------------

# Models don't use the same configuration key for determining the maximum
# context length.  Store them here so we can sanely check them.
# NOTE: The ordering here is important. Some models have two of these and we
# have a preference for which value gets used.
CONTEXT_LENGTH_KEYS = [
    "max_sequence_length",
    "seq_length",
    "max_seq_len",
    "model_max_length",
    "max_position_embeddings",
]


def get_context_length(config):
    """Get the context length of a model from a huggingface model configs."""
    text_config = config
    rope_scaling = getattr(text_config, "rope_scaling", None)
    if rope_scaling:
        rope_scaling_factor = rope_scaling.get("factor", 1)
        if "original_max_position_embeddings" in rope_scaling:
            rope_scaling_factor = 1
        if rope_scaling.get("rope_type", None) == "llama3":
            rope_scaling_factor = 1
    else:
        rope_scaling_factor = 1

    for key in CONTEXT_LENGTH_KEYS:
        val = getattr(text_config, key, None)
        if val is not None:
            return int(rope_scaling_factor * val)
    return 2048


@lru_cache_frozenset(maxsize=32)
def get_generation_config(
    model: str,
    trust_remote_code: bool,
    revision: Optional[str] = None,
    **kwargs,
):
    if check_gguf_file(model):
        sidecar = gguf_sidecar_dir(model, "generation_config.json")
        if sidecar is not None:
            model = str(sidecar)
        else:
            from .gguf_native import (
                build_gguf_generation_config,
                has_native_gguf_support,
            )

            if has_native_gguf_support(model):
                return build_gguf_generation_config(model)

    if get_bool_env_var("SGLANG_USE_MODELSCOPE"):
        from modelscope import GenerationConfig
    else:
        from transformers import GenerationConfig

    try:
        return GenerationConfig.from_pretrained(
            model, trust_remote_code=trust_remote_code, revision=revision, **kwargs
        )
    except (FileNotFoundError, OSError) as e:
        # A missing generation_config.json is normal for many checkpoints and
        # is surfaced by HF as a generic OSError (not FileNotFoundError). Treat
        # it as benign — proceed without a generation config, at DEBUG level so
        # normal startup logs stay quiet.
        logger.debug(
            "No generation config for %s: %s. Proceeding without it.",
            model,
            e,
        )
        return None


# ---------------------------------------------------------------------------
# Tokenizer / processor helpers
# ---------------------------------------------------------------------------


# Some models don't have an available processor, e.g.: InternVL
def get_tokenizer_from_processor(processor):
    from transformers import PreTrainedTokenizerBase

    if isinstance(processor, PreTrainedTokenizerBase):
        return processor
    return processor.tokenizer


# Turn-final markers that some checkpoints ship without EOS metadata:
# <|eom_id|> (Llama-3 tool use), <|content_model_end_sampling|> (Inkling,
# whose bundled tokenizer config leaves eos_token unset), and
# <|ifm|im_end|> (some K2 Horizon checkpoints, notably 0.9B, name only
# <|endoftext|> as EOS).
_ADDITIONAL_STOP_TOKEN_TEXTS = (
    "<|eom_id|>",
    "<|content_model_end_sampling|>",
    "<|ifm|im_end|>",
)


def attach_additional_stop_token_ids(tokenizer):
    added = tokenizer.get_added_vocab()
    stop_ids = {added[text] for text in _ADDITIONAL_STOP_TOKEN_TEXTS if text in added}
    assistant_id = added.get("<|assistant|>")
    if assistant_id is not None and isinstance(tokenizer.chat_template, str):
        from sglang.srt.parser.template_detection import is_glm53_template

        if is_glm53_template(tokenizer.chat_template):
            # The checkpoint can emit another assistant turn after the answer.
            stop_ids.add(assistant_id)
    tokenizer.additional_stop_token_ids = stop_ids or None
