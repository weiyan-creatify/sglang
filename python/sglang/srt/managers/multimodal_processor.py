# TODO: also move pad_input_ids into this module
import importlib
import inspect
import logging
import os
import pkgutil
import re
from typing import Dict, List, Set, Tuple

from sglang.srt.configs.model_config import ModelImpl
from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor
from sglang.srt.multimodal.token_space_mm_process.registry import (
    serving_spec_for,
    strategy_for,
)
from sglang.srt.multimodal.token_space_mm_process.serving_processor import (
    TokenSpaceSGLangProcessor,
)
from sglang.srt.runtime_context import get_mm, get_model
from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)

# Matches class-body `models = [...]` / `models: ... = (...)` declarations so
# `import_processors()` can index multimodal processor packages in ~10 ms
# instead of eagerly importing all ~70 VLM processor + model modules (~6 s per
# process across TokenizerManager and every TP rank).
_MODELS_DECL_RE = re.compile(
    r"^[ \t]+models(?:\s*:[^=\n]+)?\s*=\s*[\[\(](.*?)[\]\)]",
    re.MULTILINE | re.DOTALL,
)
_IDENT_RE = re.compile(r"\b([A-Z][A-Za-z0-9_]*)\b")

_INDEXED_PACKAGES: Set[Tuple[str, bool]] = set()
_LOADED_MODULES: Set[Tuple[str, bool]] = set()
_ARCH_TO_MODULES: Dict[str, List[Tuple[str, bool]]] = {}
_UNINDEXED_MODULES: List[Tuple[str, bool]] = []
_ALL_PENDING_MODULES: List[Tuple[str, bool]] = []


def _register_module(module_name: str, overwrite: bool = False) -> None:
    key = (module_name, overwrite)
    if key in _LOADED_MODULES:
        return
    _LOADED_MODULES.add(key)
    try:
        module = importlib.import_module(module_name)
    except Exception as e:
        logger.warning(f"Ignore import error when loading {module_name}: {e}")
        return
    all_members = inspect.getmembers(module, inspect.isclass)
    classes = [
        member for _, member in all_members if member.__module__ == module.__name__
    ]
    for cls in (cls for cls in classes if issubclass(cls, BaseMultimodalProcessor)):
        assert hasattr(cls, "models")
        for arch in getattr(cls, "models"):
            if overwrite:
                for model_cls in list(dict.keys(PROCESSOR_MAPPING)):
                    if model_cls.__name__ == arch.__name__:
                        dict.__delitem__(PROCESSOR_MAPPING, model_cls)
                        break
            dict.__setitem__(PROCESSOR_MAPPING, arch, cls)


def _hydrate_all_processors() -> None:
    if not _ALL_PENDING_MODULES:
        return
    pending = list(_ALL_PENDING_MODULES)
    _ALL_PENDING_MODULES.clear()
    for module_name, overwrite in pending:
        _register_module(module_name, overwrite)


class _LazyProcessorMapping(dict):
    """Dict preserving full backward compatibility for direct inspections of
    ``PROCESSOR_MAPPING`` (e.g. ``.items()``, ``.values()``, tests) while
    letting ``get_mm_processor_cls`` load only the requested architecture."""

    def __iter__(self):
        _hydrate_all_processors()
        return super().__iter__()

    def __len__(self):
        _hydrate_all_processors()
        return super().__len__()

    def __bool__(self):
        _hydrate_all_processors()
        return super().__bool__()

    def __contains__(self, key):
        if super().__contains__(key):
            return True
        _hydrate_all_processors()
        return super().__contains__(key)

    def __getitem__(self, key):
        if super().__contains__(key):
            return super().__getitem__(key)
        _hydrate_all_processors()
        return super().__getitem__(key)

    def get(self, key, default=None):
        if super().__contains__(key):
            return super().__getitem__(key)
        _hydrate_all_processors()
        return super().get(key, default)

    def keys(self):
        _hydrate_all_processors()
        return super().keys()

    def values(self):
        _hydrate_all_processors()
        return super().values()

    def items(self):
        _hydrate_all_processors()
        return super().items()

    def copy(self):
        _hydrate_all_processors()
        return dict(super().items())

    def __repr__(self):
        _hydrate_all_processors()
        return super().__repr__()


PROCESSOR_MAPPING = _LazyProcessorMapping()


def _extract_static_arch_names(source_path: str) -> List[str]:
    try:
        with open(source_path, "r", encoding="utf-8", errors="ignore") as f:
            src = f.read()
    except OSError:
        return []
    names: List[str] = []
    for match in _MODELS_DECL_RE.finditer(src):
        body = re.sub(r"#[^\n]*", "", match.group(1))
        names.extend(_IDENT_RE.findall(body))
    return names


def import_processors(package_name: str, overwrite: bool = False):
    pkg_key = (package_name, overwrite)
    if pkg_key in _INDEXED_PACKAGES:
        return
    _INDEXED_PACKAGES.add(pkg_key)

    package = importlib.import_module(package_name)
    for finder, name, ispkg in pkgutil.iter_modules(
        package.__path__, package_name + "."
    ):
        if ispkg:
            continue
        short_name = name.rsplit(".", 1)[-1]
        if short_name == "base_processor":
            continue
        entry = (name, overwrite)
        _ALL_PENDING_MODULES.append(entry)

        finder_path = getattr(finder, "path", None)
        source_path = (
            os.path.join(finder_path, short_name + ".py")
            if isinstance(finder_path, str)
            else None
        )
        arch_names = (
            _extract_static_arch_names(source_path)
            if source_path and os.path.isfile(source_path)
            else []
        )
        if arch_names:
            for arch_name in arch_names:
                _ARCH_TO_MODULES.setdefault(arch_name, []).append(entry)
        elif overwrite:
            # Unindexed overwrite plugins must load eagerly so they can override
            # statically indexed architectures.
            _register_module(name, overwrite=True)
        else:
            _UNINDEXED_MODULES.append(entry)


def _lookup_loaded_processor_cls(architectures, uses_transformers_backend: bool):
    for model_cls, processor_cls in dict.items(PROCESSOR_MAPPING):
        if model_cls.__name__ not in architectures:
            continue
        if not uses_transformers_backend or getattr(
            processor_cls, "supports_transformers_backend", False
        ):
            return processor_cls
    return None


def get_mm_processor_cls(hf_config, model_config=None):
    """The class :func:`get_mm_processor` would instantiate, or ``None`` when the
    architecture has no registered processor."""
    model_impl = str(get_model().model_impl).lower()
    uses_transformers_backend = model_impl == "transformers"
    if model_impl == "auto" and model_config is not None:
        from sglang.srt.model_loader.utils import get_resolved_model_impl

        uses_transformers_backend = (
            get_resolved_model_impl(model_config) == ModelImpl.TRANSFORMERS
        )

    # The transformers backend keeps the legacy processors.
    if get_mm().enable_token_space_processor and not uses_transformers_backend:
        strategy_class = strategy_for(hf_config)
        if strategy_class is not None:
            return TokenSpaceSGLangProcessor.for_strategy_and_serving_spec(
                strategy_class, serving_spec_for(hf_config)
            )

    architectures = getattr(hf_config, "architectures", None) or ()
    for arch_name in architectures:
        for mod_name, overwrite in _ARCH_TO_MODULES.get(arch_name, ()):
            _register_module(mod_name, overwrite)

    processor_cls = _lookup_loaded_processor_cls(
        architectures, uses_transformers_backend
    )
    if processor_cls is not None:
        return processor_cls

    # Fallback 1: modules without static `models = [...]` declarations (e.g.
    # dynamically assembled model lists or compiled extension modules).
    if _UNINDEXED_MODULES:
        unindexed = list(_UNINDEXED_MODULES)
        _UNINDEXED_MODULES.clear()
        for mod_name, overwrite in unindexed:
            _register_module(mod_name, overwrite)
        processor_cls = _lookup_loaded_processor_cls(
            architectures, uses_transformers_backend
        )
        if processor_cls is not None:
            return processor_cls

    # Fallback 2: hydrate any remaining pending modules (e.g. imported aliases).
    if _ALL_PENDING_MODULES:
        _hydrate_all_processors()
        processor_cls = _lookup_loaded_processor_cls(
            architectures, uses_transformers_backend
        )
        if processor_cls is not None:
            return processor_cls

    if uses_transformers_backend:
        from sglang.srt.multimodal.processors.transformers_auto import (
            TransformersAutoMultimodalProcessor,
        )

        return TransformersAutoMultimodalProcessor

    return None


def get_mm_processor(
    hf_config,
    server_args: ServerArgs,
    processor,
    transport_mode,
    model_config=None,
    **kwargs,
) -> BaseMultimodalProcessor:
    processor_cls = get_mm_processor_cls(hf_config, model_config)
    if processor_cls is None:
        raise ValueError(
            f"No processor registered for architecture: {hf_config.architectures}.\n"
            f"Registered architectures: {[model_cls.__name__ for model_cls in PROCESSOR_MAPPING.keys()]}"
        )
    mm_processor = processor_cls(
        hf_config, server_args, processor, transport_mode, **kwargs
    )
    # Bound after construction, so a subclass's own constructor needs no new argument.
    if model_config is not None and isinstance(
        mm_processor, (BaseMultimodalProcessor, TokenSpaceSGLangProcessor)
    ):
        mm_processor.bind_model_dtype(model_config.dtype)
    return mm_processor
