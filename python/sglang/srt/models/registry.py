# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/v0.6.4.post1/vllm/model_executor/models/registry.py

import ast
import hashlib
import importlib
import json
import logging
import os
import pkgutil
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import AbstractSet, Dict, List, Optional, Tuple, Type, Union

import torch.nn as nn

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)


@dataclass
class _ModelRegistry:
    # Keyed by model_arch
    models: Dict[str, Union[Type[nn.Module], str]] = field(default_factory=dict)
    _default_models_loaded: bool = True
    # model_arch -> module of a default model that is not imported yet
    _indexed_modules: Dict[str, str] = field(default_factory=dict)

    def _load_default_models(self):
        if self._default_models_loaded:
            return

        self.models = import_model_classes("sglang.srt.models") | self.models
        self._default_models_loaded = True
        self._indexed_modules = {}

    def _load_indexed_model(self, model_arch: str) -> Optional[Type[nn.Module]]:
        """Import the one module the index names for this architecture."""
        module_name = self._indexed_modules.get(model_arch)
        if module_name is None:
            return None
        module = importlib.import_module(module_name)
        for model_cls in _entry_classes(module):
            self.models.setdefault(model_cls.__name__, model_cls)
        return self.models.get(model_arch)

    def register(
        self, package_name: str, overwrite: bool = False, strict: bool = False
    ):
        self._load_default_models()
        new_models = import_model_classes(package_name, strict=strict)
        if overwrite:
            self.models.update(new_models)
        else:
            for arch, cls in new_models.items():
                if arch in self.models:
                    raise ValueError(
                        f"Model architecture {arch} already registered. Set overwrite=True to replace."
                    )
                self.models[arch] = cls

    def register_class(
        self, arch: str, cls: Type[nn.Module], overwrite: bool = False
    ) -> None:
        """Register ``cls`` under ``arch``: a model class built at runtime, which
        ``register`` cannot import from a package. An overwrite leaves the
        built-in models deferred and wins over them once they load."""
        if not overwrite and self.is_arch_supported(arch):
            raise ValueError(
                f"Model architecture {arch} already registered. Set overwrite=True to replace."
            )
        self.models[arch] = cls

    def get_supported_archs(self) -> AbstractSet[str]:
        self._load_default_models()
        return self.models.keys()

    def is_arch_supported(self, architecture: str) -> bool:
        return (
            architecture in self.models
            or architecture in self._indexed_modules
            or architecture in self.get_supported_archs()
        )

    def _raise_for_unsupported(self, architectures: List[str]):
        all_supported_archs = self.get_supported_archs()

        if any(arch in all_supported_archs for arch in architectures):
            raise ValueError(
                f"Model architectures {architectures} failed "
                "to be inspected. Please check the logs for more details."
            )

        raise ValueError(
            f"Model architectures {architectures} are not supported for now. "
            f"Supported architectures: {all_supported_archs}"
        )

    def _try_load_model_cls(self, model_arch: str) -> Optional[Type[nn.Module]]:
        if model_arch not in self.models:
            return None

        return self.models[model_arch]

    def _normalize_archs(
        self,
        architectures: Union[str, List[str]],
    ) -> List[str]:
        if isinstance(architectures, str):
            architectures = [architectures]
        if not architectures:
            logger.warning("No model architectures are specified")

        # filter out support architectures
        normalized_arch = list(
            filter(lambda model: model in self.models, architectures)
        )

        # make sure Transformers backend is put at the last as a fallback
        if len(normalized_arch) != len(architectures):
            normalized_arch.append("TransformersForCausalLM")
        return normalized_arch

    def resolve_model_cls(
        self,
        architectures: Union[str, List[str]],
    ) -> Tuple[Type[nn.Module], str]:
        # Fast startup path: resolve registered models without importing defaults.
        if architectures:
            first_arch = (
                architectures if isinstance(architectures, str) else architectures[0]
            )
            model_cls = self.models.get(first_arch) or self._load_indexed_model(
                first_arch
            )
            if model_cls is not None:
                return model_cls, first_arch

        self._load_default_models()
        architectures = self._normalize_archs(architectures)

        for arch in architectures:
            model_cls = self._try_load_model_cls(arch)
            if model_cls is not None:
                return (model_cls, arch)

        return self._raise_for_unsupported(architectures)


@lru_cache()
def import_model_classes(package_name: str, strict: bool = False):
    model_arch_name_to_cls = {}
    package = importlib.import_module(package_name)
    for _, name, ispkg in pkgutil.iter_modules(package.__path__, package_name + "."):
        if not ispkg:
            if name.split(".")[-1] in envs.SGLANG_DISABLED_MODEL_ARCHS.get():
                logger.debug(f"Skip loading {name} due to SGLANG_DISABLED_MODEL_ARCHS")
                continue

            try:
                module = importlib.import_module(name)
            except Exception as e:
                if strict:
                    raise
                logger.warning(f"Ignore import error when loading {name}: {e}")
                continue
            for entry in _entry_classes(module):
                assert entry.__name__ not in model_arch_name_to_cls, (
                    f"Duplicated model implementation for {entry.__name__}"
                )
                model_arch_name_to_cls[entry.__name__] = entry

    return model_arch_name_to_cls


def _entry_classes(module) -> List[Type[nn.Module]]:
    if not hasattr(module, "EntryClass"):
        return []
    entry = module.EntryClass
    # A list supports multiple model classes in one module.
    return entry if isinstance(entry, list) else [entry]


def _model_index_path(package_name: str) -> str:
    """Where the architecture index of a model package is kept. The name
    changes with any module file of the package, so an index never outlives
    the sources it was built from."""
    package = importlib.import_module(package_name)
    files = []
    for directory in package.__path__:
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.name.endswith(".py"):
                    stat = entry.stat()
                    files.append((entry.name, stat.st_size, stat.st_mtime_ns))
    key = repr((sorted(files), sorted(envs.SGLANG_DISABLED_MODEL_ARCHS.get())))
    return os.path.join(
        os.path.expanduser(envs.SGLANG_CACHE_DIR.get()),
        "model_registry",
        f"{package_name}-{hashlib.sha1(key.encode()).hexdigest()[:16]}.json",
    )


def _read_model_index(package_name: str) -> Optional[Dict[str, str]]:
    try:
        with open(_model_index_path(package_name)) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _write_model_index_entries(package_name: str, index: Dict[str, str]) -> None:
    path = _model_index_path(package_name)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(f"{path}.{os.getpid()}.tmp", "w") as f:
            json.dump(index, f)
        os.replace(f"{path}.{os.getpid()}.tmp", path)
    except OSError:
        pass  # a read-only cache directory: every start rebuilds the index


def _write_model_index(package_name: str, models: Dict[str, Type[nn.Module]]) -> None:
    index = {
        arch: model_cls.__module__
        for arch, model_cls in models.items()
        if model_cls.__module__.startswith(package_name + ".")
    }
    _write_model_index_entries(package_name, index)


_ENTRY_CLASS_RE = re.compile(
    r"^EntryClass\s*=\s*(?:\[[^\]]*\]|\([^)]*\)|[A-Za-z_]\w*)",
    re.MULTILINE,
)


def _extract_static_entry_names(path: str) -> List[str]:
    """Statically extract top-level ``EntryClass`` symbol names from a model file."""
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - 4096))
            tail = fh.read().decode("utf-8", errors="ignore")
        match = _ENTRY_CLASS_RE.search(tail)
        if match is None and size > 4096:
            with open(path, "r", encoding="utf-8", errors="ignore") as fh:
                match = _ENTRY_CLASS_RE.search(fh.read())
        if match is None:
            return []
        stmt = ast.parse(match.group(0)).body[0]
        if not isinstance(stmt, ast.Assign):
            return []
        val = stmt.value
        if isinstance(val, ast.Name):
            return [val.id]
        if isinstance(val, (ast.List, ast.Tuple)) and all(
            isinstance(elt, ast.Name) for elt in val.elts
        ):
            return [elt.id for elt in val.elts]
    except (OSError, SyntaxError, IndexError):
        return []
    return []


def _build_static_model_index(package_name: str) -> Optional[Dict[str, str]]:
    """Build ``arch -> module_name`` without importing every model module."""
    try:
        package = importlib.import_module(package_name)
    except Exception:
        return None
    disabled = set(envs.SGLANG_DISABLED_MODEL_ARCHS.get())
    index: Dict[str, str] = {}
    for directory in package.__path__:
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    if not entry.name.endswith(".py") or not entry.is_file():
                        continue
                    stem = entry.name[:-3]
                    if stem in ("__init__", "registry") or stem in disabled:
                        continue
                    module_name = f"{package_name}.{stem}"
                    for arch in _extract_static_entry_names(entry.path):
                        index.setdefault(arch, module_name)
        except OSError:
            return None
    return index or None


ModelRegistry = _ModelRegistry()
if external_pkg := envs.SGLANG_EXTERNAL_MODEL_PACKAGE.get():
    # Defer default model imports to speed up startup when using external models.
    ModelRegistry._default_models_loaded = False
    ModelRegistry.models.update(import_model_classes(external_pkg))
elif (_index := _read_model_index("sglang.srt.models")) is not None:
    # An earlier start recorded which module defines each architecture: import
    # the one a start asks for, and the rest only if something lists them all.
    ModelRegistry._default_models_loaded = False
    ModelRegistry._indexed_modules = _index
elif (_index := _build_static_model_index("sglang.srt.models")) is not None:
    # Build the architecture index statically in ~15 ms without eagerly
    # importing all model modules (and their heavy optional dependencies).
    ModelRegistry._default_models_loaded = False
    ModelRegistry._indexed_modules = _index
    _write_model_index_entries("sglang.srt.models", _index)
else:
    ModelRegistry.register("sglang.srt.models")
    _write_model_index("sglang.srt.models", ModelRegistry.models)
