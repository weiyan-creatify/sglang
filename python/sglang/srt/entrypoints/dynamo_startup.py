"""Skip eager TorchDynamo / Inductor initialization when torch.compile is unused.

Even when ``--enable-torch-compile`` is not passed, dozens of top-level
``@torch.compile(...)`` and ``@torch.compiler.disable`` decorators across
SGLang and its dependencies trigger ``torch._dynamo``, ``sympy``,
``torch._inductor``, ``networkx``, and ``redis`` imports at module load time
(hundreds of modules, several seconds on cold container filesystems).

Setting ``TORCHDYNAMO_DISABLE=1`` skips backend registration, but PyTorch's
``torch.compile`` and ``torch.compiler.disable`` still eagerly import
``torch._dynamo`` and ``torch._inductor.config`` before checking the flag.
This module provides two lightweight, stdlib-only helpers:

1. ``configure_dynamo_for_cli(argv)``: when ``sglang serve`` is launched
   without ``--enable-torch-compile`` (and the user has not explicitly set
   ``TORCHDYNAMO_DISABLE`` or ``SGLANG_ENABLE_TORCH_COMPILE``), sets
   ``TORCHDYNAMO_DISABLE=1`` and installs the fast-path shim.
2. ``install_dynamo_disable_fast_path()``: when ``TORCHDYNAMO_DISABLE=1`` is
   active (whether set by CLI, user, or Foundry), short-circuits
   ``torch.compile`` and ``torch.compiler.disable`` before ``torch._dynamo``
   is imported, delegating to PyTorch's original implementations whenever
   ``TORCHDYNAMO_DISABLE`` is cleared or ``torch._dynamo`` is already loaded.
"""

from __future__ import annotations

import importlib.abc
import importlib.util
import os
import sys
from typing import List, Sequence

from sglang.srt.environ import envs

_COMPILE_CLI_FLAGS = (
    "--enable-torch-compile",
    "--enable-torch-compile-debug-mode",
)

_fast_path_installed = False


def _argv_enables_torch_compile(argv: Sequence[str]) -> bool:
    for arg in argv:
        if arg in _COMPILE_CLI_FLAGS:
            return True
        if any(arg.startswith(flag + "=") for flag in _COMPILE_CLI_FLAGS):
            return True
    return False


def should_skip_dynamo(argv: Sequence[str]) -> bool:
    """Whether this CLI launch does not use TorchDynamo and may disable it."""
    # Respect any explicit user or tool setting (e.g. TORCHDYNAMO_DISABLE=0).
    if "TORCHDYNAMO_DISABLE" in os.environ:
        return False
    if envs.SGLANG_ENABLE_TORCH_COMPILE.get():
        return False
    if _argv_enables_torch_compile(argv):
        return False
    return True


def _is_dynamo_disabled() -> bool:
    return os.environ.get("TORCHDYNAMO_DISABLE") == "1"


def _patch_torch_module(torch_mod) -> None:
    if getattr(torch_mod, "_sglang_dynamo_fast_path", False):
        return
    torch_mod._sglang_dynamo_fast_path = True

    orig_compile = getattr(torch_mod, "compile", None)
    if callable(orig_compile):

        def _fast_compile(model=None, /, *args, **kwargs):
            if _is_dynamo_disabled() and "torch._dynamo" not in sys.modules:
                if model is None:
                    return lambda fn: fn
                return model
            return orig_compile(model, *args, **kwargs)

        _fast_compile.__wrapped__ = orig_compile
        torch_mod.compile = _fast_compile

    compiler_mod = getattr(torch_mod, "compiler", None)
    orig_disable = (
        getattr(compiler_mod, "disable", None) if compiler_mod is not None else None
    )
    if callable(orig_disable):

        def _fast_disable(fn=None, recursive=True, *, reason=None):
            if _is_dynamo_disabled() and "torch._dynamo" not in sys.modules:
                if fn is None:
                    return lambda f: f
                return fn
            return orig_disable(fn, recursive, reason=reason)

        _fast_disable.__wrapped__ = orig_disable
        compiler_mod.disable = _fast_disable


class _PatchTorchOnImport(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname != "torch":
            return None
        try:
            sys.meta_path.remove(self)
        except ValueError:
            pass
        spec = importlib.util.find_spec(fullname)
        if spec is None or spec.loader is None:
            return spec
        exec_module = spec.loader.exec_module

        def _exec_and_patch(module):
            exec_module(module)
            _patch_torch_module(module)

        spec.loader.exec_module = _exec_and_patch
        return spec


def install_dynamo_disable_fast_path() -> None:
    """Short-circuit torch.compile / torch.compiler.disable when
    ``TORCHDYNAMO_DISABLE=1`` so importing decorated modules never pulls in
    ``torch._dynamo`` or ``torch._inductor``."""
    global _fast_path_installed
    if _fast_path_installed or not _is_dynamo_disabled():
        return
    _fast_path_installed = True

    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        _patch_torch_module(torch_mod)
    else:
        sys.meta_path.insert(0, _PatchTorchOnImport())


def configure_dynamo_for_cli(argv: List[str]) -> None:
    """Configure TorchDynamo for ``sglang serve`` before importing torch or
    spawning prestarted schedulers."""
    if should_skip_dynamo(argv):
        os.environ["TORCHDYNAMO_DISABLE"] = "1"
    install_dynamo_disable_fast_path()
