"""Save a model's state as it is once loading has finished, and bring a freshly
built model to that state without going through the checkpoint.

A checkpoint load runs a Python weight loader per checkpoint tensor and then
each quantization method's post-processing. Both are functions of the
checkpoint and the launch configuration alone, so their result can be kept.

`describe` lists everything reachable from the model: parameters, buffers and
attributes of every module, through containers and the package's plain helper
objects. `save` compares the lists from before and after the load, refuses a
load that changed anything other than tensors and plain values, and writes
every tensor's bytes once, with the views that share them. `restore` replays
those changes on a freshly built model and reads the bytes straight into its
tensors.
"""

import ast
import contextlib
import enum
import importlib
import inspect
import json
import logging
import math
import os
import time
import types
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import torch
from torch import nn

from sglang.srt.model_loader.loaded_state_upload import start_file_range_uploads
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)

_MANIFEST_NAME = "manifest.json"
_FORMAT_VERSION = 2
# A part file ends at the first segment boundary past this size, so the CLI's
# per-file readers can prefetch the parts in parallel.
_PART_BYTES = 4 << 30
# Host memory one device-to-file copy holds at a time.
_COPY_BYTES = 1 << 30
# Nesting of lists, dicts and plain objects below a module attribute.
_MAX_DEPTH = 3
_MAX_CONTAINER_LENGTH = 4096
# A segment starts at a multiple of this within its storage and within each
# data-*.bin part file, matching CUDA/PyTorch CUDACachingAllocator's 512-byte
# alignment so zero-copy VMM views satisfy TMA/cuBLAS/FlashInfer alignment.
_SEGMENT_ALIGNMENT = 512

_REGISTRIES = ("_parameters", "_buffers", "_modules")
_SCALAR_TYPES = (type(None), bool, int, float, str, bytes)
_REPR_TYPES = (enum.Enum, torch.dtype, torch.device, torch.Size)
_DTYPES = {
    str(dtype): dtype
    for dtype in vars(torch).values()
    if isinstance(dtype, torch.dtype)
}

Path = Tuple[Any, ...]
Description = List[Any]


def _sub_slots(value: Any, depth: int) -> Optional[List[Tuple[Tuple[str, Any], Any]]]:
    """The slots nested in `value`, or None when it is a leaf."""
    if depth >= _MAX_DEPTH:
        return None
    if isinstance(value, (list, tuple)):
        if len(value) > _MAX_CONTAINER_LENGTH:
            return None
        return [(("i", index), item) for index, item in enumerate(value)]
    if isinstance(value, dict):
        if len(value) > _MAX_CONTAINER_LENGTH:
            return None
        return [
            (("k", repr(key)), item)
            for key, item in value.items()
            if isinstance(key, _SCALAR_TYPES + (torch.dtype,))
        ]
    if isinstance(value, (nn.Module, type, types.ModuleType)) or inspect.isroutine(
        value
    ):
        return None
    if isinstance(value, _SCALAR_TYPES + _REPR_TYPES + (torch.Tensor,)):
        return None
    # Helper objects of this package (quantization methods, layer configs,
    # callable range tables like TGVMRanges) keep tensors and weight-derived
    # values in plain attributes. Never descend into distributed communicators
    # (GroupCoordinator, CustomAllReduce, etc.): their live IPC pointers and
    # backend flags are runtime state, not model weights.
    if (
        type(value).__module__.startswith("sglang.")
        and not type(value).__module__.startswith("sglang.srt.distributed.")
        and hasattr(value, "__dict__")
    ):
        return [(("o", key), item) for key, item in vars(value).items()]
    return None


class _Container:
    def __init__(self, kind: type, length: int):
        self.kind = kind
        self.description = ["container", kind.__qualname__, length]


class _Shared:
    def __init__(self, kind: type, first_path: Path):
        self.description = ["shared", kind.__qualname__]
        self.first_path = first_path


def _walk(model: nn.Module) -> Iterator[Tuple[Path, Any]]:
    """Every slot under the model: parameters, buffers and attributes of each
    module, descending into containers and plain helper objects. A container
    comes before what it holds."""
    seen: Dict[int, Path] = {}

    def descend(path: Path, value: Any, depth: int) -> Iterator[Tuple[Path, Any]]:
        children = _sub_slots(value, depth)
        if children is None:
            yield path, value
            return
        if id(value) in seen:
            # Reached before through another slot; its content is listed there.
            yield path, _Shared(type(value), seen[id(value)])
            return
        seen[id(value)] = path
        yield path, _Container(type(value), len(children))
        for key, item in children:
            yield from descend(path + (key,), item, depth + 1)

    for module_path, module in model.named_modules():
        for registry in ("_parameters", "_buffers"):
            for key, value in getattr(module, registry).items():
                yield (module_path, registry, key), value
        for key, value in vars(module).items():
            if key not in _REGISTRIES:
                yield from descend((module_path, "attr", key), value, 0)


def _describe(value: Any, module_paths: Dict[int, str]) -> Description:
    """What a slot holds, comparable between two processes."""
    if isinstance(value, (_Container, _Shared)):
        return value.description
    if isinstance(value, torch.Tensor):
        return [
            "tensor",
            str(value.dtype),
            list(value.shape),
            value.device.type,
            list(value.stride()),
            isinstance(value, nn.Parameter),
            # Of a parameter only: a view of one carries its autograd history,
            # which is not state.
            isinstance(value, nn.Parameter) and value.requires_grad,
        ]
    if isinstance(value, _SCALAR_TYPES + _REPR_TYPES):
        return ["value", repr(value)]
    if isinstance(value, nn.Module):
        return ["module", module_paths.get(id(value), "<outside the model>")]
    if isinstance(value, (list, tuple, dict)):
        return ["container", type(value).__qualname__, len(value)]
    if callable(value):
        owner = getattr(value, "__self__", None)
        return [
            "callable",
            getattr(value, "__qualname__", type(value).__qualname__),
            module_paths.get(id(owner), "") if isinstance(owner, nn.Module) else "",
        ]
    return ["object", f"{type(value).__module__}.{type(value).__qualname__}"]


def _resolve_enum(spec: List[str]) -> enum.Enum:
    module_name, qualname, member_name = spec
    obj: Any = importlib.import_module(module_name)
    for attr in qualname.split("."):
        obj = getattr(obj, attr)
    if not (isinstance(obj, type) and issubclass(obj, enum.Enum)):
        raise ValueError(f"{module_name}.{qualname} is not an Enum")
    return obj[member_name]


def _resolve_helper_type(spec: List[str]) -> type:
    module_name, qualname = spec
    if not module_name.startswith("sglang.") or module_name.startswith(
        "sglang.srt.distributed."
    ):
        raise ValueError(f"disallowed helper type module: {module_name}")
    obj: Any = importlib.import_module(module_name)
    for attr in qualname.split("."):
        obj = getattr(obj, attr)
    if not isinstance(obj, type) or issubclass(obj, nn.Module):
        raise ValueError(f"{module_name}.{qualname} is not a plain helper class")
    return obj


def _decode_value(
    encoded: str, enums: Optional[Dict[str, List[str]]] = None
) -> Any:
    if encoded in _DTYPES:
        return _DTYPES[encoded]
    if enums and encoded in enums:
        return _resolve_enum(enums[encoded])
    return ast.literal_eval(encoded)


def _path_from_json(raw: list) -> Path:
    return (raw[0], raw[1], raw[2], *(tuple(step) for step in raw[3:]))


def _replayable(
    before: Optional[Description],
    after: Description,
    *,
    key: Optional[str] = None,
    enums: Optional[Dict[str, List[str]]] = None,
    shared_targets: Optional[Dict[str, list]] = None,
    helper_types: Optional[Dict[str, List[str]]] = None,
) -> bool:
    """Whether `restore` can turn a slot described by `before` into `after`."""
    if after[0] == "tensor":
        return True
    if after[0] == "value":
        try:
            _decode_value(after[1], enums)
        except (ValueError, SyntaxError, ImportError, AttributeError, KeyError):
            return False
        return True
    if after[0] == "container":
        # A new dict/list/tuple or sglang helper object is built empty and
        # filled slot by slot; any other container has to be there already.
        if before is not None and before[:2] == after[:2]:
            return True
        if after[1] in ("dict", "list", "tuple"):
            return True
        if helper_types and after[1] in helper_types:
            try:
                _resolve_helper_type(helper_types[after[1]])
            except (ValueError, ImportError, AttributeError):
                return False
            return True
        return False
    if after[0] == "shared":
        return bool(key is not None and shared_targets and key in shared_targets)
    return False


def _holder(model: nn.Module, path: Path) -> Tuple[Any, Any]:
    """The mapping or list a slot lives in, and its key there."""
    module = model.get_submodule(path[0])
    if path[1] != "attr":
        return getattr(module, path[1]), path[2]
    holder: Any = vars(module)
    key: Any = path[2]
    for kind, sub_key in path[3:]:
        holder = holder[key]
        if kind == "i":
            key = sub_key
        elif kind == "k":
            key = next((k for k in holder if repr(k) == sub_key), None)
            if key is None:
                key = _decode_value(sub_key)
        else:
            holder, key = vars(holder), sub_key
    return holder, key


def _get_slot(model: nn.Module, path: Path) -> Any:
    holder, key = _holder(model, path)
    return holder[key]


def _set_slot(model: nn.Module, path: Path, value: Any) -> None:
    holder, key = _holder(model, path)
    if isinstance(holder, tuple):
        raise ValueError(f"cannot assign {path}: it is inside a tuple")
    if isinstance(holder, list):
        holder.extend([None] * (key + 1 - len(holder)))
    elif len(path) == 3:
        # One name lives in one place of a module: its parameters, its buffers
        # or its attributes.
        module = model.get_submodule(path[0])
        for other in (module._parameters, module._buffers, vars(module)):
            if other is not holder:
                other.pop(key, None)
    holder[key] = value


def _delete_slot(model: nn.Module, path: Path) -> None:
    holder, key = _holder(model, path)
    if isinstance(holder, list):
        del holder[key:]
    elif not isinstance(holder, tuple):
        holder.pop(key, None)


def _byte_range(tensor: torch.Tensor) -> Tuple[int, int]:
    """The bytes of its storage a strided tensor spans, first to last element."""
    start = tensor.storage_offset() * tensor.element_size()
    span = 1 + sum(
        (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())
    )
    return start, start + span * tensor.element_size()


def _storage_bytes(storage, device: torch.device, start: int, size: int) -> torch.Tensor:
    """A flat uint8 tensor over `size` bytes of a storage."""
    return torch.empty(0, dtype=torch.uint8, device=device).set_(storage, start, (size,))


@contextlib.contextmanager
def defer_large_cuda_allocs_for_restore(
    target_device: torch.device,
    *,
    min_bytes: int = 1 << 20,
) -> Iterator[None]:
    """Redirect large (>= ``min_bytes``) CUDA factory allocations during model
    ``__init__`` to the ``meta`` device when ``LoadedState.restore`` will
    immediately replace every tensor.

    This prevents ``_initialize_model()`` from allocating a full duplicate copy
    of model weights on GPU (which would OOM on models >50% of VRAM when the
    early VMM preloader already holds the physical slabs, and avoids wasted
    ``cudaMalloc`` + weight-init kernel overhead). Small tensors (< 1 MiB, e.g.
    RoPE ``inv_freq``, routing/index tables, scalars) stay on real CUDA so
    model ``__init__`` code that inspects or computes on them runs unchanged.
    """
    if target_device.type != "cuda":
        yield
        return

    from torch.utils._python_dispatch import TorchDispatchMode

    aten = torch.ops.aten
    _factory_ops = {
        aten.empty.memory_format,
        aten.empty_strided.default,
        aten.zeros.default,
        aten.ones.default,
        aten.full.default,
    }
    _meta = torch.device("meta")

    class _DeferLargeCudaAllocsMode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func in _factory_ops and args:
                kw = kwargs or {}
                raw_dev = kw.get("device")
                if raw_dev is None:
                    eff_type = target_device.type
                elif isinstance(raw_dev, torch.device):
                    eff_type = raw_dev.type
                elif isinstance(raw_dev, str):
                    eff_type = torch.device(raw_dev).type
                else:
                    eff_type = None

                if eff_type == "cuda":
                    shape = args[0]
                    if isinstance(shape, (tuple, list)):
                        dtype = kw.get("dtype")
                        if dtype is None:
                            if func is aten.full.default and len(args) >= 2:
                                val = args[1]
                                if isinstance(val, bool):
                                    dtype = torch.bool
                                elif isinstance(val, int):
                                    dtype = torch.int64
                                else:
                                    dtype = torch.get_default_dtype()
                            else:
                                dtype = torch.get_default_dtype()
                        try:
                            nbytes = math.prod(int(d) for d in shape) * dtype.itemsize
                        except Exception:
                            nbytes = 0
                        if nbytes >= min_bytes:
                            new_kw = dict(kw)
                            new_kw["device"] = _meta
                            return func(*args, **new_kw)
            return func(*args, **(kwargs or {}))

    with _DeferLargeCudaAllocsMode():
        yield


class LoadedState:
    """One rank's saved state under `<directory>/rank_<tp rank>[_pp<pp rank>]/`,
    or with a `_draft[_<idx>]` suffix for a speculative draft model loaded
    beside its target under the same loader arguments."""

    def __init__(
        self,
        *,
        directory: str,
        mode: str,
        num_threads: int,
        is_draft: bool = False,
        draft_model_idx: Optional[int] = None,
    ):
        if mode not in ("save", "load", "auto"):
            raise ValueError(
                f"loaded_state must be 'save', 'load', or 'auto', got {mode!r}"
            )
        self.mode = mode
        parallel = get_parallel()
        name = (
            f"rank_{parallel.tp_rank}"
            if parallel.pp_size == 1
            else f"rank_{parallel.tp_rank}_pp{parallel.pp_rank}"
        )
        if is_draft:
            name += "_draft" if draft_model_idx is None else f"_draft_{draft_model_idx}"
        self._directory = os.path.join(directory, name)
        self._num_threads = num_threads
        self.adopted_preloaded_bytes: int = 0
        self._preload_release_waiter: Optional[Callable[[], None]] = None

    def wait_preload_release(self) -> float:
        """Wait for any deferred C/CUDA preloader VRAM release to finish."""
        waiter = self._preload_release_waiter
        if waiter is None:
            return 0.0
        self._preload_release_waiter = None
        tic = time.perf_counter()
        waiter()
        return time.perf_counter() - tic

    @classmethod
    def from_extra_config(
        cls,
        extra_config: dict,
        *,
        default_num_threads: int,
        is_draft: bool = False,
        draft_model_idx: Optional[int] = None,
    ) -> Optional["LoadedState"]:
        mode = extra_config.get("loaded_state")
        if mode is None:
            return None
        directory = extra_config.get("loaded_state_dir")
        if directory is None:
            raise ValueError("loaded_state needs loaded_state_dir")
        return cls(
            directory=directory,
            mode=mode,
            num_threads=extra_config.get("num_threads", default_num_threads),
            is_draft=is_draft,
            draft_model_idx=draft_model_idx,
        )

    def has_saved_state(self) -> bool:
        """Whether a finished saved state manifest exists for this rank/model."""
        return os.path.isfile(os.path.join(self._directory, _MANIFEST_NAME))

    @staticmethod
    def describe(model: nn.Module) -> Dict[str, Description]:
        """Every slot of the model, keyed by its path."""
        module_paths = {id(module): path for path, module in model.named_modules()}
        slots = {
            json.dumps(path): _describe(value, module_paths)
            for path, value in _walk(model)
        }
        # Slots are keyed by module path, so the module tree is part of the state.
        slots["modules"] = ["modules", sorted(module_paths.values())]
        return slots

    def save(self, model: nn.Module, before_load: Dict[str, Description]) -> None:
        """Write the model's state. `before_load` is `describe(model)` from
        right after the model was built."""
        tic = time.perf_counter()
        module_paths = {id(module): path for path, module in model.named_modules()}
        slots: Dict[str, Description] = {}
        enums: Dict[str, List[str]] = {}
        shared_targets: Dict[str, list] = {}
        helper_types: Dict[str, List[str]] = {}
        tensors: List[Tuple[Path, torch.Tensor]] = []
        for path, value in _walk(model):
            key = json.dumps(path)
            desc = _describe(value, module_paths)
            slots[key] = desc
            if before_load.get(key) != desc:
                if isinstance(value, enum.Enum):
                    enums[repr(value)] = [
                        type(value).__module__,
                        type(value).__qualname__,
                        value.name,
                    ]
                elif isinstance(value, _Shared):
                    shared_targets[key] = list(value.first_path)
                elif (
                    isinstance(value, _Container)
                    and value.kind not in (dict, list, tuple)
                    and value.kind.__module__.startswith("sglang.")
                    and not value.kind.__module__.startswith("sglang.srt.distributed.")
                ):
                    helper_types[value.kind.__qualname__] = [
                        value.kind.__module__,
                        value.kind.__qualname__,
                    ]
            if isinstance(value, torch.Tensor):
                if value.layout != torch.strided or value.is_quantized:
                    raise ValueError(f"cannot save the tensor at {path}: not dense")
                if value.device.type == "meta":
                    raise ValueError(f"cannot save the tensor at {path}: no data")
                tensors.append((path, value))
        slots["modules"] = ["modules", sorted(module_paths.values())]

        unreplayable = [
            f"{key}: {before_load.get(key)} became {after}"
            for key, after in slots.items()
            if before_load.get(key) != after
            and not _replayable(
                before_load.get(key),
                after,
                key=key,
                enums=enums,
                shared_targets=shared_targets,
                helper_types=helper_types,
            )
        ]
        if unreplayable:
            raise ValueError(
                f"loading this model changed {len(unreplayable)} things a saved "
                "state cannot bring back: " + "; ".join(unreplayable[:20])
            )

        # Tensors that overlap in one storage are saved once, as one segment.
        by_storage: Dict[Tuple[str, int], List[int]] = {}
        for index, (_, tensor) in enumerate(tensors):
            if tensor.numel() > 0:
                key = (str(tensor.device), tensor.untyped_storage().data_ptr())
                by_storage.setdefault(key, []).append(index)
        # (a tensor of the storage, first byte, size), then tensor -> (segment, offset)
        segments: List[Tuple[torch.Tensor, int, int]] = []
        location: Dict[int, Tuple[int, int]] = {}
        for members in by_storage.values():
            members.sort(key=lambda index: _byte_range(tensors[index][1]))
            groups: List[Tuple[int, int, List[int]]] = []
            for index in members:
                start, stop = _byte_range(tensors[index][1])
                if groups and start < groups[-1][1]:
                    first, end, group = groups[-1]
                    groups[-1] = (first, max(end, stop), group + [index])
                else:
                    groups.append((start, stop, [index]))
            for first, end, group in groups:
                aligned = first - first % _SEGMENT_ALIGNMENT
                segments.append((tensors[group[0]][1], aligned, end - aligned))
                for index in group:
                    location[index] = (
                        len(segments) - 1,
                        _byte_range(tensors[index][1])[0] - aligned,
                    )

        os.makedirs(self._directory, exist_ok=True)
        manifest_path = os.path.join(self._directory, _MANIFEST_NAME)
        if os.path.exists(manifest_path):
            os.unlink(manifest_path)  # the parts below are about to be replaced
        segment_records = []
        part_index, part_file, part_size = -1, None, _PART_BYTES
        total = 0
        try:
            for tensor, start, size in segments:
                if part_size >= _PART_BYTES:
                    if part_file is not None:
                        # Written pages count against the container until they
                        # reach the disk; flush part by part.
                        os.fsync(part_file.fileno())
                        part_file.close()
                    part_index += 1
                    part_size = 0
                    part_file = open(
                        os.path.join(self._directory, f"data-{part_index:05d}.bin"),
                        "wb",
                    )
                pad = (-part_size) % _SEGMENT_ALIGNMENT
                if pad:
                    part_file.write(b"\x00" * pad)
                    part_size += pad
                segment_records.append(
                    {
                        "part": f"data-{part_index:05d}.bin",
                        "offset": part_size,
                        "size": size,
                        "device": tensor.device.type,
                    }
                )
                source = _storage_bytes(
                    tensor.untyped_storage(), tensor.device, start, size
                )
                for offset in range(0, size, _COPY_BYTES):
                    chunk = source[offset : offset + _COPY_BYTES].cpu()
                    part_file.write(memoryview(chunk.numpy()))
                part_size += size
                total += size
        finally:
            if part_file is not None:
                os.fsync(part_file.fileno())
                part_file.close()

        manifest = {
            "version": _FORMAT_VERSION,
            "segment_alignment": _SEGMENT_ALIGNMENT,
            "torch": torch.__version__,
            "slots": slots,
            "tensors": [
                {"path": path, "segment": segment, "offset": offset}
                for index, (path, _) in enumerate(tensors)
                for segment, offset in [location.get(index, (-1, 0))]
            ],
            "segments": segment_records,
        }
        if enums:
            manifest["enums"] = enums
        if shared_targets:
            manifest["shared_targets"] = shared_targets
        if helper_types:
            manifest["helper_types"] = helper_types
        with open(manifest_path + ".tmp", "w") as f:
            json.dump(manifest, f)
        os.replace(manifest_path + ".tmp", manifest_path)
        logger.info(
            "loaded state saved to %s: %d slots (%d changed by the load), "
            "%d tensors in %d segments, %.1f GB, %.1f s",
            self._directory,
            len(slots),
            sum(1 for key, after in slots.items() if before_load.get(key) != after),
            len(tensors),
            len(segments),
            total / 1e9,
            time.perf_counter() - tic,
        )

    def restore(
        self,
        model: nn.Module,
        while_uploading: Optional[Callable[[], None]] = None,
        *,
        defer_preload_release: bool = False,
    ) -> None:
        """Bring a freshly built `model` to the saved state. `while_uploading`
        runs on the calling thread while the bytes are in flight; it must not
        depend on any tensor's values."""
        tic = time.perf_counter()
        with open(os.path.join(self._directory, _MANIFEST_NAME)) as f:
            manifest = json.load(f)
        if manifest["version"] != _FORMAT_VERSION:
            raise ValueError(f"unsupported loaded state version {manifest['version']}")
        if manifest["torch"] != torch.__version__:
            raise ValueError(
                f"loaded state was saved with torch {manifest['torch']}, "
                f"this is {torch.__version__}; save it again"
            )
        saved: Dict[str, Description] = manifest["slots"]
        device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )

        current_values: Dict[str, Any] = {}
        current: Dict[str, Description] = {}
        dist_roots: Dict[Path, str] = {}
        module_paths = {id(module): path for path, module in model.named_modules()}
        for path, value in _walk(model):
            key = json.dumps(path)
            current_values[key] = value
            desc = _describe(value, module_paths)
            current[key] = desc
            if desc[0] == "object" and desc[1].startswith("sglang.srt.distributed."):
                dist_roots[path] = desc[1].rsplit(".", 1)[-1]
        current["modules"] = ["modules", sorted(module_paths.values())]

        # Backward compatibility with manifests saved before distributed
        # communicators were excluded from `_sub_slots`: ignore any saved
        # attributes/tensors nested inside a live distributed communicator.
        if dist_roots:
            saved = dict(saved)
            for key in list(saved.keys()):
                if key == "modules":
                    continue
                path = _path_from_json(json.loads(key))
                root = path[:3]
                if root in dist_roots:
                    if len(path) > 3:
                        del saved[key]
                    elif (
                        saved[key][0] in ("container", "shared")
                        and saved[key][1] == dist_roots[root]
                    ):
                        saved[key] = current[key]

        # Validate every slot change before mutating `model`, so a mismatch
        # reports the exact slots instead of failing midway through replay.
        enums = manifest.get("enums") or {}
        shared_targets = manifest.get("shared_targets") or {}
        helper_types = manifest.get("helper_types") or {}
        problems: List[str] = []
        changes: List[Tuple[str, Optional[Description], Description]] = []
        for key, after in saved.items():
            before = current.get(key)
            if before == after or after[0] == "tensor":
                continue
            if not _replayable(
                before,
                after,
                key=key,
                enums=enums,
                shared_targets=shared_targets,
                helper_types=helper_types,
            ):
                problems.append(f"{key}: saved {after}, this model has {before}")
            else:
                changes.append((key, before, after))
        if problems:
            raise RuntimeError(
                f"this model cannot be brought to the loaded state at "
                f"{self._directory}; save it again. " + "; ".join(problems[:20])
            )

        # Thaw any existing tuple that holds tensors or mutated children so
        # element writes succeed, then freeze all thawed/new tuples back after
        # tensor replay.
        pending_tuples: Dict[Path, int] = {}
        tuple_paths = {
            _path_from_json(json.loads(k)): after[2]
            for k, after in saved.items()
            if k != "modules" and after[0] == "container" and after[1] == "tuple"
        }
        if tuple_paths:
            mutated_paths = [_path_from_json(json.loads(k)) for k, _, _ in changes]
            mutated_paths.extend(
                _path_from_json(r["path"]) for r in manifest["tensors"]
            )
            for mp in mutated_paths:
                for depth in range(3, len(mp)):
                    anc = mp[:depth]
                    if anc in tuple_paths and anc not in pending_tuples:
                        pending_tuples[anc] = tuple_paths[anc]

        # Containers and plain values first, parents before what they hold.
        replayed = 0
        pending_shared: List[Tuple[str, list]] = []
        thawed_already: set[Path] = set()
        for tpath in sorted(pending_tuples, key=len):
            tkey = json.dumps(tpath)
            tbefore = current.get(tkey)
            if tbefore is not None and tbefore[:2] == ["container", "tuple"]:
                existing = list(_get_slot(model, tpath))
                target_len = pending_tuples[tpath]
                if len(existing) < target_len:
                    existing.extend([None] * (target_len - len(existing)))
                elif len(existing) > target_len:
                    existing = existing[:target_len]
                _set_slot(model, tpath, existing)
                thawed_already.add(tpath)

        for key, before, after in changes:
            path = _path_from_json(json.loads(key))
            if after[0] == "value":
                _set_slot(
                    model,
                    path,
                    _decode_value(after[1], enums),
                )
            elif after[0] == "shared":
                pending_shared.append((key, shared_targets[key]))
                continue
            elif after[0] == "container":
                if after[1] == "tuple":
                    pending_tuples[path] = after[2]
                    if path not in thawed_already:
                        _set_slot(model, path, [None] * after[2])
                        thawed_already.add(path)
                elif before is None or before[:2] != after[:2]:
                    if after[1] == "dict":
                        new_obj: Any = {}
                    elif after[1] == "list":
                        new_obj = []
                    else:
                        new_obj = object.__new__(
                            _resolve_helper_type(helper_types[after[1]])
                        )
                    _set_slot(model, path, new_obj)
            replayed += 1

        # Tensors, segment by segment: one device range per segment, and every
        # tensor of the segment a view of it.
        by_segment: Dict[int, List[dict]] = {}
        for record in manifest["tensors"]:
            if dist_roots and _path_from_json(record["path"])[:3] in dist_roots:
                continue
            by_segment.setdefault(record["segment"], []).append(record)

        from sglang.srt.utils.foundry_adapter import get_foundry_adapter

        jobs: Dict[str, List[Tuple[int, torch.Tensor]]] = {}
        host_reads: List[Tuple[str, int, torch.Tensor]] = []
        created = 0

        for segment_index, records in by_segment.items():
            segment = (
                manifest["segments"][segment_index] if segment_index >= 0 else None
            )
            anchor = None  # (storage, byte position of the segment's start in it)
            if segment is not None:
                segment_device = (
                    device if segment["device"] == "cuda" else torch.device("cpu")
                )
                lead = min(record["offset"] for record in records)
                for record in records:
                    key = json.dumps(record["path"])
                    tensor = current_values.get(key)
                    if current.get(key) != saved[key] or record["offset"] != lead:
                        continue
                    start, stop = _byte_range(tensor)
                    if stop - start == segment["size"] - lead and start >= lead:
                        # Already there with the right layout: fill it in place.
                        anchor = (tensor.untyped_storage(), start - lead)
                        break
                if anchor is None:
                    block = torch.empty(
                        segment["size"], dtype=torch.uint8, device=segment_device
                    )
                    anchor = (block.untyped_storage(), 0)
                target = _storage_bytes(
                    anchor[0],
                    segment_device,
                    anchor[1] + lead,
                    segment["size"] - lead,
                )
                part = os.path.join(self._directory, segment["part"])
                if segment["device"] == "cuda":
                    jobs.setdefault(part, []).append((segment["offset"] + lead, target))
                else:
                    host_reads.append((part, segment["offset"] + lead, target))
            for record in records:
                key = json.dumps(record["path"])
                (
                    _,
                    dtype_name,
                    shape,
                    device_type,
                    stride,
                    is_parameter,
                    requires_grad,
                ) = saved[key]
                dtype = _DTYPES[dtype_name]
                tensor_device = device if device_type == "cuda" else torch.device("cpu")
                tensor = current_values.get(key)
                if segment is None:
                    if current.get(key) == saved[key]:
                        continue
                    view = torch.empty(shape, dtype=dtype, device=tensor_device)
                else:
                    position = anchor[1] + record["offset"]
                    if (
                        current.get(key) == saved[key]
                        and tensor.untyped_storage().data_ptr() == anchor[0].data_ptr()
                        and tensor.storage_offset() * tensor.element_size() == position
                    ):
                        continue
                    view = torch.empty(0, dtype=dtype, device=tensor_device).set_(
                        anchor[0], position // dtype.itemsize, shape, stride
                    )
                if is_parameter:
                    view = nn.Parameter(view, requires_grad=requires_grad)
                _set_slot(model, _path_from_json(record["path"]), view)
                created += 1

        # What the load removed.
        removed = 0
        extra = [
            f"{key}: {current[key]}"
            for key in current.keys() - saved.keys()
            if current[key][0] not in ("tensor", "value", "container")
        ]
        if extra:
            raise RuntimeError(
                f"this model has {len(extra)} things the loaded state at "
                f"{self._directory} was saved without; save it again. "
                + "; ".join(extra[:20])
            )
        for key in current.keys() - saved.keys():
            path = _path_from_json(json.loads(key))
            if len(path) == 3 and any(
                json.dumps((path[0], place, path[2])) in saved
                for place in ("_parameters", "_buffers", "attr")
            ):
                continue  # moved between parameters, buffers and attributes
            try:
                _delete_slot(model, path)
            except (KeyError, IndexError, TypeError, AttributeError):
                continue  # went with a replaced parent
            removed += 1

        # Freeze thawed/newly-created tuples innermost-first, then bind shared
        # references so they point at the final containers/tuples/helpers.
        for tpath in sorted(pending_tuples, key=len, reverse=True):
            _set_slot(model, tpath, tuple(_get_slot(model, tpath)))
        for key, target_raw in pending_shared:
            target_obj = _get_slot(model, _path_from_json(target_raw))
            _set_slot(model, _path_from_json(json.loads(key)), target_obj)
            replayed += 1

        replay_done = time.perf_counter()

        def _do_host_and_verify() -> None:
            for part, file_offset, target in host_reads:
                view = memoryview(target.numpy())
                with open(part, "rb", buffering=0) as f:
                    f.seek(file_offset)
                    done = 0
                    while done < len(view):
                        done += f.readinto(view[done:])
            # The check needs no tensor values either.
            restored = self.describe(model)
            mismatches = [
                f"{key}: saved {saved.get(key)}, restored {now}"
                for key, now in restored.items()
                if saved.get(key) != now
            ]
            mismatches.extend(
                f"{key}: missing after the restore"
                for key in saved.keys() - restored.keys()
            )
            if mismatches:
                raise RuntimeError(
                    f"restoring the loaded state at {self._directory} left "
                    f"{len(mismatches)} differences; save it again. "
                    + "; ".join(mismatches[:20])
                )
            if while_uploading is not None:
                while_uploading()

        pending = start_file_range_uploads(
            list(jobs.items()), device=device, num_threads=self._num_threads
        )
        overlapped = replay_done
        try:
            _do_host_and_verify()
            overlapped = time.perf_counter()
        finally:
            pending.wait()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info(
            "loaded state restored from %s: %d values and containers replayed, "
            "%d tensors created, %d slots removed in %.2f s; %.1f GB uploaded "
            "in %.2f s (other work beside it took %.2f s)",
            self._directory,
            replayed,
            created,
            removed,
            replay_done - tic,
            sum(segment["size"] for segment in manifest["segments"]) / 1e9,
            pending.finished_at - replay_done,
            overlapped - replay_done,
        )
