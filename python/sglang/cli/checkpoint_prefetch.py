"""Start reading a checkpoint into the OS page cache before the server imports.

`--weight-loader-prefetch-checkpoints` otherwise starts in the model loader,
after the launcher and the worker have both finished importing; started from
the CLI, the reads run beside those imports instead of after them.
"""

import glob
import os
import subprocess
import sys
from typing import List, Optional

from sglang.srt.environ import envs

_PREFETCH_FLAG = "--weight-loader-prefetch-checkpoints"

# Measured on Modal B200/B300 network volumes: one process tops out near
# 3.5 GB/s whatever its thread count, eight reach the volume's bandwidth.
_NUM_PROCESSES = 8
_THREADS_PER_PROCESS = 4

# Runs with -I -S: no site-packages, so it starts in milliseconds and does not
# compete with the server's imports for the import lock or the bytecode cache.
_READER_SOURCE = """
import sys, threading
def read(paths):
    buffer = bytearray(16 << 20)
    for path in paths:
        with open(path, "rb", buffering=0) as f:
            while f.readinto(buffer):
                pass
threads = int(sys.argv[1])
workers = [threading.Thread(target=read, args=(sys.argv[2:][i::threads],)) for i in range(threads)]
for w in workers: w.start()
for w in workers: w.join()
"""

_readers: List[subprocess.Popen] = []


def _argument_value(argv: List[str], names: tuple) -> Optional[str]:
    for i, arg in enumerate(argv):
        if arg in names and i + 1 < len(argv):
            return argv[i + 1]
        for name in names:
            if arg.startswith(name + "="):
                return arg.split("=", 1)[1]
    return None


def _local_checkpoint_dir(model_path: str, revision: Optional[str]) -> Optional[str]:
    """A local directory, or the snapshot of a repo id already in the HF cache."""
    if os.path.isdir(model_path):
        return model_path
    hub_cache = os.environ.get("HF_HUB_CACHE") or os.path.join(
        os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub"
    )
    repo_dir = os.path.join(hub_cache, "models--" + model_path.replace("/", "--"))
    ref_path = os.path.join(repo_dir, "refs", revision or "main")
    if os.path.isfile(ref_path):
        with open(ref_path) as f:
            revision = f.read().strip()
    snapshot = os.path.join(repo_dir, "snapshots", revision or "")
    return snapshot if revision and os.path.isdir(snapshot) else None


def _graph_archive_files(argv: List[str]) -> List[str]:
    if _argument_value(argv, ("--cuda-graph-persistence",)) != "load":
        return []
    config = _argument_value(argv, ("--cuda-graph-persistence-config",))
    root = "foundry_archive"
    if config is not None:
        import tomllib

        with open(config, "rb") as f:
            root = tomllib.load(f).get("workspace_root", root)
    return sorted(
        path
        for path in glob.glob(os.path.join(root, "**", "*"), recursive=True)
        if os.path.isfile(path)
    )


def _presharded_files(argv: List[str]) -> List[str]:
    """The files a `--load-format presharded` launch reloads in place of the
    raw checkpoint, if any.

    Only a dump under an explicit `presharded_path` is found here: the config
    subfolder name needs the resolved arguments, so every finished dump under
    that root is read.
    """
    extra_config = _argument_value(argv, ("--model-loader-extra-config",))
    if extra_config is None:
        return []
    import json

    try:
        extra_config = json.loads(extra_config)
    except json.JSONDecodeError:
        return []
    if not isinstance(extra_config, dict):
        return []
    if _argument_value(argv, ("--load-format",)) != "presharded":
        return []
    root = extra_config.get("presharded_path")
    if root is None:
        return []
    return sorted(
        path
        for ready in glob.glob(os.path.join(root, "*", "READY"))
        for path in glob.glob(os.path.join(os.path.dirname(ready), "*.safetensor"))
    )


def start_checkpoint_prefetch(argv: List[str]) -> None:
    """Spawn page-cache readers for the checkpoint `sglang serve` is about to load."""
    if _PREFETCH_FLAG not in argv:
        return
    model_path = _argument_value(argv, ("--model-path", "--model"))
    if model_path is None and argv and not argv[0].startswith("-"):
        model_path = argv[0]
    if model_path is None:
        return
    checkpoint_dir = _local_checkpoint_dir(
        model_path, _argument_value(argv, ("--revision",))
    )
    if checkpoint_dir is None:
        return
    files = _presharded_files(argv) or sorted(
        glob.glob(os.path.join(checkpoint_dir, "*.safetensors"))
    )
    if not files:
        return
    # A CUDA-graph archive is read right after the weights; read it first, it is small.
    files = _graph_archive_files(argv) + files
    if not files:
        return
    for i in range(_NUM_PROCESSES):
        shard = files[i::_NUM_PROCESSES]
        if shard:
            _readers.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-I",
                        "-S",
                        "-c",
                        _READER_SOURCE,
                        str(_THREADS_PER_PROCESS),
                        *shard,
                    ]
                )
            )
    # The loader's own prefetch of the same files would only read them twice.
    envs.SGLANG_CHECKPOINT_PREFETCH_STARTED.set(True)
