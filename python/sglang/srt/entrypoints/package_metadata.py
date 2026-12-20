# SPDX-License-Identifier: Apache-2.0
"""Faster installed-package metadata for the libraries a server process imports.

transformers (and diffusers) probe which packages are installed while they import:
``importlib.metadata.packages_distributions()`` reads every distribution's RECORD
and stats each file it lists, and every ``version()`` call reads a METADATA file.
On a sandboxed or lazily materialized filesystem each of those is a slow call,
and the probe costs every process that imports transformers seconds of startup.

``speed_up_package_metadata()`` answers both from one pass, cached for the
process, whose installed packages do not change. It also reads the metadata
files on background threads, overlapping the CPU-bound torch import.

Standard library only: it runs before anything else in a process.
"""

from __future__ import annotations

import collections
import csv
import functools
import importlib.metadata as metadata
import inspect
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

_METADATA_FILES = ("METADATA", "RECORD", "top_level.txt", "entry_points.txt")
# Arbitrary; the files are small, so reads are bound by per-file latency.
_PREFETCH_THREADS = 32


def _importable_top_levels(dist, paths) -> list[str]:
    """The top-level names installed files make importable, as importlib infers them.

    importlib stats every listed file and skips the missing ones; one check per
    top-level entry gives the same names for a fraction of the stats.
    """
    entries: dict[str, str] = {}
    for path in paths:
        parts = path.split("/")
        name = parts[0] if len(parts) > 1 else inspect.getmodulename(path) or path
        if "." not in name:
            entries.setdefault(name, parts[0])
    return [
        name
        for name, entry in entries.items()
        if os.path.exists(dist.locate_file(entry))
    ]


def _packages_distributions() -> dict[str, list[str]]:
    """``importlib.metadata.packages_distributions()`` without a stat per file.

    Existence is checked per top-level entry rather than per file, so a package
    directory whose listed files were all deleted still maps its name.
    """
    mapping: dict[str, list[str]] = collections.defaultdict(list)
    for dist in metadata.distributions():
        names = (dist.read_text("top_level.txt") or "").split()
        if not names:
            record = dist.read_text("RECORD")
            if record is not None:
                paths = [row[0] for row in csv.reader(record.splitlines()) if row]
            else:  # egg-info installs list their files elsewhere
                paths = [str(path) for path in dist.files or ()]
            names = _importable_top_levels(dist, paths)
        for name in dict.fromkeys(names):
            mapping[name].append(dist.metadata["Name"])
    return dict(mapping)


def _metadata_files() -> list[str]:
    files = []
    for entry in sys.path:
        try:
            names = os.listdir(entry or ".")
        except OSError:
            continue
        for name in names:
            if name.endswith((".dist-info", ".egg-info")):
                files.extend(os.path.join(entry, name, f) for f in _METADATA_FILES)
    return files


def _read(path: str) -> None:
    try:
        with open(path, "rb") as f:
            f.read()
    except OSError:
        pass


def _prefetch_metadata_files() -> None:
    with ThreadPoolExecutor(_PREFETCH_THREADS) as pool:
        list(pool.map(_read, _metadata_files()))


_installed = False


def speed_up_package_metadata() -> None:
    """Cache package-metadata lookups for this process and warm their files."""
    global _installed
    if _installed:
        return
    _installed = True
    threading.Thread(
        target=_prefetch_metadata_files, name="prefetch-package-metadata", daemon=True
    ).start()
    metadata.packages_distributions = functools.cache(_packages_distributions)
    metadata.version = functools.cache(metadata.version)
    metadata.metadata = functools.cache(metadata.metadata)
