"""Parallel pinned-buffer file-range uploader for LoadedState restore."""

import concurrent.futures
import os
import threading
import time
from typing import List, Optional, Tuple

import torch


def _release_pinned(buffers: list) -> None:
    """Give pinned staging buffers back to the system. Freed pinned memory
    otherwise stays in torch's host allocator, which the system counts as used
    for as long as the process lives."""
    buffers.clear()
    torch.accelerator.empty_host_cache()


# Large enough to saturate PCIe Gen5 H2D DMA and keep GIL acquisitions rare.
_RANGE_CHUNK_BYTES = 128 << 20
_MIN_RANGE_CHUNK_BYTES = 1 << 20


def _range_chunk_bytes(total_bytes: int, num_threads: int) -> int:
    """The staging buffer size for an upload: a power of two (the pinned
    allocator rounds up to one), small enough that all buffers together do not
    exceed what is uploaded."""
    chunk = _RANGE_CHUNK_BYTES
    while chunk > _MIN_RANGE_CHUNK_BYTES and chunk * 2 * num_threads > total_bytes:
        chunk //= 2
    return chunk


class _RangeUploader:
    """Reader threads that copy byte ranges of files into device tensors.

    Each thread has its own CUDA stream and two pinned buffers: it reads the
    next chunk while the previous chunk's copy is still running, and no copy
    queues behind another thread's or behind work on the default stream.
    """

    def __init__(self, *, device: torch.device, num_threads: int, chunk_bytes: int):
        self._device = device
        self._chunk_bytes = chunk_bytes
        self._local = threading.local()
        # every thread's staging buffers and cached fds, to release them together
        self._staging: List[torch.Tensor] = []
        self._fds: List[int] = []
        self._fd_lock = threading.Lock()
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=num_threads, thread_name_prefix="pinned-upload"
        )

    def close_fds(self) -> None:
        with self._fd_lock:
            fds = list(self._fds)
            self._fds.clear()
        for fd in fds:
            try:
                os.close(fd)
            except OSError:
                pass

    def close(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=True)
        self._local = threading.local()
        self.close_fds()
        _release_pinned(self._staging)

    def submit(
        self, path: str, file_offset: int, size: int, pieces: List[tuple]
    ) -> concurrent.futures.Future:
        return self._executor.submit(self._upload, path, file_offset, size, pieces)

    def _upload(
        self, path: str, file_offset: int, size: int, pieces: List[tuple]
    ) -> torch.cuda.Event:
        state = getattr(self._local, "state", None)
        if state is None:
            if self._device.type == "cuda":
                torch.cuda.set_device(self._device)
            state = self._local.state = [
                torch.cuda.Stream(device=self._device),
                [
                    torch.empty(self._chunk_bytes, dtype=torch.uint8, pin_memory=True)
                    for _ in range(2)
                ],
                [None, None],
                0,
                {},
            ]
            self._staging.extend(state[1])
        stream, staging, copied, turn, fds = state
        state[3] = turn ^ 1
        if copied[turn] is not None:
            # This buffer's previous copy must finish before it is overwritten.
            copied[turn].synchronize()
        buffer = staging[turn]
        view = memoryview(buffer.numpy())[:size]
        fd = fds.get(path)
        if fd is None:
            fd = os.open(path, os.O_RDONLY)
            fds[path] = fd
            with self._fd_lock:
                self._fds.append(fd)
        done = 0
        while done < size:
            read = os.preadv(fd, [view[done:]], file_offset + done)
            if read == 0:
                raise EOFError(f"{path} ended {size - done} bytes early")
            done += read
        with torch.cuda.stream(stream):
            for target, start, length in pieces:
                target.copy_(buffer[start : start + length], non_blocking=True)
            event = torch.cuda.Event()
            event.record(stream)
        copied[turn] = event
        return event


def plan_range_reads(
    ranges: List[Tuple[int, int]], chunk_bytes: int
) -> List[Tuple[int, int, List[Tuple[int, int, int, int]]]]:
    """Group `(file_offset, size)` ranges into reads of adjacent bytes, each at
    most `chunk_bytes` long.

    A read is `(file_offset, size, pieces)`; a piece `(range_index,
    offset_in_range, offset_in_read, length)` says which bytes of the read
    belong to which range.
    """
    reads = []
    read_start, read_end, pieces = 0, 0, []
    for index in sorted(range(len(ranges)), key=lambda i: ranges[i][0]):
        file_offset, total = ranges[index]
        done = 0
        while done < total:
            position = file_offset + done
            if pieces and (
                position != read_end or read_end - read_start == chunk_bytes
            ):
                reads.append((read_start, read_end - read_start, pieces))
                pieces = []
            if not pieces:
                read_start = read_end = position
            length = min(total - done, chunk_bytes - (read_end - read_start))
            pieces.append((index, done, position - read_start, length))
            read_end += length
            done += length
    if pieces:
        reads.append((read_start, read_end - read_start, pieces))
    return reads


class _PendingUploads:
    """Uploads in flight; `wait` returns once every byte is on the device."""

    def __init__(self, uploader: Optional[_RangeUploader], futures: list):
        self._uploader = uploader
        self._error: Optional[BaseException] = None
        # When the last byte reached the device, for whoever times the upload.
        self.finished_at: Optional[float] = None
        self._watcher = threading.Thread(
            target=self._watch, args=(futures,), name="pinned-upload-wait", daemon=True
        )
        self._watcher.start()

    @property
    def is_done(self) -> bool:
        return self.finished_at is not None

    def _watch(self, futures: list) -> None:
        try:
            for future in futures:
                future.result().synchronize()
        except BaseException as error:
            self._error = error
        finally:
            self.finished_at = time.perf_counter()
            if self._uploader is not None:
                # Release only file descriptors from the watcher thread;
                # freeing pinned host memory (`empty_host_cache`) happens on
                # the main thread inside `wait()` so background threads never
                # contend on CUDA host-memory locks while the main thread runs
                # NCCL, KV pool init, or Foundry graph restore.
                self._uploader.close_fds()

    def wait(self) -> None:
        self._watcher.join()
        uploader = self._uploader
        if uploader is not None:
            self._uploader = None
            uploader.close()
        if self._error is not None:
            raise self._error


def start_file_range_uploads(
    jobs: List[Tuple[str, List[Tuple[int, torch.Tensor]]]],
    *,
    device: torch.device,
    num_threads: int,
) -> _PendingUploads:
    """Start filling device tensors from file bytes: `jobs` lists, per file,
    the file offset each flat uint8 device tensor starts at."""
    total_bytes = sum(target.numel() for _, ranges in jobs for _, target in ranges)
    if total_bytes == 0:
        return _PendingUploads(None, [])
    chunk_bytes = _range_chunk_bytes(total_bytes, num_threads)
    uploader = _RangeUploader(
        device=device, num_threads=num_threads, chunk_bytes=chunk_bytes
    )
    futures = []
    for path, ranges in jobs:
        reads = plan_range_reads(
            [(offset, target.numel()) for offset, target in ranges],
            chunk_bytes,
        )
        for file_offset, size, pieces in reads:
            targets = [
                (ranges[index][1][start : start + length], position, length)
                for index, start, position, length in pieces
            ]
            futures.append(uploader.submit(path, file_offset, size, targets))
    return _PendingUploads(uploader, futures)
