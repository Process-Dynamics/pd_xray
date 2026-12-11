"""Read HDF5 files in a separate process, so that a crash in the HDF5 library (or a compression filter) on a damaged or
unusual file becomes an error instead of killing the server.

Used for everything that first touches a file: listing its contents, inspecting it, detecting a tomography layout,
and a test open (structure + first frame) before the server opens it itself. Files on a connection are read by the
child through a pipe: the server reads the bytes the child asks for from its own open file.
"""

import faulthandler
import logging
import multiprocessing
import signal
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import asdict, replace
from multiprocessing.connection import Connection, wait
from multiprocessing.context import ForkServerContext, SpawnContext
from pathlib import Path
from typing import Any, BinaryIO, TypeVar

import numpy as np
from numpy.typing import NDArray

from pd_xray.core import CHANNEL, PdXrayError, X, Y
from pd_xray.io import open_dataset
from pd_xray.io.formats import FileStore
from pd_xray.io.hdf5 import hdf5_tree, inspect_hdf5
from pd_xray.server.datasets import jsonable
from pd_xray.tomo import TomoLayout, count_projections, detect_tomo_layout, open_tomo_scan, sum_frames

logger = logging.getLogger(__name__)
T = TypeVar("T")

# forkserver: children start from a clean process with the readers already imported (fast, and safe with threads).
_CONTEXT: ForkServerContext | SpawnContext = (
    multiprocessing.get_context("forkserver")
    if "forkserver" in multiprocessing.get_all_start_methods()
    else multiprocessing.get_context("spawn")
)


class HDF5CrashError(PdXrayError):
    """Raised when reading a file crashed the process reading it (e.g. a segmentation fault in the HDF5 library)."""


def preload() -> None:
    """Import the readers once in the forkserver, so each child starts in milliseconds. Call before first use."""
    if _CONTEXT.get_start_method() == "forkserver":
        _CONTEXT.set_forkserver_preload([__name__])


class _PipeFile:
    """Read-only, seekable file whose bytes come from the parent process (see `run_isolated`)."""

    def __init__(self, conn: Connection, path: str) -> None:
        self._conn = conn
        self._path = path
        self._pos = 0
        self._size: int = self._ask(0, -1)  # opens it in the parent; raises e.g. FileNotFoundError

    def _ask(self, offset: int, length: int) -> Any:
        self._conn.send((self._path, offset, length))
        status, value = self._conn.recv()
        if status == "error":
            raise value
        return value

    def seek(self, offset: int, whence: int = 0) -> int:
        self._pos = offset if whence == 0 else self._pos + offset if whence == 1 else self._size + offset
        return self._pos

    def tell(self) -> int:
        return self._pos

    def read(self, size: int = -1) -> bytes:
        size = self._size - self._pos if size < 0 else min(size, max(0, self._size - self._pos))
        if size == 0:
            return b""
        data: bytes = self._ask(self._pos, size)
        self._pos += len(data)
        return data

    def readinto(self, buffer: Any) -> int:
        view = memoryview(buffer).cast("B")
        data = self.read(len(view))
        view[: len(data)] = data
        return len(data)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def close(self) -> None:
        pass

    def __enter__(self) -> "_PipeFile":
        return self

    def __exit__(self, *_: object) -> None:
        pass


class _PipeStore:
    """The parent's storage, as a `FileStore` that only reads files."""

    def __init__(self, conn: Connection) -> None:
        self._conn = conn

    def open(self, path: str) -> BinaryIO:
        return _PipeFile(self._conn, path)  # type: ignore[return-value]

    def stat(self, path: str) -> Any:
        raise NotImplementedError

    def list(self, path: str) -> Sequence[Any]:
        raise NotImplementedError


def _serve(request: tuple[str, int, int], storage: FileStore, files: dict[str, BinaryIO], stack: ExitStack) -> Any:
    """Answer a child's read: (path, offset, length); length -1 opens the file and answers its size."""
    path, offset, length = request
    try:
        if path not in files:
            files[path] = stack.enter_context(storage.open(path))
        handle = files[path]
        if length < 0:
            return ("ok", handle.seek(0, 2))
        handle.seek(offset)
        return ("ok", handle.read(length))
    except Exception as error:
        return ("error", error)


def _child(func: Callable[..., Any], path: Path, args: tuple[Any, ...], results: Connection, data: Any) -> None:
    faulthandler.enable()  # a crash prints the Python stack (which entry was being read) to the server's terminal
    try:
        storage = None if data is None else _PipeStore(data)
        outcome: tuple[str, Any] = ("ok", func(path, storage, *args))
    except BaseException as error:
        outcome = ("error", error)
    try:
        results.send(outcome)
    except Exception:  # result or exception can't be pickled
        what = outcome[1] if outcome[0] == "error" else "Result could not be sent"
        results.send(("error", PdXrayError(f"{type(what).__name__}: {what}")))


def run_isolated(
    func: Callable[..., T], path: Path, storage: FileStore | None, *args: Any, label: str | None = None
) -> T:
    """`func(path, storage, *args)` in a child process; its result (must be picklable) or its exception.

    `func` must be a module-level function. `label` names what was read in errors (default: the file's name). On a
    connection, the child reads files through a pipe from this process's storage.

    Raises:
        HDF5CrashError: If the child died without answering (segmentation fault, abort, killed).
        PdXrayError: For the child's other errors ("Could not read …"), except PdXrayError and missing-file,
            permission and is-a-folder errors, which are raised as they are.
    """
    with ExitStack() as stack:
        receive, send = _CONTEXT.Pipe(duplex=False)
        stack.callback(receive.close)
        files: dict[str, BinaryIO] = {}  # opened in this process for the child
        parent_data = child_data = None
        if storage is not None:
            parent_data, child_data = _CONTEXT.Pipe()
            stack.callback(parent_data.close)
        process = _CONTEXT.Process(target=_child, args=(func, path, args, send, child_data), daemon=True)
        process.start()
        stack.callback(_stop, process)
        send.close()
        if child_data is not None:
            child_data.close()
        while True:
            ready = wait([receive, process.sentinel, *([parent_data] if parent_data else [])])
            if receive in ready or receive.poll():
                try:
                    status, value = receive.recv()
                except EOFError:
                    break
                if status == "error":
                    if isinstance(value, (PdXrayError, FileNotFoundError, PermissionError, IsADirectoryError)):
                        raise value
                    message = f"Could not read {label or Path(path).name}: {type(value).__name__}: {value}"
                    raise PdXrayError(message) from value  # HDF5 errors on damaged files, as a readable message
                return value  # type: ignore[no-any-return]
            if parent_data is not None and storage is not None and parent_data in ready:
                try:
                    request = parent_data.recv()
                except EOFError:
                    parent_data = None  # child gone: wait for its exit
                    continue
                parent_data.send(_serve(request, storage, files, stack))
                continue
            if process.sentinel in ready:
                break
        process.join()
        code = process.exitcode or 0
        reason = signal.Signals(-code).name if code < 0 and -code in signal.valid_signals() else f"exit code {code}"
        reason = {"SIGSEGV": "segmentation fault", "SIGABRT": "abort", "SIGBUS": "bus error"}.get(reason, reason)
        logger.error("Reading %s crashed the reading process (%s); the server keeps running.", path, reason)
        raise HDF5CrashError(
            f"Reading {label or Path(path).name} crashed the HDF5 library ({reason}). The server is still running. "
            "The file may be damaged, still being written, or use a feature this HDF5 version can't read. The "
            "server's terminal shows where it crashed."
        )


def _stop(process: Any) -> None:
    if process.is_alive():
        process.kill()
    process.join()


# Functions run in the child. They return plain, picklable values.


def hdf5_contents(path: Path, storage: FileStore | None) -> list[dict[str, Any]]:
    """Every entry of the file, JSON-ready (see `pd_xray.io.hdf5.hdf5_tree`)."""
    return [jsonable(asdict(node)) for node in hdf5_tree(path, storage)]


def hdf5_datasets(path: Path, storage: FileStore | None) -> list[dict[str, Any]]:
    """The file's datasets as /api/inspect lists them."""
    return [
        {
            "name": d.name,
            "shape": list(d.shape),
            "dtype": d.dtype,
            "chunks": d.chunks,
            "compression": d.compression,
            "is_image": d.is_image,
            "attrs": jsonable(d.attrs),
            "warnings": list(d.warnings),
        }
        for d in inspect_hdf5(path, storage)
    ]


def tomo_layout(path: Path, storage: FileStore | None) -> TomoLayout | None:
    """The tomography layout detected in the file, or None."""
    return detect_tomo_layout(path, storage)


def probe_dataset(path: Path, storage: FileStore | None, axes: Sequence[str] | None, options: dict[str, Any]) -> None:
    """Open the file as the server will, and read its first frame."""
    with open_dataset(path, axes, storage, **options) as dataset:
        first = tuple(0 for axis in dataset.axes if axis not in (Y, X, CHANNEL))
        _ = dataset[first or slice(None)]


def tomo_counts(
    path: Path, storage: FileStore | None, files: Sequence[Path], layout: TomoLayout | None
) -> tuple[TomoLayout, list[int], list[int], str]:
    """`pd_xray.tomo.count_projections`, JSON-ready: (layout, counts, frame shape, dtype)."""
    found, counts, frame, dtype = count_projections(files, layout, storage)
    return found, counts, list(frame), str(dtype)


def frame_sum(
    path: Path, storage: FileStore | None, dataset: str, frame: Sequence[int]
) -> tuple[NDArray[np.float64], int]:
    """`pd_xray.tomo.sum_frames`: sum and count of a reference file's frames."""
    return sum_frames(path, dataset, frame, storage)


def probe_tomo(path: Path, storage: FileStore | None, layout: TomoLayout | None) -> None:
    """Open the scan as the server will, and read its first projection, dark and flat."""
    if layout is not None and layout.angles_file is not None:  # the series reads the angles file itself
        layout = replace(layout, angles=None, angles_file=None)
    with open_tomo_scan(path, layout, storage) as scan:
        for part in (scan.projections, scan.darks, scan.flats):
            if part is not None and part.shape[0]:
                _ = part[0]
