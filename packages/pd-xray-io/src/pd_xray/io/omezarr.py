"""Volumes over time as OME-Zarr (0.4, Zarr v2 format): write slab by slab, read lazily (extra `[zarr]`: numcodecs).

Layout of one store (a folder or key prefix):

    <path>/.zgroup, .zattrs        OME-Zarr "multiscales" (axes t, z, y, x in micrometres; levels 0, 1, ...)
    <path>/<level>/.zarray         (t, z, y, x) uint16, chunks (1, c, c, c), Blosc zstd
    <path>/<level>/<t>/<z>/<y>/<x> one compressed chunk per object

Labels (segmentation masks) live in the same store, as OME-Zarr "image-label" groups:

    <path>/labels/.zattrs                      {"labels": [<name>, ...]}
    <path>/labels/<name>/.zattrs               classes (colours, names, locks) and the labelled (t, z) slices
    <path>/labels/<name>/0/<t>/<z>/0/0         one xy slice: (1, 1, y, x) uint8, 0 = not labelled

Values are stored as uint16 with a fixed `scale_factor` and `add_offset` (value = raw * scale_factor + add_offset),
the same for every time step and level, so steps compare directly. Level n is level 0 averaged over 2^n voxels per
axis (for viewing). The format is written here directly (JSON + numcodecs) so that the same code runs on Python
3.10 and newer; zarr-python, napari and neuroglancer read the result.
"""

import json
import os
import posixpath
import time
from collections.abc import Callable, Hashable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from pd_xray.core import TIME, PdXrayError, X, Y, Z, import_optional
from pd_xray.io.dataset import Dataset
from pd_xray.io.formats import FileStore

__all__ = [
    "ChunkCache",
    "LabelClass",
    "OmeZarrLabels",
    "OmeZarrVolume",
    "OmeZarrWriter",
    "WritableStore",
    "open_labels",
    "open_omezarr",
    "write_file",
]

_RAW_MAX = 65535
_AXES = (TIME, Z, Y, X)


class WritableStore(FileStore, Protocol):
    """A `FileStore` that can also write files, e.g. a storage from `pd_xray.storage` (`Storage.upload`)."""

    def upload(self, path: str, size: int, modified: float) -> Any:
        """Start writing `path` (`size` bytes): an object with `offset`, `write`, `commit`, `close`."""
        ...


class ChunkCache(Protocol):
    """Shared cache for decoded chunks, e.g. the server's byte-bounded LRU cache."""

    def get_or_compute(self, key: Hashable, compute: Callable[[], Any]) -> Any:
        """The value for `key`, calling `compute()` once if it is missing."""
        ...


def _numcodecs() -> Any:
    return import_optional("numcodecs", "zarr", "pd-xray-io")


def write_file(storage: WritableStore | None, path: str, data: bytes) -> None:
    """Write a whole file (e.g. a preview image next to a store): through `storage`, else to the local disk.

    Readers never see a partial file (local: written under another name and renamed; storages do the same).
    """
    if storage is None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(f".{target.name}.partial")
        partial.write_bytes(data)
        partial.replace(target)
        return
    upload = storage.upload(path, len(data), time.time())
    try:
        upload.write(data[upload.offset :])  # an interrupted earlier upload of the same bytes may have started
        upload.commit()
    finally:
        upload.close()


def _read(storage: FileStore | None, path: str) -> bytes | None:
    """A whole file, or None if it doesn't exist."""
    try:
        if storage is None:
            return Path(path).read_bytes()
        with storage.open(path) as file:
            size = file.seek(0, 2)
            file.seek(0)
            return file.read(size)
    except FileNotFoundError:
        return None


def _write_json(storage: WritableStore | None, path: str, value: Any) -> None:
    write_file(storage, path, json.dumps(value).encode())


def _read_json(storage: FileStore | None, path: str) -> Any:
    """A JSON file's content, or None if it doesn't exist."""
    data = _read(storage, path)
    return None if data is None else json.loads(data)


def _level_shapes(shape: tuple[int, int, int, int], levels: int) -> list[tuple[int, int, int, int]]:
    t, z, y, x = shape
    return [(t, z >> n, y >> n, x >> n) for n in range(levels + 1)]


def _downsample(rows: NDArray[np.float32]) -> NDArray[np.float32]:
    """Mean over 2 x 2 x 2 voxels of (z, y, x) float32 rows (z even; odd y/x edges dropped)."""
    z, y, x = rows.shape
    blocks = rows[:, : y // 2 * 2, : x // 2 * 2].reshape(z // 2, 2, y // 2, 2, x // 2, 2)
    return np.asarray(blocks.mean(axis=(1, 3, 5)), np.float32)


class OmeZarrWriter:
    """Write (t, z, y, x) float volumes as quantised OME-Zarr, one time step at a time, slab by slab.

    Call `write(t, slab)` with consecutive slabs of z rows from the top (any size, e.g. 128 rows), then `finish(t)`.
    Chunks are written as soon as they are complete, `workers` at a time, so memory stays near one slab plus less
    than one chunk row per level. Each chunk is written exactly once (objects on S3 can't be partly rewritten).

    Args:
        path: The store: a local folder, or a path in `storage` (e.g. "recon/067.zarr").
        shape: (time steps, z, y, x) of level 0.
        voxel_size_um: Voxel size in micrometres (isotropic).
        value_range: (low, high) float values mapped to raw 0 and 65535; values outside are clipped (counted in
            `clipped`). Keep it the same for a whole series.
        storage: Write through this storage instead of the local disk.
        levels: Extra resolution levels (each half the size of the previous).
        chunk: Chunk edge length in voxels.
        clevel: Blosc zstd compression level.
        workers: Chunks compressed and written in parallel.
        overwrite: Write over an existing store (its chunks are replaced as they are written).
        resume: Continue an existing store of the same shape, levels, chunks and value range: its finished time steps
            (`done`, `steps`) are kept, the others are written again. Without a store, a new one is created.
        attributes: Extra JSON-friendly metadata, stored under "pd_xray" in the group's `.zattrs`.

    Raises:
        PdXrayError: If the store exists (without `overwrite` or `resume`), doesn't match (`resume`) or the arguments
            don't fit.
        MissingDependencyError: If numcodecs is not installed.
    """

    def __init__(
        self,
        path: str | Path,
        shape: Sequence[int],
        voxel_size_um: float,
        value_range: tuple[float, float],
        *,
        storage: WritableStore | None = None,
        levels: int = 3,
        chunk: int = 128,
        clevel: int = 5,
        workers: int = 8,
        overwrite: bool = False,
        resume: bool = False,
        attributes: dict[str, Any] | None = None,
    ) -> None:
        numcodecs = _numcodecs()
        if len(shape) != 4 or min(shape) < 1:
            raise PdXrayError(f"shape must be (time, z, y, x) with positive sizes, got {tuple(shape)}.")
        low, high = map(float, value_range)
        if not high > low:
            raise PdXrayError(f"value_range must be (low, high) with high > low, got {value_range}.")
        self.path, self._storage, self.chunk = str(path).rstrip("/"), storage, chunk
        self.shapes = _level_shapes((shape[0], shape[1], shape[2], shape[3]), levels)
        if min(self.shapes[-1][1:]) < 1:
            raise PdXrayError(f"{levels} levels halve {tuple(shape[1:])} to nothing; use fewer levels.")
        existing = _read(storage, f"{self.path}/.zattrs")
        if existing is not None and not (overwrite or resume):
            raise PdXrayError(f"{self.path} already holds a store; choose another path or pass overwrite=True.")
        self.scale_factor = (high - low) / _RAW_MAX
        self.add_offset = low
        self.clipped = 0
        self.done: list[int] = []
        self.steps: dict[str, Any] = {}  # per finished time step: the `info` given to `finish`
        resuming = existing is not None and resume and not overwrite
        if resuming:
            self._check_resumable(json.loads(existing or b"{}"), chunk)
        self._codec = numcodecs.Blosc(cname="zstd", clevel=clevel, shuffle=numcodecs.Blosc.SHUFFLE)
        self._pool = ThreadPoolExecutor(workers, thread_name_prefix="omezarr")
        self._attributes = dict(attributes or {})
        self._voxel = float(voxel_size_um)
        self._reset()
        array = {
            "zarr_format": 2,
            "chunks": [1, chunk, chunk, chunk],
            "dtype": "<u2",
            "compressor": self._codec.get_config(),
            "fill_value": 0,
            "order": "C",
            "filters": None,
            "dimension_separator": "/",
        }
        scaling = {"scale_factor": self.scale_factor, "add_offset": self.add_offset, "units": "1/pixel"}
        for level, level_shape in enumerate([] if resuming else self.shapes):
            write_file(
                storage, f"{self.path}/{level}/.zarray", json.dumps({**array, "shape": list(level_shape)}).encode()
            )
            write_file(storage, f"{self.path}/{level}/.zattrs", json.dumps(scaling).encode())
        write_file(storage, f"{self.path}/.zgroup", json.dumps({"zarr_format": 2}).encode())
        self._write_group_attributes()

    def _check_resumable(self, group: dict[str, Any], chunk: int) -> None:
        """Take over the finished time steps of an existing store, if it was written with the same settings."""
        extra = group.get("pd_xray", {})
        levels = [_read(self._storage, f"{self.path}/{level}/.zarray") for level in range(len(self.shapes) + 1)]
        arrays = [json.loads(a) for a in levels if a is not None]
        same = (
            len(arrays) == len(self.shapes)
            and all(a["shape"] == list(s) for a, s in zip(arrays, self.shapes, strict=True))
            and all(a["chunks"] == [1, chunk, chunk, chunk] for a in arrays)
            and np.isclose(extra.get("scale_factor", np.nan), self.scale_factor, rtol=1e-9, atol=0)
            and np.isclose(extra.get("add_offset", np.nan), self.add_offset, rtol=1e-9, atol=1e-30)
        )  # fmt: skip
        if not same:
            raise PdXrayError(
                f"{self.path} was written with another shape, levels, chunks or value range; it can't be resumed. "
                "Write to another path, or pass overwrite=True to start again."
            )
        self.done = [int(t) for t in extra.get("time_steps_done", [])]
        self.steps = dict(extra.get("steps", {}))

    def _reset(self) -> None:
        levels = len(self.shapes)
        self._pending: list[NDArray[np.float32] | None] = [None] * levels  # rows not yet written, per level
        self._carry: list[NDArray[np.float32] | None] = [None] * levels  # odd row waiting for its pair
        self._written = [0] * levels  # rows written, per level
        self._time: int | None = None

    def _write_group_attributes(self) -> None:
        um = self._voxel
        datasets = [
            {
                "path": str(level),
                "coordinateTransformations": [
                    {"type": "scale", "scale": [1.0, um * 2**level, um * 2**level, um * 2**level]}
                ],
            }
            for level in range(len(self.shapes))
        ]
        axes = [{"name": "t", "type": "time"}] + [{"name": n, "type": "space", "unit": "micrometer"} for n in "zyx"]
        group = {
            "multiscales": [{"version": "0.4", "name": posixpath.basename(self.path), "axes": axes,
                             "datasets": datasets, "type": "mean"}],
            "pd_xray": {
                **self._attributes,
                "voxel_size_um": um,
                "scale_factor": self.scale_factor,
                "add_offset": self.add_offset,
                "time_steps_done": sorted(self.done),
                "steps": self.steps,
            },
        }  # fmt: skip
        write_file(self._storage, f"{self.path}/.zattrs", json.dumps(group).encode())

    def write(self, t: int, slab: NDArray[Any]) -> None:
        """Add the next (z, y, x) rows of time step `t` (from the top, in order).

        Raises:
            PdXrayError: If the slab doesn't fit (shape, too many rows) or another time step is unfinished.
        """
        _, nz, ny, nx = self.shapes[0]
        if self._time is None:
            if not 0 <= t < self.shapes[0][0]:
                raise PdXrayError(f"Time step {t} is outside 0 to {self.shapes[0][0] - 1}.")
            self._time = t
        elif t != self._time:
            raise PdXrayError(f"Finish time step {self._time} before writing time step {t}.")
        rows = np.asarray(slab, np.float32)
        if rows.ndim != 3 or rows.shape[1:] != (ny, nx):
            raise PdXrayError(f"Slabs must be (rows, {ny}, {nx}), got {rows.shape}.")
        received = self._written[0] + (0 if self._pending[0] is None else len(self._pending[0]))
        if received + len(rows) > nz:
            raise PdXrayError(f"Time step {t} has {nz} rows; this slab would make {received + len(rows)}.")
        futures: list[Future[None]] = []
        self._add(0, rows, futures, final=False)
        for future in futures:
            future.result()

    def finish(self, t: int, info: dict[str, Any] | None = None) -> None:
        """Write the remaining rows of time step `t` and record it as done (with `info`, JSON-friendly, under
        "steps" in the group's `.zattrs`).

        Raises:
            PdXrayError: If `t` isn't the time step being written or it is missing rows.
        """
        if self._time != t:
            raise PdXrayError(f"Time step {t} isn't being written (current: {self._time}).")
        nz = self.shapes[0][1]
        received = self._written[0] + (0 if self._pending[0] is None else len(self._pending[0]))
        if received != nz:
            raise PdXrayError(f"Time step {t} has {received} of {nz} rows; write the rest first.")
        futures: list[Future[None]] = []
        self._add(0, np.empty((0, *self.shapes[0][2:]), np.float32), futures, final=True)
        for future in futures:
            future.result()
        self.done = sorted(set(self.done) | {t})
        self.steps[str(t)] = dict(info or {})
        self._reset()
        self._write_group_attributes()

    def _add(self, level: int, rows: NDArray[np.float32], futures: list[Future[None]], final: bool) -> None:
        pending = rows if self._pending[level] is None else np.concatenate([self._pending[level], rows])
        c = self.chunk
        n_full = len(pending) // c * c
        for start in range(0, n_full, c):
            futures.extend(self._chunk_row(level, pending[start : start + c]))
        pending = pending[n_full:]
        if final and len(pending):
            futures.extend(self._chunk_row(level, pending))
            pending = pending[:0]
        self._pending[level] = pending
        if level + 1 < len(self.shapes):
            paired = rows if self._carry[level] is None else np.concatenate([self._carry[level], rows])
            even = len(paired) // 2 * 2
            self._carry[level] = paired[even:]
            target = self.shapes[level + 1]
            smaller = _downsample(paired[:even])[:, : target[2], : target[3]]
            self._add(level + 1, smaller, futures, final)

    def _chunk_row(self, level: int, rows: NDArray[np.float32]) -> list[Future[None]]:
        """Quantise one row of chunks (up to `chunk` z rows) and submit its chunks for writing."""
        t, c = self._time, self.chunk
        zc = self._written[level] // c
        self._written[level] += len(rows)
        raw = np.round((rows - self.add_offset) / self.scale_factor)
        self.clipped += int(np.count_nonzero((raw < 0) | (raw > _RAW_MAX))) if level == 0 else 0
        raw = np.clip(raw, 0, _RAW_MAX).astype(np.uint16)
        futures = []
        ny, nx = raw.shape[1:]
        for yc in range(-(-ny // c)):
            for xc in range(-(-nx // c)):
                block = np.zeros((1, c, c, c), np.uint16)
                part = raw[:, yc * c : (yc + 1) * c, xc * c : (xc + 1) * c]
                block[0, : part.shape[0], : part.shape[1], : part.shape[2]] = part
                key = f"{self.path}/{level}/{t}/{zc}/{yc}/{xc}"
                futures.append(self._pool.submit(self._put, key, block))
        return futures

    def _put(self, key: str, block: NDArray[np.uint16]) -> None:
        write_file(self._storage, key, bytes(self._codec.encode(block)))

    def close(self) -> None:
        """Stop the worker threads. Unfinished time steps stay incomplete (not in `time_steps_done`)."""
        self._pool.shutdown(wait=True)

    def __enter__(self) -> "OmeZarrWriter":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class OmeZarrVolume(Dataset):
    """One resolution level of an OME-Zarr volume store, read lazily: (time, z, y, x) uint16.

    Indexing reads only the chunks it needs, `workers` at a time. Chunks never written read as 0. Convert raw
    values with `values(raw)` (float32: raw * scale_factor + add_offset). With `cache`, decoded chunks (read-only
    uint16) are kept there, so neighbouring slices (e.g. a viewer's slider) reuse them.

    Safe to use in forked processes (e.g. PyTorch DataLoader workers): a child process starts its own reading threads.

    Attributes:
        level: The resolution level (0: full).
        voxel_size_um: Voxel size of this level.
        scale_factor, add_offset: value = raw * scale_factor + add_offset.
        time_steps_done: Time steps completely written.
        steps: Information recorded with each finished time step, by time step (as a string).
    """

    def __init__(
        self,
        path: str | Path,
        level: int = 0,
        storage: FileStore | None = None,
        workers: int = 16,
        cache: ChunkCache | None = None,
    ) -> None:
        numcodecs = _numcodecs()
        self.path, self.level, self._storage, self._cache = str(path).rstrip("/"), level, storage, cache
        self._cache_prefix = ("omezarr", getattr(storage, "url", "file://"), self.path, level)
        group = _read(storage, f"{self.path}/.zattrs")
        array = _read(storage, f"{self.path}/{level}/.zarray")
        if group is None or array is None:
            raise PdXrayError(f"No OME-Zarr volume (level {level}) at {self.path}.")
        meta, info = json.loads(array), json.loads(group)
        if meta.get("zarr_format") != 2 or meta.get("dimension_separator") != "/" or len(meta["shape"]) != 4:
            raise PdXrayError(f"{self.path}/{level} isn't a (t, z, y, x) Zarr v2 array written by pd_xray.")
        extra = info.get("pd_xray", {})
        self.scale_factor = float(extra["scale_factor"])
        self.add_offset = float(extra["add_offset"])
        self.voxel_size_um = float(extra["voxel_size_um"]) * 2**level
        self.time_steps_done: list[int] = list(extra.get("time_steps_done", []))
        self.steps: dict[str, Any] = dict(extra.get("steps", {}))
        self._chunks = tuple(meta["chunks"])
        self._codec = numcodecs.get_codec(meta["compressor"])
        self._workers = workers
        self._pool = ThreadPoolExecutor(workers, thread_name_prefix="omezarr-read")
        self._pool_pid = os.getpid()
        super().__init__(meta["shape"], np.dtype(meta["dtype"]), _AXES, {**extra, "level": level})

    def values(self, raw: NDArray[Any]) -> NDArray[np.float32]:
        """Raw uint16 -> float32 values."""
        return (np.asarray(raw, np.float32) * self.scale_factor + self.add_offset).astype(np.float32)

    def __getitem__(self, key: Any) -> NDArray[Any]:
        key = key if isinstance(key, tuple) else (key,)
        if len(key) > 4 or any(k is Ellipsis for k in key):
            raise IndexError("Index with up to 4 ints/slices (time, z, y, x).")
        key = key + (slice(None),) * (4 - len(key))
        wanted: list[range] = []
        dropped, flipped = [], []
        for k, n in zip(key, self.shape, strict=True):
            is_int = isinstance(k, (int, np.integer))
            if is_int:
                i = int(k) + n if k < 0 else int(k)
                if not 0 <= i < n:
                    raise IndexError(f"Index {k} is out of range for an axis of length {n}.")
                k = slice(i, i + 1)
            elif not isinstance(k, slice):
                raise IndexError("Only ints and slices are supported.")
            r = range(n)[k]
            dropped.append(is_int)
            flipped.append(r.step < 0)
            wanted.append(r[::-1] if r.step < 0 else r)
        out = np.zeros([len(w) for w in wanted], self.dtype)
        if out.size:
            grid = [range(w[0] // c, w[-1] // c + 1) for w, c in zip(wanted, self._chunks, strict=True)]
            pool = self._executor()
            jobs = [pool.submit(self._place, index, wanted, out) for index in np.ndindex(*map(len, grid))]
            for job in jobs:
                job.result()
        out = out[tuple(slice(None, None, -1) if f else slice(None) for f in flipped)]
        return out[tuple(0 if d else slice(None) for d in dropped)]

    def _executor(self) -> ThreadPoolExecutor:
        """The reading threads of this process. A forked child gets the pool without its threads (submitting to it
        would wait forever), so it starts a new one."""
        if self._pool_pid != os.getpid():
            self._pool = ThreadPoolExecutor(self._workers, thread_name_prefix="omezarr-read")
            self._pool_pid = os.getpid()
        return self._pool

    def _place(self, index: tuple[int, ...], wanted: list[range], out: NDArray[Any]) -> None:
        """Read one chunk (`index` counts chunks from the first wanted one) and copy its wanted elements to `out`."""
        names, target, source = [], [], []
        for i, w, c in zip(index, wanted, self._chunks, strict=True):
            ci = w[0] // c + i
            values = np.arange(w.start, w.stop, w.step)
            inside = np.flatnonzero((values >= ci * c) & (values < (ci + 1) * c))
            if not len(inside):
                return
            names.append(str(ci))
            target.append(slice(inside[0], inside[-1] + 1))
            source.append(slice(values[inside[0]] - ci * c, values[inside[-1]] - ci * c + 1, w.step))
        block = (
            self._chunk(tuple(names))
            if self._cache is None
            else self._cache.get_or_compute((*self._cache_prefix, *names), lambda: self._chunk(tuple(names)))
        )
        if block is not None:  # None: never written, fill value 0
            out[tuple(target)] = block[tuple(source)]

    def _chunk(self, names: tuple[str, ...]) -> NDArray[Any] | None:
        data = _read(self._storage, f"{self.path}/{self.level}/" + "/".join(names))
        if data is None:
            return None
        block: NDArray[Any] = np.frombuffer(self._codec.decode(data), self.dtype).reshape(self._chunks)
        return block  # read-only (a view of the decoded bytes)

    def close(self) -> None:
        self._pool.shutdown(wait=False)


def open_omezarr(
    path: str | Path, level: int = 0, storage: FileStore | None = None, cache: ChunkCache | None = None
) -> OmeZarrVolume:
    """Open one resolution level of a volume store written by `OmeZarrWriter`, lazily.

    Args:
        path: The store: a local folder, or a path in `storage`.
        level: Resolution level (0: full; n: 2^n times smaller per axis).
        storage: Read through this storage instead of the local disk.
        cache: Keep decoded chunks here (see `OmeZarrVolume`).

    Raises:
        PdXrayError: If there is no such store or level.
        MissingDependencyError: If numcodecs is not installed.
    """
    return OmeZarrVolume(path, level, storage, cache=cache)


_LABEL_MAX = 255


@dataclass(frozen=True)
class LabelClass:
    """One segmentation class.

    Attributes:
        index: Value in the masks, 1 to 255 (0 means "not labelled"). Free again only once `remove_class` has
            cleared it from every saved slice.
        name: Shown name, e.g. "Al", "IMC", "pore".
        colour: (red, green, blue, alpha), 0 to 255 each.
        locked: Protected from editing (a labeller setting, saved with the classes).
    """

    index: int
    name: str
    colour: tuple[int, int, int, int]
    locked: bool = False


def _check_classes(classes: Sequence[LabelClass]) -> None:
    indices = [c.index for c in classes]
    if len(set(indices)) != len(indices) or not all(1 <= i <= _LABEL_MAX for i in indices):
        raise PdXrayError(f"Class indices must be unique and 1 to {_LABEL_MAX}, got {indices}.")
    if any(not c.name.strip() for c in classes):
        raise PdXrayError("Every class needs a name.")
    if any(len(c.colour) != 4 or not all(0 <= v <= 255 for v in c.colour) for c in classes):
        raise PdXrayError("Class colours must be (red, green, blue, alpha), 0 to 255 each.")


class OmeZarrLabels:
    """Sparse xy-slice labels of a volume store (a "labels/<name>" group in it), for segmentation training.

    The mask array has the volume's (t, z, y, x) shape at full resolution, uint8, one chunk per xy slice, so saving a
    slice writes one file. Only slices listed in `labelled` were saved; all other voxels read as 0 (not labelled).
    Created on first use (`open_labels(..., create=True)`). One writer at a time per label set.

    Attributes:
        shape: (t, z, y, x).
        classes: The classes, in their saved order.
        labelled: Saved slices as sorted (t, z) pairs.
    """

    def __init__(self, path: str, name: str, storage: FileStore | None, shape: tuple[int, int, int, int]) -> None:
        numcodecs = _numcodecs()
        self.path, self.name, self._storage, self.shape = path, name, storage, shape
        self._group = f"{path}/labels/{name}"
        self._codec = numcodecs.Blosc(cname="zstd", clevel=5, shuffle=numcodecs.Blosc.NOSHUFFLE)
        attributes = _read_json(storage, f"{self._group}/.zattrs") or {}
        image_label = attributes.get("image-label", {})
        colours = {c["label-value"]: c["rgba"] for c in image_label.get("colors", [])}
        self.classes = [
            LabelClass(int(p["label-value"]), str(p.get("class", "")), tuple(colours.get(p["label-value"], (255,) * 4)),
                       bool(p.get("locked", False)))
            for p in image_label.get("properties", [])
        ]  # fmt: skip
        self.labelled: list[tuple[int, int]] = sorted(
            (int(t), int(z)) for t, zs in attributes.get("pd_xray", {}).get("labelled", {}).items() for z in zs
        )

    def _writable(self) -> WritableStore | None:
        if self._storage is not None and not hasattr(self._storage, "upload"):
            raise PdXrayError(f"Labels can't be saved: {self.path} was opened read-only.")
        return self._storage  # type: ignore[return-value]

    def _check_slice(self, t: int, z: int) -> None:
        if not (0 <= t < self.shape[0] and 0 <= z < self.shape[1]):
            raise PdXrayError(f"Slice (t {t}, z {z}) is outside the volume {self.shape[:2]}.")

    def read_slice(self, t: int, z: int) -> NDArray[np.uint8] | None:
        """The saved (y, x) uint8 mask of xy slice z of time step t, or None if it was never saved."""
        self._check_slice(t, z)
        if (t, z) not in self.labelled:
            return None
        data = _read(self._storage, f"{self._group}/0/{t}/{z}/0/0")
        if data is None:
            return None
        mask: NDArray[np.uint8] = np.frombuffer(self._codec.decode(data), np.uint8).reshape(self.shape[2:]).copy()
        return mask

    def write_slice(self, t: int, z: int, mask: NDArray[Any]) -> None:
        """Save the (y, x) mask of xy slice z of time step t (replaces it). Values must be 0 or a class index.

        Raises:
            PdXrayError: If the shape doesn't fit, a value isn't a class, or the store is read-only.
        """
        self._check_slice(t, z)
        mask = np.asarray(mask)
        if mask.shape != self.shape[2:] or mask.dtype != np.uint8:
            raise PdXrayError(f"A mask must be {self.shape[2:]} uint8, got {mask.shape} {mask.dtype}.")
        unknown = sorted(set(np.unique(mask).tolist()) - {0} - {c.index for c in self.classes})
        if unknown:
            raise PdXrayError(f"The mask holds values {unknown} that are no class; add the classes first.")
        storage = self._writable()
        write_file(storage, f"{self._group}/0/{t}/{z}/0/0", bytes(self._codec.encode(np.ascontiguousarray(mask))))
        if (t, z) not in self.labelled:  # the slice's file exists before it is listed
            self.labelled = sorted({*self.labelled, (t, z)})
            self._write_attributes()

    def clear_slice(self, t: int, z: int) -> None:
        """Forget a saved slice: it reads as not labelled again (its file is overwritten with zeros)."""
        self._check_slice(t, z)
        if (t, z) not in self.labelled:
            return
        self.labelled = [s for s in self.labelled if s != (t, z)]
        self._write_attributes()
        write_file(self._writable(), f"{self._group}/0/{t}/{z}/0/0",
                   bytes(self._codec.encode(np.zeros(self.shape[2:], np.uint8))))  # fmt: skip

    def set_classes(self, classes: Sequence[LabelClass]) -> None:
        """Replace the classes (names, colours, locks; new ones). Classes that may be in saved slices are removed with
        `remove_class` instead.

        Raises:
            PdXrayError: If indices repeat or are out of 1-255, a name is empty, or a class would be removed.
        """
        _check_classes(classes)
        removed = {c.index for c in self.classes} - {c.index for c in classes}
        if removed and self.labelled:
            raise PdXrayError(f"Classes {sorted(removed)} may be in saved slices; remove them with remove_class.")
        self.classes = list(classes)
        self._writable()
        self._write_attributes()

    def remove_class(self, index: int, replace_with: int = 0) -> int:
        """Remove a class: its pixels in every saved slice become `replace_with` (0: not labelled, or another class,
        merging the two). Slices left empty are no longer listed. The class goes last, so an interrupted removal
        leaves no pixel without a class (run it again).

        Returns:
            Number of saved slices changed.

        Raises:
            PdXrayError: If there is no such class, `replace_with` is the class itself or no class, or the store is
                read-only.
        """
        known = {c.index for c in self.classes}
        if index not in known:
            raise PdXrayError(f"There is no class {index}.")
        if replace_with == index or (replace_with != 0 and replace_with not in known):
            raise PdXrayError(f"Pixels of class {index} can become 0 or another class, not {replace_with}.")
        changed = 0
        for t, z in list(self.labelled):
            mask = self.read_slice(t, z)
            if mask is None or not (mask == index).any():
                continue
            mask[mask == index] = replace_with
            if mask.any():
                self.write_slice(t, z, mask)
            else:
                self.clear_slice(t, z)
            changed += 1
        self.classes = [c for c in self.classes if c.index != index]
        self._write_attributes()
        return changed

    def _write_attributes(self) -> None:
        storage = self._writable()
        volume = _read_json(storage, f"{self.path}/.zattrs") or {}
        datasets = volume.get("multiscales", [{}])[0].get("datasets", [{}])[:1]
        axes = volume.get("multiscales", [{}])[0].get("axes")
        labelled: dict[str, list[int]] = {}
        for t, z in self.labelled:
            labelled.setdefault(str(t), []).append(z)
        attributes = {
            "multiscales": [{"version": "0.4", "name": self.name, "axes": axes, "datasets": datasets}],
            "image-label": {
                "version": "0.4",
                "colors": [{"label-value": c.index, "rgba": list(c.colour)} for c in self.classes],
                "properties": [{"label-value": c.index, "class": c.name, "locked": c.locked} for c in self.classes],
                "source": {"image": "../../"},
            },
            "pd_xray": {"labelled": labelled},
        }
        _write_json(storage, f"{self._group}/.zattrs", attributes)


def open_labels(
    path: str | Path, name: str = "manual", storage: FileStore | None = None, *, create: bool = False
) -> OmeZarrLabels:
    """Open the label set `name` of a volume store written by `OmeZarrWriter`.

    Args:
        path: The volume store: a local folder, or a path in `storage`.
        name: Label set, e.g. "manual" (letters, digits, "-", "_").
        storage: Read (and write) through this storage instead of the local disk.
        create: Create the label set (no classes, nothing labelled) if it doesn't exist; needs a writable store.

    Raises:
        FileNotFoundError: If the label set doesn't exist (and `create` is off).
        PdXrayError: If there is no volume store at `path`, or the name is invalid.
        MissingDependencyError: If numcodecs is not installed.
    """
    path = str(path).rstrip("/")
    if not name or not all(ch.isalnum() or ch in "-_" for ch in name):
        raise PdXrayError(f"Label set names use letters, digits, '-' and '_', got '{name}'.")
    array = _read_json(storage, f"{path}/0/.zarray")
    if array is None:
        raise PdXrayError(f"No OME-Zarr volume at {path}.")
    t, z, y, x = (int(n) for n in array["shape"])
    shape = (t, z, y, x)
    group = f"{path}/labels/{name}"
    if _read_json(storage, f"{group}/0/.zarray") is None:
        if not create:
            raise FileNotFoundError(f"{path} has no label set '{name}'.")
        labels = OmeZarrLabels(path, name, storage, shape)
        writable = labels._writable()
        listing = _read_json(storage, f"{path}/labels/.zattrs") or {}
        _write_json(writable, f"{path}/labels/.zgroup", {"zarr_format": 2})
        _write_json(writable, f"{path}/labels/.zattrs", {"labels": sorted({*listing.get("labels", []), name})})
        _write_json(writable, f"{group}/.zgroup", {"zarr_format": 2})
        labels._write_attributes()
        _write_json(writable, f"{group}/0/.zarray", {
            "zarr_format": 2, "shape": list(shape), "chunks": [1, 1, shape[2], shape[3]], "dtype": "|u1",
            "compressor": labels._codec.get_config(), "fill_value": 0, "order": "C", "filters": None,
            "dimension_separator": "/",
        })  # fmt: skip
        return labels
    return OmeZarrLabels(path, name, storage, shape)
