"""Virtual HDF5 datasets (VDS) read through a `FileStore` (NAS, S3).

HDF5 finds a VDS's source files only on the local disk; through a file object it reads every region as the fill
value, without an error. `VirtualDataset` instead opens the sources from the same storage (resolved like HDF5 does:
relative to the folder of the file holding the VDS) and reads only the bytes asked for.
"""

import posixpath
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pd_xray.core import PdXrayError, import_optional
from pd_xray.io.formats import FileStore

__all__ = ["VirtualDataset", "VirtualSourceError", "resolve_virtual"]


_MAX_DEPTH = 8  # nested virtual datasets (also stops cycles)


class VirtualSourceError(PdXrayError):
    """Raised when a virtual dataset's sources can't be found or its mapping isn't supported."""


def _selection_indices(
    h5py: Any, space: Any, extent: tuple[int, ...], unlimited_lengths: list[int] | None = None
) -> list[NDArray[np.int64]]:
    """Per-axis indices (increasing) selected by `space`, clipped to `extent`.

    An unlimited count ends at `extent`, or, with `unlimited_lengths` (the source's per-axis lengths, for the virtual
    side), covers that many elements.
    """
    kind = space.get_select_type()
    if kind == h5py.h5s.SEL_ALL:
        return [np.arange(n, dtype=np.int64) for n in extent]
    if kind != h5py.h5s.SEL_HYPERSLABS or not space.is_regular_hyperslab():
        raise VirtualSourceError("Only regular hyperslab mappings are supported in virtual datasets.")
    indices: list[NDArray[np.int64]] = []
    for start, stride, count, block, n in zip(*space.get_regular_hyperslab(), extent, strict=True):
        if count == h5py.h5s.UNLIMITED:
            if unlimited_lengths is None:
                count = max(0, -(-(n - start) // stride))
            else:
                count = -(-unlimited_lengths[len(indices)] // block)
        offsets = np.arange(block, dtype=np.int64)
        axis = (start + stride * np.arange(count, dtype=np.int64)[:, None] + offsets).ravel()
        indices.append(axis[axis < n])
    return indices


def _read_args(wanted: NDArray[np.int64], allow_list: bool) -> tuple[Any, NDArray[np.int64]]:
    """h5py index for the unique, increasing `wanted` indices, and the positions of `wanted` in what it returns.

    An arithmetic progression becomes a slice; anything else a list if `allow_list` (h5py takes one list per read),
    else a bounding slice that is subselected afterwards.
    """
    first, last = int(wanted[0]), int(wanted[-1])
    step = int(wanted[1] - wanted[0]) if len(wanted) > 1 else 1
    if np.array_equal(wanted, np.arange(first, last + 1, step)):
        return slice(first, last + 1, step), np.arange(len(wanted))
    if allow_list:
        return wanted.tolist(), np.arange(len(wanted))
    return slice(first, last + 1), wanted - first


class VirtualDataset:
    """Read-only, h5py-like view of a virtual dataset whose sources are opened from `storage`.

    Supports `shape`, `dtype`, `ndim`, `attrs` and indexing with ints, slices and index lists per axis (like NumPy's
    outer indexing). Regions no source covers read as the fill value, as in HDF5. Close it to close the sources.

    Args:
        obj: The open h5py virtual dataset (its file opened from `storage`).
        file_path: Path in `storage` of the file holding `obj`.
        storage: Where the file and its sources are.

    Sources that are virtual themselves (e.g. TOMCAT: tomogram file -> `_prj.h5` -> one file per writer) are
    resolved the same way; HDF5 would crash reading them through a file object.

    Raises:
        VirtualSourceError: If a source file or dataset is missing, a source name is absolute, or a mapping isn't a
            regular hyperslab.
    """

    chunks = None  # read as a whole; extent checks (`checked_extent`) don't apply

    def __init__(self, obj: Any, file_path: str | Path, storage: FileStore, _depth: int = 0) -> None:
        h5py = import_optional("h5py", "hdf5", "pd-xray-io")

        self._obj = obj
        shape = tuple(obj.shape)  # through a file object, a growing (unlimited) VDS reports its sources as empty
        unlimited_axes = [m is None for m in obj.maxshape]
        self.dtype = obj.dtype
        self.ndim = len(shape)
        self.fillvalue = obj.fillvalue
        self._handles: list[Any] = []
        self._mappings: list[tuple[Any, list[NDArray[np.int64]], list[NDArray[np.int64]]]] = []
        files: dict[str, Any] = {}
        nested: dict[tuple[str, str], VirtualDataset] = {}
        folder = posixpath.dirname(str(file_path).replace("\\", "/"))
        try:
            for source in obj.virtual_sources():
                name = source.file_name
                path = posixpath.normpath(posixpath.join(folder, name))
                if name == ".":
                    file, path = obj.file, str(file_path)
                elif name in files:
                    file = files[name]
                else:
                    if posixpath.isabs(name):
                        raise VirtualSourceError(
                            f"{Path(file_path).name}: virtual source '{name}' is an absolute path, which can't be "
                            "located through a connection. Open the source files themselves."
                        )
                    try:
                        handle = storage.open(path)
                    except FileNotFoundError as error:
                        raise VirtualSourceError(
                            f"{Path(file_path).name}: virtual source file '{name}' is missing (looked for '{path}')."
                        ) from error
                    self._handles.append(handle)
                    file = files[name] = h5py.File(handle, "r")
                    self._handles.append(file)
                data = file.get(source.dset_name)
                if not isinstance(data, h5py.Dataset):
                    raise VirtualSourceError(f"Virtual source '{name}' has no dataset '{source.dset_name}'.")
                if data.is_virtual:
                    if (name, source.dset_name) not in nested:
                        if _depth >= _MAX_DEPTH:
                            raise VirtualSourceError(f"Virtual datasets nested over {_MAX_DEPTH} deep at '{path}'.")
                        nested[name, source.dset_name] = VirtualDataset(data, path, storage, _depth + 1)
                        self._handles.append(nested[name, source.dset_name])
                    data = nested[name, source.dset_name]
                real = _selection_indices(h5py, source.src_space, tuple(data.shape))
                extent = tuple(np.iinfo(np.int64).max if u else n for u, n in zip(unlimited_axes, shape, strict=True))
                virtual = _selection_indices(h5py, source.vspace, extent, [len(r) for r in real])
                if len(virtual) != len(real):
                    raise VirtualSourceError("Virtual and source selections have different ranks.")
                if any(len(v) != len(r) for v, r in zip(virtual, real, strict=True)) and not _unlimited(h5py, source):
                    raise VirtualSourceError("Virtual and source selections differ in shape (not supported).")
                n = [
                    min(len(v), len(r)) for v, r in zip(virtual, real, strict=True)
                ]  # unlimited: what both have so far
                self._mappings.append(
                    (
                        data,
                        [v[:k] for v, k in zip(virtual, n, strict=True)],
                        [r[:k] for r, k in zip(real, n, strict=True)],
                    )
                )
            # Unlimited axes end at the last mapped element (as HDF5 does when it can see the sources).
            self.shape: tuple[int, ...] = tuple(
                max([n] + [int(v[-1]) + 1 for _, vs, _ in self._mappings if len(v := vs[axis])]) if unlimited else n
                for axis, (n, unlimited) in enumerate(zip(shape, unlimited_axes, strict=True))
            )
        except Exception:
            self.close()
            raise

    @property
    def attrs(self) -> Any:
        return self._obj.attrs

    @property
    def dims(self) -> Any:
        return self._obj.dims

    def __getitem__(self, key: Any) -> NDArray[Any]:
        wanted, scalar = self._normalise(key)
        out = np.full([len(w) for w in wanted], self.fillvalue, dtype=self.dtype)
        for data, virtual, real in self._mappings:
            out_at, source_at = [], []
            for w, v, r in zip(wanted, virtual, real, strict=True):
                pos = np.minimum(np.searchsorted(v, w), max(len(v) - 1, 0))
                hit = (v[pos] == w) if len(v) else np.zeros(len(w), bool)
                out_at.append(np.flatnonzero(hit))
                source_at.append(r[pos[hit]])
            if any(len(a) == 0 for a in out_at):
                continue
            # Read the unique source indices (increasing), then place each requested element.
            uniques, inverses = zip(*(np.unique(s, return_inverse=True) for s in source_at), strict=True)
            args: list[Any] = []
            take: list[NDArray[np.int64]] = []
            for unique, inverse in zip(uniques, inverses, strict=True):
                arg, positions = _read_args(unique, allow_list=not any(isinstance(a, list) for a in args))
                args.append(arg)
                take.append(positions[inverse])
            block = np.asarray(data[tuple(args)])
            out[np.ix_(*out_at)] = block[np.ix_(*take)]
        return out[tuple(0 if s else slice(None) for s in scalar)]

    def _normalise(self, key: Any) -> tuple[list[NDArray[np.int64]], list[bool]]:
        """Per-axis wanted indices and which axes were indexed by an int (dropped from the result)."""
        key = key if isinstance(key, tuple) else (key,)
        if any(k is Ellipsis for k in key):
            i = next(i for i, k in enumerate(key) if k is Ellipsis)
            key = key[:i] + (slice(None),) * (self.ndim - len(key) + 1) + key[i + 1 :]
        if len(key) > self.ndim:
            raise IndexError(f"Too many indices ({len(key)}) for a {self.ndim}D dataset.")
        key = key + (slice(None),) * (self.ndim - len(key))
        wanted, scalar = [], []
        for k, n in zip(key, self.shape, strict=True):
            if isinstance(k, (int, np.integer)):
                i = int(k) + n if k < 0 else int(k)
                if not 0 <= i < n:
                    raise IndexError(f"Index {k} is out of range for an axis of length {n}.")
                wanted.append(np.array([i], np.int64))
                scalar.append(True)
            elif isinstance(k, slice):
                wanted.append(np.arange(*k.indices(n), dtype=np.int64))
                scalar.append(False)
            else:
                array = np.asarray(k, np.int64).ravel()
                array = np.where(array < 0, array + n, array)
                if array.size and (array.min() < 0 or array.max() >= n):
                    raise IndexError(f"Index list out of range for an axis of length {n}.")
                wanted.append(array)
                scalar.append(False)
        return wanted, scalar

    def close(self) -> None:
        """Close the source files. Safe to call more than once."""
        for handle in reversed(self._handles):
            handle.close()
        self._handles = []

    def __enter__(self) -> "VirtualDataset":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _unlimited(h5py: Any, source: Any) -> bool:
    """Whether a mapping has an unlimited count (a growing source), so its extents may differ until clipped."""
    return any(
        space.get_select_type() == h5py.h5s.SEL_HYPERSLABS
        and space.is_regular_hyperslab()
        and any(c == h5py.h5s.UNLIMITED for c in space.get_regular_hyperslab()[2])
        for space in (source.vspace, source.src_space)
    )


def resolve_virtual(obj: Any, file_path: str | Path, storage: FileStore | None) -> Any:
    """`obj` itself, or a `VirtualDataset` if it's virtual and its file was opened from `storage`.

    Close the result when it's a `VirtualDataset` (it holds the source files open).
    """
    if storage is None or not getattr(obj, "is_virtual", False):
        return obj
    return VirtualDataset(obj, file_path, storage)
