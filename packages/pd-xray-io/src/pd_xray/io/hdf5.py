"""HDF5 reader (extra `[hdf5]`: h5py + hdf5plugin)."""

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pd_xray.core import PdXrayError, X, Y, import_optional
from pd_xray.io.dataset import FRAME, Dataset, split_key
from pd_xray.io.formats import FileStore, readable
from pd_xray.io.virtual import VirtualDataset, resolve_virtual

__all__ = [
    "DatasetSelectionError",
    "HDF5Dataset",
    "HDF5DatasetInfo",
    "HDF5Node",
    "checked_extent",
    "dataset_attrs",
    "h5py_module",
    "hdf5_tree",
    "inspect_hdf5",
    "missing_virtual_sources",
    "open_hdf5",
    "read_h5",
    "to_python",
]

logger = logging.getLogger(__name__)


class DatasetSelectionError(PdXrayError):
    """Raised when an HDF5 file holds several image datasets and none was chosen, or the chosen one is invalid."""


@dataclass(frozen=True)
class HDF5DatasetInfo:
    """One dataset inside an HDF5 file, as listed by `inspect_hdf5`.

    Attributes:
        name: Path inside the file, e.g. "entry/data/data".
        shape: Array shape, corrected to the written frames if the stored extent is wrong (see `warnings`).
        dtype: NumPy dtype string, e.g. "uint16".
        chunks: Chunk shape, or None if stored contiguously.
        compression: Filter names joined by "+", e.g. "blosc", or None.
        attrs: Dataset attributes as plain Python values.
        warnings: Problems found, e.g. a wrong extent or missing frames.
    """

    name: str
    shape: tuple[int, ...]
    dtype: str
    chunks: tuple[int, ...] | None
    compression: str | None
    attrs: dict[str, Any] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()

    @property
    def is_image(self) -> bool:
        """Whether this looks like image data: at least 2D and numeric."""
        return len(self.shape) >= 2 and np.dtype(self.dtype).kind in "biuf"


def h5py_module() -> Any:
    """h5py, with hdf5plugin's compression filters registered. Raises a clear error if the `[hdf5]` extra is missing."""
    import_optional("hdf5plugin", "hdf5", "pd-xray-io")  # registers extra compression filters with h5py
    return import_optional("h5py", "hdf5", "pd-xray-io")


def to_python(value: Any) -> Any:
    """An HDF5 attribute or small dataset value as plain Python (bytes decoded, arrays as lists, references as text)."""
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    if isinstance(value, np.ndarray):
        return [to_python(v) for v in value.tolist()]
    if isinstance(value, (list, tuple)):  # tolist() of strings and compound types
        return [to_python(v) for v in value]
    if isinstance(value, np.generic):
        return to_python(value.item())
    if value is None or isinstance(value, (str, int, float, bool, complex)):
        return value
    return str(value)  # HDF5 references, Empty, …: as text


# HDF5 dimension-scale bookkeeping, exposed as axes instead of metadata.
_INTERNAL_ATTRS = {"DIMENSION_LABELS", "DIMENSION_LIST", "REFERENCE_LIST", "CLASS", "NAME"}


def dataset_attrs(obj: Any) -> dict[str, Any]:
    """An h5py object's attributes as plain Python values, without HDF5 dimension-scale bookkeeping."""
    return {key: to_python(value) for key, value in obj.attrs.items() if key not in _INTERNAL_ATTRS}


def _compression(obj: Any) -> str | None:
    plist = obj.id.get_create_plist()
    names = [plist.get_filter(i)[3].decode(errors="replace") for i in range(plist.get_nfilters())]
    return "+".join(names) or None


def checked_extent(obj: Any) -> tuple[tuple[int, ...], list[int], list[str]]:
    """Check the first axis of a chunked, growable dataset against the chunks actually written.

    Writers that crash can leave a wrong extent (e.g. 1e19 frames) or unwritten frames, which h5py reads as the fill
    value. Only datasets with an unlimited first axis are checked; this reads the chunk index, not pixel data.

    Returns:
        (shape trimmed to the last written frame, missing frame indices, warnings).
    """
    shape = tuple(obj.shape)
    if obj.chunks is None or not shape or obj.maxshape[0] is not None:
        return shape, [], []
    offsets: set[int] = set()
    if hasattr(obj.id, "chunk_iter"):
        obj.id.chunk_iter(lambda info: offsets.add(info.chunk_offset[0]))
    else:
        offsets.update(obj.id.get_chunk_info(i).chunk_offset[0] for i in range(obj.id.get_num_chunks()))
    step = obj.chunks[0]
    end = min(shape[0], max(offsets) + step) if offsets else 0
    missing = [f for start in range(0, end, step) if start not in offsets for f in range(start, min(start + step, end))]
    warnings = []
    if end < shape[0]:
        warnings.append(f"The file claims {shape[0]} frames but only {end} are written; using {end}.")
    if missing:
        warnings.append(
            f"{len(missing)} frames were never written and read as {obj.fillvalue}: {missing[:10]}"
            + (" …" if len(missing) > 10 else "")
        )
    return (end, *shape[1:]), missing, warnings


def missing_virtual_sources(obj: Any, file_path: str | Path) -> list[str]:
    """Source files of a virtual dataset (VDS) that cannot be found.

    HDF5 reads the regions of missing sources as the fill value, without an error. Call this before reading a VDS.
    Relative source names are resolved the way HDF5 does: against the directory of the file holding the VDS
    (`file_path`); the source name "." means that file itself. Only metadata is read, never pixel data.

    Args:
        obj: An open h5py dataset. Datasets that are not virtual have no sources.
        file_path: Path of the file that holds `obj`, used to resolve relative source names.

    Returns:
        The missing source file names as stored in the VDS, each once, in mapping order. Empty if none are missing
        or `obj` is not virtual.
    """
    if not obj.is_virtual:
        return []
    folder = Path(file_path).parent
    missing: dict[str, None] = {}  # ordered set
    for source in obj.virtual_sources():
        name = source.file_name
        if name != "." and name not in missing and not (folder / name).is_file():
            missing[name] = None
    return list(missing)


def inspect_hdf5(path: str | Path, storage: FileStore | None = None) -> list[HDF5DatasetInfo]:
    """List every dataset in an HDF5 file without reading any pixel data.

    Args:
        path: Local file path, or a path in `storage`.
        storage: Read the file from here instead of the local disk (see `open_dataset`).

    Returns:
        Datasets in file order. Use `HDF5DatasetInfo.is_image` to filter image candidates.
    """
    h5py = h5py_module()
    found: list[HDF5DatasetInfo] = []

    def visit(name: str, obj: Any) -> None:
        if isinstance(obj, h5py.Dataset):
            shape, _, warnings = checked_extent(obj)
            found.append(
                HDF5DatasetInfo(
                    name, shape, str(obj.dtype), obj.chunks, _compression(obj), dataset_attrs(obj), tuple(warnings)
                )
            )

    with readable(path, storage) as source, h5py.File(source, "r") as file:
        file.visititems(visit)
    return found


@dataclass(frozen=True)
class HDF5Node:
    """One entry of an HDF5 file, as listed by `hdf5_tree`.

    Attributes:
        name: Path inside the file ("/" for the root group, else e.g. "/entry/data").
        kind: "group", "dataset", "soft_link", "external_link" or "error" (could not be read).
        attrs: Attributes as plain Python values; an unreadable attribute holds a "<unreadable: …>" text.
        shape: Dataset shape (None for groups, links and empty datasets).
        dtype: Dataset dtype string, e.g. "uint16", or the compound/string type.
        chunks: Chunk shape, or None if contiguous.
        compression: Filter names joined by "+", or None.
        stored_bytes: Bytes the dataset takes in the file (0 if never written).
        value: The whole value of a small dataset (at most `max_values` elements), else None.
        preview: The first values of a larger 1D dataset, else None.
        target: Link target ("file.h5:/path" for external links), or the first path of an object seen before.
        warnings: Problems found, e.g. a wrong extent, a dangling link or a read error.
    """

    name: str
    kind: str
    attrs: dict[str, Any] = field(default_factory=dict)
    shape: tuple[int, ...] | None = None
    dtype: str | None = None
    chunks: tuple[int, ...] | None = None
    compression: str | None = None
    stored_bytes: int | None = None
    value: Any = None
    preview: list[Any] | None = None
    target: str | None = None
    warnings: tuple[str, ...] = ()


def _all_attrs(obj: Any) -> dict[str, Any]:
    """Every attribute, including HDF5 bookkeeping ones; unreadable ones become a text saying why."""
    found: dict[str, Any] = {}
    for key in obj.attrs:
        try:
            found[key] = to_python(obj.attrs[key])
        except Exception as error:  # unsupported types (references, odd strings) must not stop the listing
            found[key] = f"<unreadable: {error}>"
    return found


def _dtype_name(h5py: Any, dtype: np.dtype[Any]) -> str:
    """dtype as text; HDF5 strings (stored as NumPy "object" or "S…") are named as such."""
    info = h5py.check_string_dtype(dtype)
    if info is None:
        return str(dtype)
    return f"string ({info.encoding}, {'variable length' if info.length is None else f'{info.length} bytes'})"


def _dataset_node(name: str, obj: Any, max_values: int, preview: int, remote: bool) -> HDF5Node:
    warnings: list[str] = []
    dtype = _dtype_name(h5py_module(), obj.dtype)
    if obj.shape is None:  # null dataspace
        return HDF5Node(name, "dataset", _all_attrs(obj), None, dtype, warnings=("Empty (no data space).",))
    try:
        shape, _, warnings = checked_extent(obj)
    except Exception as error:
        shape = tuple(obj.shape)
        warnings.append(f"Could not check the written extent: {error}")
    value = first = None
    try:
        if remote and obj.is_virtual:  # through a file object HDF5 would read the fill value, not the sources
            warnings.append("Virtual dataset: values not shown for files read through a connection.")
        elif obj.size <= max_values:
            value = to_python(obj[()])
        elif obj.ndim == 1:
            first = to_python(obj[:preview])
    except Exception as error:  # e.g. a compression filter that is not installed
        warnings.append(f"Could not read the values: {error}")
    return HDF5Node(
        name,
        "dataset",
        _all_attrs(obj),
        shape,
        dtype,
        obj.chunks,
        _compression(obj),
        obj.id.get_storage_size(),
        value,
        first,
        warnings=tuple(warnings),
    )


def hdf5_tree(
    path: str | Path,
    storage: FileStore | None = None,
    max_values: int = 1000,
    preview: int = 20,
    max_nodes: int = 50_000,
) -> list[HDF5Node]:
    """List everything in an HDF5 file: groups, datasets, links, attributes, and the values of small datasets.

    Large datasets are not read, only described. Links are listed, not followed; external files are never opened.
    Entries that cannot be read are listed with kind "error" instead of stopping the listing.

    Args:
        path: Local file path, or a path in `storage`.
        storage: Read the file from here instead of the local disk.
        max_values: Read datasets with at most this many elements in full.
        preview: Values shown for larger 1D datasets (their first ones).
        max_nodes: Stop after this many entries (the last one is an "error" entry saying so).

    Returns:
        Entries in depth-first order; a group comes before its members, members sorted by name.
    """
    h5py = h5py_module()
    nodes: list[HDF5Node] = []
    seen: dict[Any, str] = {}  # object id -> first path (hard links to one object)
    truncated = False

    def walk(group: Any, prefix: str) -> None:
        nonlocal truncated
        for key in group:
            if len(nodes) >= max_nodes:
                truncated = True
                return
            name = f"{prefix}/{key}"
            try:
                link = group.get(key, getlink=True)
                if isinstance(link, h5py.SoftLink):
                    ok = group.get(key) is not None  # None when the target is missing
                    warnings = () if ok else ("The link's target does not exist.",)
                    nodes.append(HDF5Node(name, "soft_link", target=link.path, warnings=warnings))
                    continue
                if isinstance(link, h5py.ExternalLink):
                    nodes.append(HDF5Node(name, "external_link", target=f"{link.filename}:{link.path}"))
                    continue
                obj = group[key]
                if obj.id in seen:
                    kind = "group" if isinstance(obj, h5py.Group) else "dataset"
                    nodes.append(HDF5Node(name, kind, target=seen[obj.id], warnings=("Same object as the target.",)))
                    continue
                seen[obj.id] = name
                if isinstance(obj, h5py.Group):
                    nodes.append(HDF5Node(name, "group", _all_attrs(obj)))
                    walk(obj, name)
                elif isinstance(obj, h5py.Dataset):
                    nodes.append(_dataset_node(name, obj, max_values, preview, storage is not None))
                else:  # committed datatype
                    nodes.append(HDF5Node(name, "datatype", _all_attrs(obj), dtype=str(obj.dtype)))
            except Exception as error:
                nodes.append(HDF5Node(name, "error", warnings=(f"Could not read: {error}",)))

    with readable(path, storage) as source, h5py.File(source, "r") as file:
        nodes.append(HDF5Node("/", "group", _all_attrs(file)))
        walk(file, "")
    if truncated:
        nodes.append(HDF5Node("…", "error", warnings=(f"Stopped after {max_nodes} entries.",)))
    return nodes


def read_h5(obj: Any, first: int | range | list[int], rest: tuple[Any, ...]) -> NDArray[Any]:
    """Read from an h5py dataset, with the first-axis index already resolved by `split_key`."""
    if isinstance(first, int):
        return np.asarray(obj[(first,) + rest])
    if not first:
        return np.asarray(obj[(slice(0, 0),) + rest])
    if isinstance(first, range) and first.step > 0:
        return np.asarray(obj[(slice(first.start, first.stop, first.step),) + rest])
    # h5py needs increasing, unique index lists: read those, then restore the requested order.
    unique, inverse = np.unique(list(first), return_inverse=True)
    return np.asarray(obj[(unique.tolist(),) + rest])[inverse]


def _default_axes(h5_dataset: Any, name: str) -> tuple[str, ...]:
    """Axes from the dataset's dimension labels, or a neutral default for 2D/3D data."""
    labels = [dim.label.strip().lower() for dim in h5_dataset.dims]
    if all(labels):
        return tuple(labels)
    ndim = h5_dataset.ndim
    if ndim == 2:
        return (Y, X)
    if ndim == 3:
        return (FRAME, Y, X)
    raise DatasetSelectionError(
        f"Dataset '{name}' has {ndim} dimensions and no dimension labels. "
        "Pass `axes`, e.g. ('time', 'angle', 'y', 'x')."
    )


class HDF5Dataset(Dataset):
    """Lazy view of one dataset in an HDF5 file. Keeps the file open until `close()`.

    If the stored extent is wrong, `shape` covers only the written frames, and `metadata["missing_frames"]` lists
    frames that were never written.
    """

    def __init__(
        self, path: str | Path, name: str, axes: Sequence[str] | None = None, storage: FileStore | None = None
    ) -> None:
        h5py = h5py_module()
        self.path = Path(path)
        self.name = name
        self._handle = None if storage is None else storage.open(str(self.path))  # h5py reads through it
        try:
            self._file = h5py.File(self.path if self._handle is None else self._handle, "r")
        except Exception:
            if self._handle is not None:
                self._handle.close()
            raise
        try:
            obj = self._file.get(name)
            if not isinstance(obj, h5py.Dataset):
                raise DatasetSelectionError(f"'{name}' is not a dataset in {self.path.name}.")
            obj = self._dataset = resolve_virtual(obj, self.path, storage)  # sources from the same storage
            shape, missing, warnings = checked_extent(obj)
            metadata = dataset_attrs(obj)
            if missing:
                metadata["missing_frames"] = missing
            super().__init__(shape, obj.dtype, axes or _default_axes(obj, name), metadata)
            self.warnings.extend(warnings)
            for warning in warnings:
                logger.warning("%s:%s: %s", self.path.name, name, warning)
        except Exception:
            self.close()
            raise

    def __getitem__(self, key: Any) -> NDArray[Any]:
        return read_h5(self._dataset, *split_key(key, self.shape[0]))

    def close(self) -> None:
        if isinstance(getattr(self, "_dataset", None), VirtualDataset):
            self._dataset.close()
        self._file.close()
        if self._handle is not None:
            self._handle.close()


def open_hdf5(
    path: Path, axes: Sequence[str] | None = None, storage: FileStore | None = None, dataset: str | None = None
) -> HDF5Dataset:
    """Open a dataset in an HDF5 file.

    Args:
        path: Local file path, or a path in `storage`.
        axes: Axis names. Defaults to the dimension labels, or ("frame", "y", "x") / ("y", "x") if unlabelled.
        storage: Read the file from here instead of the local disk (see `open_dataset`).
        dataset: Path of the dataset inside the file. May be omitted if the file holds exactly one image dataset.

    Raises:
        DatasetSelectionError: If `dataset` is omitted and the file has zero or several image datasets.
    """
    if dataset is None:
        candidates = [info.name for info in inspect_hdf5(path, storage) if info.is_image]
        if len(candidates) != 1:
            raise DatasetSelectionError(
                f"{path.name} has {len(candidates)} image datasets; choose one with `dataset=`: {candidates}"
            )
        dataset = candidates[0]
    return HDF5Dataset(path, dataset, axes, storage)
