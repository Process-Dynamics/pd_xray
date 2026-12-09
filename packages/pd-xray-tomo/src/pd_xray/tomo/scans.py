"""Tomography scans in HDF5: one scan per file (projections over angles, plus darks, flats and angles), and tomograms
over time from projections spread over files, as one lazy (time, angle, y, x) dataset.

Where the parts are inside a file is a `TomoLayout`. NXtomo and Data Exchange layouts are detected; for anything
else the caller states the layout. Nothing is guessed.
"""

import threading
from collections import OrderedDict
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pd_xray.core import ANGLE, TIME, PdXrayError, X, Y
from pd_xray.io import FRAME, Dataset, FileStore
from pd_xray.io.dataset import split_key
from pd_xray.io.formats import readable
from pd_xray.io.hdf5 import (
    checked_extent,
    dataset_attrs,
    h5py_module,
    inspect_hdf5,
    missing_virtual_sources,
    read_h5,
    to_python,
)
from pd_xray.io.virtual import VirtualDataset, resolve_virtual

__all__ = [
    "CUSTOM",
    "DATA_EXCHANGE",
    "NXTOMO",
    "TomoLayout",
    "TomoLayoutError",
    "TomoScan",
    "TomoSeries",
    "TomogramPart",
    "count_projections",
    "detect_tomo_layout",
    "open_tomo_scan",
    "open_tomo_series",
    "read_angles",
]

NXTOMO = "nxtomo"
DATA_EXCHANGE = "data_exchange"
CUSTOM = "custom"

_PROJECTION, _FLAT, _DARK = 0, 1, 2  # NXtomo image_key values (3 = invalid, skipped)
_MAX_SCALARS = 500  # scalar metadata entries kept per file


class TomoLayoutError(PdXrayError):
    """Raised when a file doesn't match the given or detected layout."""


@dataclass(frozen=True)
class TomoLayout:
    """Where a scan's parts are inside an HDF5 file (dataset paths).

    Attributes:
        data: Projections, (angle, y, x). With `image_key`: every frame (projections, flats and darks).
        image_key: Frame types of `data` (NXtomo): 0 projection, 1 flat, 2 dark; other values are skipped.
        darks: Dark frames (frame, y, x), when stored apart from `data`.
        flats: Flat (white) frames (frame, y, x), when stored apart from `data`.
        angles: Rotation angles (1D): one per projection, or one per frame of `data` (with `image_key`).
        kind: NXTOMO, DATA_EXCHANGE or CUSTOM (for display only).
        angles_file: Read `angles` from this HDF5 file instead (same storage as the scans), e.g. one angles file for
            a whole experiment. In a `TomoSeries` its values are for one tomogram (used for each) or for the whole
            projection sequence (cut per tomogram).
    """

    data: str
    image_key: str | None = None
    darks: str | None = None
    flats: str | None = None
    angles: str | None = None
    kind: str = CUSTOM
    angles_file: str | None = None


def detect_tomo_layout(path: str | Path, storage: FileStore | None = None) -> TomoLayout | None:
    """Find a known layout (NXtomo or Data Exchange) in an HDF5 file, without reading pixel data.

    Args:
        path: Local file path, or a path in `storage`.
        storage: Read the file from here instead of the local disk.

    Returns:
        The layout, or None if no known layout is found or it is ambiguous (e.g. several NXtomo entries). Then the
        caller chooses the datasets, e.g. from `inspect_hdf5`.
    """
    return _detect({info.name for info in inspect_hdf5(path, storage)})


def _detect(names: set[str]) -> TomoLayout | None:
    """`detect_tomo_layout` on the dataset paths of a file."""
    nxtomo = [n.removesuffix("/instrument/detector/data") for n in names if n.endswith("instrument/detector/data")]
    nxtomo = [e for e in nxtomo if f"{e}/instrument/detector/image_key" in names]
    exchange = "exchange/data" in names
    if len(nxtomo) + exchange != 1:
        return None
    if exchange:
        return TomoLayout(
            data="exchange/data",
            darks="exchange/data_dark" if "exchange/data_dark" in names else None,
            flats="exchange/data_white" if "exchange/data_white" in names else None,
            angles="exchange/theta" if "exchange/theta" in names else None,
            kind=DATA_EXCHANGE,
        )
    entry = nxtomo[0]
    return TomoLayout(
        data=f"{entry}/instrument/detector/data",
        image_key=f"{entry}/instrument/detector/image_key",
        angles=f"{entry}/sample/rotation_angle" if f"{entry}/sample/rotation_angle" in names else None,
        kind=NXTOMO,
    )


class _Frames(Dataset):
    """Frames of an h5py dataset in an open file, optionally only those at `indices` along the first axis."""

    def __init__(self, obj: Any, n: int, axes: Sequence[str], indices: NDArray[np.int64] | None) -> None:
        length = n if indices is None else len(indices)
        super().__init__((length, *obj.shape[1:]), obj.dtype, axes, dataset_attrs(obj))
        self._obj = obj
        self._indices = indices

    def __getitem__(self, key: Any) -> NDArray[Any]:
        first, rest = split_key(key, self.shape[0])
        if self._indices is not None:
            first = int(self._indices[first]) if isinstance(first, int) else self._indices[list(first)].tolist()
        return read_h5(self._obj, first, rest)

    def close(self) -> None:
        pass  # the scan owns the file


def _angles_values(
    h5py: Any, obj: Any, name: str, path: str | Path, storage: FileStore | None
) -> tuple[NDArray[np.float64], str | None]:
    where = Path(path).name
    if not isinstance(obj, h5py.Dataset):
        raise TomoLayoutError(f"{where} has no dataset '{name}' (angles).")
    if obj.ndim > 1 or np.dtype(obj.dtype).kind not in "biuf":
        raise TomoLayoutError(f"{where}: angles '{name}' must be 1D numbers, not {obj.shape} {obj.dtype}.")
    unit = obj.attrs.get("units", obj.attrs.get("unit"))
    source = resolve_virtual(obj, path, storage)  # e.g. the beamline's theta, a VDS over a _theta.h5 file
    try:
        values = np.asarray(source[()], np.float64).ravel()
    finally:
        if isinstance(source, VirtualDataset):
            source.close()
    return values, None if unit is None else str(to_python(unit))


def read_angles(
    path: str | Path, dataset: str, storage: FileStore | None = None
) -> tuple[NDArray[np.float64], str | None]:
    """Rotation angles stored in an HDF5 file.

    Returns:
        (angles as float64, their `units`/`unit` attribute or None).

    Raises:
        TomoLayoutError: If `dataset` is missing or isn't 1D numbers.
    """
    h5py = h5py_module()
    with readable(path, storage) as source, h5py.File(source, "r") as file:
        return _angles_values(h5py, file.get(dataset), dataset, path, storage)


class TomoScan:
    """One tomography scan in an HDF5 file, read lazily. Keeps the file open until `close()`.

    Attributes:
        path: The file.
        layout: Where the parts are (given or detected).
        projections: (angle, y, x), native dtype.
        darks: (frame, y, x), or None if the file has none.
        flats: (frame, y, x), or None if the file has none.
        angles: One per projection (float64, in `angles_unit`), or None if not stored or not matching.
        angles_unit: The angles' `units`/`unit` attribute, or None if not stated.
        scalars: Single values in the file (e.g. energy, pixel size): path -> (value, unit or None).
        warnings: Problems found, e.g. unwritten frames or angles that don't match the projections.
    """

    def __init__(self, path: str | Path, layout: TomoLayout | None = None, storage: FileStore | None = None) -> None:
        h5py = h5py_module()
        self.path = Path(path)
        self.warnings: list[str] = []
        self._storage = storage
        self._virtual: list[VirtualDataset] = []  # virtual datasets read through `storage` (hold source files)
        self._handle = None if storage is None else storage.open(str(self.path))
        try:
            self._file = h5py.File(self.path if self._handle is None else self._handle, "r")
        except Exception:
            if self._handle is not None:
                self._handle.close()
            raise
        try:
            if layout is None:
                names: set[str] = set()
                self._file.visititems(lambda name, obj: names.add(name) if isinstance(obj, h5py.Dataset) else None)
                layout = _detect(names)
                if layout is None:
                    raise TomoLayoutError(
                        f"{self.path.name} has no known tomography layout (NXtomo or Data Exchange); "
                        "choose its datasets with `layout=TomoLayout(data=…, darks=…, flats=…, angles=…)`."
                    )
            self.layout = layout
            self._open_parts(h5py)
            self.scalars = self._read_scalars(h5py)
        except Exception:
            self.close()
            raise

    def _dataset(self, h5py: Any, name: str) -> Any:
        obj = self._file.get(name)
        if not isinstance(obj, h5py.Dataset):
            raise TomoLayoutError(f"{self.path.name} has no dataset '{name}' (layout: {self.layout}).")
        if self._storage is None:
            return obj
        resolved = resolve_virtual(obj, self.path, self._storage)  # VDS sources from the same storage
        if isinstance(resolved, VirtualDataset):
            self._virtual.append(resolved)
        return resolved

    def _frames(self, h5py: Any, name: str, role: str) -> tuple[Any, int]:
        obj = self._dataset(h5py, name)
        if obj.ndim != 3:
            raise TomoLayoutError(f"{self.path.name}: {role} '{name}' must be 3D (frame, y, x), not {obj.shape}.")
        if self._storage is None and obj.is_virtual:
            # HDF5 reads the regions of sources it can't find as the fill value, without an error.
            missing = missing_virtual_sources(obj, self.path)
            if missing:
                raise TomoLayoutError(
                    f"{self.path.name}: {role} '{name}' is a virtual dataset whose source files are missing "
                    f"(looked for next to {self.path.name}): {', '.join(missing[:5])}"
                    + (" …" if len(missing) > 5 else "")
                )
        shape, _, warnings = checked_extent(obj)
        self.warnings.extend(f"{role}: {w}" for w in warnings)
        return obj, shape[0]

    def _open_parts(self, h5py: Any) -> None:
        layout = self.layout
        data, n = self._frames(h5py, layout.data, "data")
        self.darks: Dataset | None = None
        self.flats: Dataset | None = None
        selected: NDArray[np.int64] | None = None
        if layout.image_key is not None:
            key = np.asarray(self._dataset(h5py, layout.image_key)[()]).ravel()
            if len(key) < n:
                raise TomoLayoutError(f"{self.path.name}: image_key has {len(key)} values for {n} frames.")
            key = key[:n]
            selected = np.flatnonzero(key == _PROJECTION)
            for kind, attr in ((_DARK, "darks"), (_FLAT, "flats")):
                found = np.flatnonzero(key == kind)
                if len(found):
                    setattr(self, attr, _Frames(data, n, (FRAME, Y, X), found))
        self.projections: Dataset = _Frames(data, n, (ANGLE, Y, X), selected)
        if layout.darks is not None:
            self.darks = _Frames(*self._frames(h5py, layout.darks, "darks"), (FRAME, Y, X), None)
        if layout.flats is not None:
            self.flats = _Frames(*self._frames(h5py, layout.flats, "flats"), (FRAME, Y, X), None)
        for part in (self.darks, self.flats):
            if part is not None and part.shape[1:] != self.projections.shape[1:]:
                raise TomoLayoutError(
                    f"{self.path.name}: darks/flats are {part.shape[1:]}, projections {self.projections.shape[1:]}."
                )
        self.angles: NDArray[np.float64] | None = None
        self.angles_unit: str | None = None
        if layout.angles is not None:
            angles, self.angles_unit = self._read_angles(h5py, layout.angles)
            n_projections = self.projections.shape[0]
            if selected is not None and len(angles) >= n:
                self.angles = angles[selected]
            elif len(angles) == n_projections:
                self.angles = angles
            else:
                where = f"{Path(layout.angles_file).name}:" if layout.angles_file else ""
                self.warnings.append(
                    f"'{where}{layout.angles}' has {len(angles)} values for {n_projections} projections; "
                    "angles not used."
                )

    def _read_angles(self, h5py: Any, name: str) -> tuple[NDArray[np.float64], str | None]:
        """The angles dataset's values and unit, from this file or `layout.angles_file`."""
        if self.layout.angles_file is None:
            return _angles_values(h5py, self._file.get(name), name, self.path, self._storage)
        return read_angles(self.layout.angles_file, name, self._storage)

    def _read_scalars(self, h5py: Any) -> dict[str, tuple[Any, str | None]]:
        scalars: dict[str, tuple[Any, str | None]] = {}

        def visit(name: str, obj: Any) -> None:
            if len(scalars) < _MAX_SCALARS and isinstance(obj, h5py.Dataset) and obj.shape == ():
                unit = obj.attrs.get("units", obj.attrs.get("unit"))
                scalars[name] = (to_python(obj[()]), None if unit is None else str(to_python(unit)))

        self._file.visititems(visit)
        return scalars

    def close(self) -> None:
        """Close the file. Safe to call more than once."""
        for virtual in getattr(self, "_virtual", []):
            virtual.close()
        if hasattr(self, "_file"):
            self._file.close()
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def __enter__(self) -> "TomoScan":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def open_tomo_scan(path: str | Path, layout: TomoLayout | None = None, storage: FileStore | None = None) -> TomoScan:
    """Open one tomography scan in an HDF5 file.

    Args:
        path: Local file path, or a path in `storage`.
        layout: Where the parts are. Detected (NXtomo, Data Exchange) when omitted.
        storage: Read the file from here instead of the local disk; only the bytes needed are fetched.

    Raises:
        TomoLayoutError: If no layout is given and none is detected, or the file doesn't match it.

    Example:
        >>> with open_tomo_scan("timestep_0000.h5") as scan:
        ...     first = scan.projections[0]  # (y, x)
    """
    return TomoScan(path, layout, storage)


@dataclass(frozen=True)
class TomogramPart:
    """Where some of a tomogram's projections are: projections `start` to `stop` - 1 of file `files[file]`."""

    file: int
    start: int
    stop: int


class TomoSeries(Dataset):
    """Tomograms from projections spread over HDF5 files, as one lazy dataset, axes (time, angle, y, x).

    The projections of all files, in file order, form one sequence. Tomogram t is projections t·P to (t+1)·P - 1 of
    it (P = `projections_per_tomogram`), so a tomogram can continue from one file into the next. The time axis holds
    the chosen `tomograms`. With the defaults (P = projections in a file) each file is one tomogram.

    Files are opened when first read; at most `max_open` stay open (least recently used ones are closed). Every file
    must have the first one's projection frame shape and dtype, and the projection count given in `counts`.

    Attributes:
        files: The files, in sequence order.
        layout: Used for every file (detected in the first when not given).
        counts: Projections in each file.
        projections_per_tomogram: P.
        n_tomograms: Tomograms in the sequence (the chosen ones are numbered 0 … n_tomograms - 1).
        tomograms: The tomograms on the time axis, by number.
    """

    def __init__(
        self,
        files: Sequence[str | Path],
        layout: TomoLayout | None = None,
        storage: FileStore | None = None,
        max_open: int = 4,
        check: Callable[[Path], None] | None = None,
        *,
        projections_per_tomogram: int | None = None,
        n_tomograms: int | None = None,
        tomograms: Sequence[int] | None = None,
        counts: Sequence[int] | None = None,
    ) -> None:
        if not files:
            raise PdXrayError("No files to open as a tomography series.")
        self.files = [Path(f) for f in files]
        self._storage = storage
        self._max_open = max(1, max_open)
        self._check = check
        self._checked: set[int] = set()
        self._scans: OrderedDict[int, TomoScan] = OrderedDict()
        self._users: dict[int, int] = {}
        self._lock = threading.Lock()
        warnings: list[str] = []

        self._run_check(0)
        first = TomoScan(self.files[0], layout, storage)
        self.layout = first.layout
        # Angles from another file are for the whole sequence (read once below), not per file.
        self._scan_layout = replace(self.layout, angles=None, angles_file=None) if self.layout.angles_file else None
        if self._scan_layout is not None:
            first.close()
            first = TomoScan(self.files[0], self._scan_layout, storage)
        self._scans[0] = first
        frame, dtype = first.projections.shape[1:], first.projections.dtype
        self._reference = (frame, dtype)  # every file's projections must match these
        warnings.extend(f"{self.files[0].name}: {w}" for w in first.warnings)

        if counts is None:
            counts = [first.projections.shape[0]]
            for index in range(1, len(self.files)):
                with self.scan(index) as scan:
                    counts.append(scan.projections.shape[0])
        if len(counts) != len(self.files):
            raise PdXrayError(f"{len(counts)} projection counts for {len(self.files)} files.")
        self.counts = [int(c) for c in counts]
        if self.counts[0] != first.projections.shape[0]:
            raise TomoLayoutError(
                f"{self.files[0].name} has {first.projections.shape[0]} projections, not {self.counts[0]}."
            )
        self._starts = np.cumsum([0, *self.counts])
        total = int(self._starts[-1])

        if projections_per_tomogram is None:
            if len(set(self.counts)) > 1:
                raise TomoLayoutError(
                    f"The files hold different numbers of projections ({min(self.counts)} to {max(self.counts)}); "
                    "give the projections per tomogram."
                )
            projections_per_tomogram = self.counts[0]
        per = int(projections_per_tomogram)
        if per < 1:
            raise TomoLayoutError("Projections per tomogram must be at least 1.")
        available = total // per
        n = available if n_tomograms is None else int(n_tomograms)
        if n < 1 or n > available:
            raise TomoLayoutError(
                f"{n} tomograms of {per} projections need {n * per} projections; the files hold {total} "
                f"(at most {available} tomograms)."
            )
        if total > n * per:
            warnings.append(f"{total - n * per} projections after tomogram {n - 1} are not used.")
        chosen = list(range(n)) if tomograms is None else [int(t) for t in tomograms]
        if not chosen:
            raise TomoLayoutError("Choose at least one tomogram.")
        wrong = [t for t in chosen if not 0 <= t < n]
        if wrong:
            raise TomoLayoutError(f"Tomograms {wrong[:5]} don't exist; there are {n} (0 to {n - 1}).")
        self.projections_per_tomogram, self.n_tomograms, self.tomograms = per, n, chosen

        self._angles: tuple[NDArray[np.float64], str | None] | None = None
        if self.layout.angles_file is not None and self.layout.angles is not None:
            self._angles = read_angles(self.layout.angles_file, self.layout.angles, storage)
            if len(self._angles[0]) not in (per,) and len(self._angles[0]) < n * per:
                warnings.append(
                    f"'{Path(self.layout.angles_file).name}:{self.layout.angles}' has {len(self._angles[0])} values; "
                    f"it needs {per} (one tomogram) or {n * per} (all); angles not used."
                )
                self._angles = None

        metadata = {
            "tomo_layout": asdict(self.layout),
            "source_files": [f.name for f in self.files],
            "projections_per_tomogram": per,
            "tomograms": chosen,
        }
        super().__init__((len(chosen), per, *frame), dtype, (TIME, ANGLE, Y, X), metadata)
        self.warnings.extend(warnings)

    def parts(self, index: int) -> list[TomogramPart]:
        """Where the projections of time step `index` (tomogram `tomograms[index]`) are, in order."""
        start = self.tomograms[index] * self.projections_per_tomogram
        return self._parts(start, start + self.projections_per_tomogram)

    def _parts(self, start: int, stop: int) -> list[TomogramPart]:
        found = []
        file = int(np.searchsorted(self._starts, start, side="right")) - 1
        while start < stop:
            end = min(stop, int(self._starts[file + 1]))
            found.append(TomogramPart(file, start - int(self._starts[file]), end - int(self._starts[file])))
            start, file = end, file + 1
        return found

    def angles(self, index: int) -> tuple[NDArray[np.float64] | None, str | None]:
        """Rotation angles of time step `index` (one per projection) and their unit; None if unknown.

        From the angles file when the layout names one (its values are for one tomogram, or for the whole
        sequence), else from the files' own angles.
        """
        if self.layout.angles_file is not None:
            if self._angles is None:
                return None, None
            values, unit = self._angles
            per = self.projections_per_tomogram
            if len(values) == per:
                return values, unit
            start = self.tomograms[index] * per
            return values[start : start + per], unit
        pieces, unit = [], None
        for part in self.parts(index):
            with self.scan(part.file) as scan:
                if scan.angles is None:
                    return None, scan.angles_unit
                pieces.append(scan.angles[part.start : part.stop])
                unit = scan.angles_unit
        return np.concatenate(pieces), unit

    @contextmanager
    def scan(self, file: int) -> Iterator[TomoScan]:
        """File `files[file]`, opened if needed and kept open while the block runs.

        Raises:
            TomoLayoutError: If the file doesn't match the layout, the first file's frame shape/dtype or its count.
        """
        if not 0 <= file < len(self.files):
            raise IndexError(f"File {file} is out of range for {len(self.files)} files.")
        with self._lock:
            scan = self._scans.get(file)
            if scan is None:
                self._run_check(file)
                scan = TomoScan(self.files[file], self._scan_layout or self.layout, self._storage)
                projections = scan.projections
                # While counting (in __init__) there is no count to compare with yet.
                expected = self.counts[file] if hasattr(self, "counts") else projections.shape[0]
                frame, dtype = self._reference
                problem = None
                if projections.shape[1:] != frame or projections.dtype != dtype:
                    problem = (
                        f"has projections {projections.shape[1:]} {projections.dtype}, but {self.files[0].name} has "
                        f"{frame} {dtype}; every file must match."
                    )
                elif projections.shape[0] != expected:
                    problem = f"has {projections.shape[0]} projections, not {expected} as counted when opened."
                if problem:
                    scan.close()
                    raise TomoLayoutError(f"{self.files[file].name} {problem}")
                self._scans[file] = scan
            self._scans.move_to_end(file)
            self._users[file] = self._users.get(file, 0) + 1
            for old in list(self._scans)[: max(0, len(self._scans) - self._max_open)]:
                if not self._users.get(old):
                    self._scans.pop(old).close()
        try:
            yield scan
        finally:
            with self._lock:
                self._users[file] -= 1

    def _run_check(self, index: int) -> None:
        """`check` on a file the first time it is opened (raises to refuse it)."""
        if self._check is not None and index not in self._checked:
            self._check(self.files[index])
            self._checked.add(index)

    def _read(self, start: int, angles: int | range | list[int], rest: tuple[Any, ...]) -> NDArray[Any]:
        """Projections `start + angles` of the sequence (one int: one frame), reading each file's run at once."""
        if isinstance(angles, int):
            (part,) = self._parts(start + angles, start + angles + 1)
            with self.scan(part.file) as scan:
                return scan.projections[(part.start,) + rest]
        wanted = [start + a for a in angles]
        pieces = []
        i = 0
        while i < len(wanted):
            file = int(np.searchsorted(self._starts, wanted[i], side="right")) - 1
            end = int(self._starts[file + 1])
            j = i
            while j < len(wanted) and int(self._starts[file]) <= wanted[j] < end:
                j += 1
            local = [w - int(self._starts[file]) for w in wanted[i:j]]
            step = local[1] - local[0] if len(local) > 1 else 1
            is_range = step > 0 and local == list(range(local[0], local[-1] + 1, step))
            key = slice(local[0], local[-1] + 1, step) if is_range else local
            with self.scan(file) as scan:
                pieces.append(scan.projections[(key,) + rest])
            i = j
        if pieces:
            return np.concatenate(pieces)
        return np.empty((0, *self.shape[2:]), self.dtype)[(slice(None),) + rest]

    def __getitem__(self, key: Any) -> NDArray[Any]:
        first, rest = split_key(key, self.shape[0])
        angle_key, rest = (rest[0], rest[1:]) if rest else (slice(None), ())
        angles, _ = split_key(angle_key, self.projections_per_tomogram)
        steps = [first] if isinstance(first, int) else list(first)
        frames = [self._read(self.tomograms[t] * self.projections_per_tomogram, angles, rest) for t in steps]
        if isinstance(first, int):
            return frames[0]
        if frames:
            return np.stack(frames)
        shape = np.empty(self.shape[1:], self.dtype)[(angle_key,) + rest].shape
        return np.empty((0, *shape), self.dtype)

    def close(self) -> None:
        with self._lock:
            while self._scans:
                self._scans.popitem()[1].close()


def count_projections(
    files: Sequence[str | Path], layout: TomoLayout | None = None, storage: FileStore | None = None
) -> tuple[TomoLayout, list[int], tuple[int, ...], np.dtype[Any]]:
    """Projections in each file, reading structure only (no pixel data).

    Args:
        files: The files, in sequence order.
        layout: Where the parts are; detected in the first file when None. Angles are not read.
        storage: Read the files from here instead of the local disk.

    Returns:
        (layout used, projections per file, projection frame shape (y, x), dtype). Pass the counts to
        `open_tomo_series(counts=…)` to skip counting again.

    Raises:
        TomoLayoutError: If no layout is found, or a file's frame shape or dtype differs from the first file's.
    """
    if not files:
        raise PdXrayError("No files to count.")
    angles = None
    if layout is not None and layout.angles_file is not None:  # not needed to count
        angles = (layout.angles, layout.angles_file)
        layout = replace(layout, angles=None, angles_file=None)
    counts: list[int] = []
    frame: tuple[int, ...] = ()
    dtype: np.dtype[Any] = np.dtype(np.uint8)
    for file in files:
        with open_tomo_scan(file, layout, storage) as scan:
            layout = scan.layout
            shape, kind = scan.projections.shape, scan.projections.dtype
            if counts and (shape[1:] != frame or kind != dtype):
                raise TomoLayoutError(
                    f"{Path(file).name} has projections {shape[1:]} {kind}, but {Path(files[0]).name} has {frame} "
                    f"{dtype}; every file must match."
                )
            frame, dtype = shape[1:], kind
            counts.append(shape[0])
    assert layout is not None
    if angles is not None:
        layout = replace(layout, angles=angles[0], angles_file=angles[1])
    return layout, counts, frame, dtype


def open_tomo_series(
    files: Sequence[str | Path],
    layout: TomoLayout | None = None,
    storage: FileStore | None = None,
    max_open: int = 4,
    check: Callable[[Path], None] | None = None,
    *,
    projections_per_tomogram: int | None = None,
    n_tomograms: int | None = None,
    tomograms: Sequence[int] | None = None,
    counts: Sequence[int] | None = None,
) -> TomoSeries:
    """Open tomograms from projections spread over HDF5 files as one lazy (time, angle, y, x) dataset.

    The projections of all files, in file order, form one sequence; tomogram t is projections t·P to (t+1)·P - 1
    (P = `projections_per_tomogram`), so tomograms can span files. Default: each file is one tomogram.

    Args:
        files: The files, in sequence order (e.g. `…_prj0.h5`, `…_prj1.h5`, …).
        layout: Where the parts are, for every file. Detected in the first file when omitted.
        storage: Read the files from here instead of the local disk; paths are in it.
        max_open: Files kept open at once (each holds read buffers, e.g. on a NAS).
        check: Called with each file once, before it is first opened; raises to refuse it. The web server uses it to
            try each file in a separate process first, so a file that crashes the HDF5 library can't crash it.
        projections_per_tomogram: P. Default: the projections in one file (all files must hold the same number).
        n_tomograms: Tomograms in the sequence. Default: as many whole ones as the files hold; projections left over
            are not used (a warning says so).
        tomograms: The tomograms to put on the time axis, by number (0 … n_tomograms - 1). Default: all.
        counts: Projections in each file, if known (else every file is opened once to count them). A file whose
            count differs raises when read.

    Raises:
        TomoLayoutError: If no layout is given and none is detected, or the numbers don't fit the files.

    Example:
        >>> files = sorted(Path("exp").glob("*_prj*.h5"), key=lambda p: int(p.stem.rsplit("prj", 1)[1]))
        >>> with open_tomo_series(files, projections_per_tomogram=960, tomograms=[0, 10, 20]) as series:
        ...     frame = series[1, 100]  # tomogram 10, projection 100: (y, x)
        ...     angles, unit = series.angles(1)
    """
    return TomoSeries(
        files,
        layout,
        storage,
        max_open,
        check,
        projections_per_tomogram=projections_per_tomogram,
        n_tomograms=n_tomograms,
        tomograms=tomograms,
        counts=counts,
    )
