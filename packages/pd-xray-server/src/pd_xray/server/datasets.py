"""Datasets opened by the UI, with cached frames, pyramid levels and rendered tiles."""

import hashlib
import itertools
import json
import math
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pd_xray.core import CHANNEL, TIME, CancelToken, PdXrayError, Progress, X, Y, frame_axes
from pd_xray.io import Dataset, map_frames, open_dataset, open_sequence
from pd_xray.io import reference_files as named_files
from pd_xray.io.dataset import split_key
from pd_xray.processing import Pipeline
from pd_xray.processing.pipeline import Reference
from pd_xray.server.cache import LRUCache
from pd_xray.server.colormaps import COLORMAPS
from pd_xray.server.references import average_files, reference_files
from pd_xray.server.render import ImageFormat, encode, frame_stats, halve, histogram, level_count, to_uint8
from pd_xray.storage import Storage
from pd_xray.tomo import Output, TomoLayout, TomoSeries, flat_field_correct, open_tomo_series, sinogram

_KEEP_PIPELINES = 32  # registered preview pipelines kept; reference frames are shared through the cache


class NotFoundError(PdXrayError):
    """Raised for an unknown dataset or job id, or a tile outside the frame."""


ROW = "row"


class SinogramView(Dataset):
    """The sinograms of a tomography series for display: frame (time, row) is detector row `row` of every
    projection of that tomogram, (angle, x). Read when indexed, one row per projection.

    The viewer needs the image axes named ("y", "x"), so axes are (time, row, y, x) with y = angle; `metadata`
    says so ("image_axes"). With `flat`, sinograms are flat/dark-corrected (float32).
    """

    def __init__(
        self,
        series: TomoSeries,
        dark: NDArray[Any] | None = None,
        flat: NDArray[Any] | None = None,
        output: Output = "transmission",
    ) -> None:
        self.series, self._dark, self._flat, self._output = series, dark, flat, output
        steps, angles, height, width = series.shape
        dtype = np.dtype(np.float32) if flat is not None else series.dtype
        metadata = {**series.metadata, "image_axes": ["angle", "x"]}
        super().__init__((steps, height, angles, width), dtype, (TIME, ROW, Y, X), metadata)
        self.warnings = list(series.warnings)

    def _sinogram(self, time: int, row: int) -> NDArray[Any]:
        return sinogram(self.series, row, time=time, dark=self._dark, flat=self._flat, output=self._output)

    def __getitem__(self, key: Any) -> NDArray[Any]:
        key = key if isinstance(key, tuple) else (key,)
        if Ellipsis in key:
            at = key.index(Ellipsis)
            key = key[:at] + (slice(None),) * (self.ndim - len(key) + 1) + key[at + 1 :]
        key = key + (slice(None),) * (self.ndim - len(key))
        selected = [split_key(k, n)[0] for k, n in zip(key[:2], self.shape[:2], strict=True)]
        indices = [[s] if isinstance(s, int) else list(s) for s in selected]
        kept = [len(i) for s, i in zip(selected, indices, strict=True) if not isinstance(s, int)]
        frames = [self._sinogram(t, r) for t, r in itertools.product(*indices)]
        stacked = np.stack(frames) if frames else np.empty((0, *self.shape[2:]), self.dtype)
        return np.asarray(stacked.reshape(*kept, *self.shape[2:])[(slice(None),) * len(kept) + key[2:]])

    def close(self) -> None:
        """Does nothing: the series belongs to its own open dataset."""


def jsonable(value: Any) -> Any:
    """Convert metadata values (NumPy scalars/arrays, bytes, paths, …) to JSON-compatible Python values."""
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


@dataclass(frozen=True)
class OpenDataset:
    """A dataset opened through the server.

    Attributes:
        id: Server-assigned id used in URLs.
        path: File, or directory for a file sequence. On a connection: its path from the connection's root, starting
            with "/".
        dataset: The lazy dataset.
        options: How it was opened (`dataset`, `pattern`, `connection`), so the UI can show and repeat it.
        folder: Where relative references start: the sequence's folder, or the file's.
        storage: The connection's storage for a remote dataset, else None.
    """

    id: str
    path: Path
    dataset: Dataset
    options: dict[str, Any]
    folder: Path
    storage: Storage | None = None

    @property
    def frame_axes(self) -> tuple[str, ...]:
        return frame_axes(self.dataset.axes)

    @property
    def frame_shape(self) -> tuple[int, ...]:
        """Lengths of the frame axes (the slider ranges)."""
        return self.dataset.shape[: len(self.frame_axes)]

    @property
    def height_width(self) -> tuple[int, int]:
        n = len(self.frame_axes)
        return self.dataset.shape[n], self.dataset.shape[n + 1]


class DatasetStore:
    """Open datasets by id, plus a shared size-bounded cache for display data. Thread-safe."""

    def __init__(self, cache_bytes: int, tile_size: int, roots: Sequence[Path]) -> None:
        self.tile_size = tile_size
        self.roots = tuple(roots)
        self.cache = LRUCache(cache_bytes)
        self._open: dict[str, OpenDataset] = {}
        # Pipelines registered for previews: id -> (dataset id, resolved pipeline), most recent last.
        self._pipelines: OrderedDict[str, tuple[str, Pipeline]] = OrderedDict()
        # Corrected tomography views: id -> (raw dataset id, dark, flat, output), for their sinograms.
        self._corrections: dict[str, tuple[str, NDArray[Any] | None, NDArray[Any], Output]] = {}
        self._lock = threading.Lock()

    def open(
        self,
        path: Path,
        dataset: str | None = None,
        pattern: str | None = None,
        axes: Sequence[str] | None = None,
        storage: Storage | None = None,
        connection: str | None = None,
    ) -> OpenDataset:
        """Open a file, or a directory as a file sequence.

        Args:
            path: Resolved file or directory, or a path on `storage` starting with "/".
            dataset: HDF5 dataset path inside the file.
            pattern: Glob pattern for a directory, e.g. "*_img.tif". Defaults to "*".
            axes: Axis names overriding the detected ones.
            storage: Read from this connection's storage (lazily: only the bytes needed) instead of the disk.
            connection: The connection's id, recorded in `options`.

        Raises:
            PdXrayError: If the file can't be opened as given (reasons in the message).
        """
        is_dir = storage.stat(str(path)).is_dir if storage is not None else path.is_dir()
        if is_dir:
            if dataset is not None:
                raise PdXrayError("'dataset' applies to HDF5 files, not to folders.")
            opened: Dataset = open_sequence(path, pattern or "*", axes, storage)
            options: dict[str, Any] = {"pattern": pattern or "*"}
        else:
            if pattern is not None:
                raise PdXrayError("'pattern' applies to folders (file sequences), not to single files.")
            options = {} if dataset is None else {"dataset": dataset}
            try:
                opened = open_dataset(path, axes, storage, **options)
            except TypeError:
                raise PdXrayError(f"'dataset' applies to HDF5 files, not to '{path.name}'.") from None
        if connection is not None:
            options["connection"] = connection
        folder = path if is_dir else path.parent
        return self._add(OpenDataset(uuid.uuid4().hex[:12], path, opened, options, folder, storage))

    def open_tomo(
        self,
        files: Sequence[Path],
        layout: TomoLayout | None = None,
        storage: Storage | None = None,
        connection: str | None = None,
        check: Callable[[Path, TomoLayout | None], None] | None = None,
        structure: dict[str, Any] | None = None,
    ) -> OpenDataset:
        """Open tomography scans (one HDF5 file per time step) as one (time, angle, y, x) dataset. Files after the
        first are opened when first read.

        Args:
            files: Resolved files in time order, or paths on `storage` starting with "/".
            layout: Where the scan parts are in each file; detected in the first file when None.
            storage: Read from this connection's storage instead of the disk.
            connection: The connection's id, recorded in `options`.
            structure: `open_tomo_series` keywords: projections_per_tomogram, n_tomograms, tomograms, counts.
            check: Called with each file and the layout (None: still to be detected) before the file is first
                opened; raises to refuse it (the server tries files in a separate process first).

        Raises:
            TomoLayoutError: If no layout is given and none is detected.
        """
        series: TomoSeries | None = None

        def check_file(file: Path) -> None:
            if check is not None:
                check(file, series.layout if series is not None else layout)

        series = open_tomo_series(files, layout, storage, check=check_file, **(structure or {}))
        options: dict[str, Any] = {
            "tomo": {
                "files": [str(f) for f in files],
                "layout": asdict(series.layout),
                "projections_per_tomogram": series.projections_per_tomogram,
                "n_tomograms": series.n_tomograms,
                "tomograms": series.tomograms,
                "counts": series.counts,
            }
        }
        if connection is not None:
            options["connection"] = connection
        folder = files[0].parent
        path = files[0] if len(files) == 1 else folder  # what the UI shows as the dataset's name
        return self._add(OpenDataset(uuid.uuid4().hex[:12], path, series, options, folder, storage))

    def tomo_scan(self, entry: OpenDataset, index: int) -> dict[str, Any]:
        """JSON description of time step `index` of a tomography dataset: its tomogram, the files and projections it
        is read from, angles, and the darks/flats and single values of its first file (opened if needed)."""
        series = entry.dataset
        if not isinstance(series, TomoSeries):
            raise PdXrayError(f"'{entry.path.name}' was not opened as a tomography scan.")
        if not 0 <= index < len(series.tomograms):
            raise PdXrayError(f"Time step {index} is out of range for {len(series.tomograms)} tomograms.")
        parts = series.parts(index)
        angles, unit = series.angles(index)
        with series.scan(parts[0].file) as scan:
            return {
                "tomogram": series.tomograms[index],
                "n_tomograms": series.n_tomograms,
                "file": str(scan.path),
                "name": scan.path.name,
                "parts": [
                    {
                        "file": series.files[p.file].name,
                        "start": p.start,
                        "stop": p.stop,
                        "count": series.counts[p.file],
                    }
                    for p in parts
                ],
                "layout": asdict(series.layout),
                "projections": series.projections_per_tomogram,
                "darks": 0 if scan.darks is None else scan.darks.shape[0],
                "flats": 0 if scan.flats is None else scan.flats.shape[0],
                "angles": None if angles is None else jsonable(angles),
                "angles_unit": unit,
                "scalars": {name: {"value": jsonable(v), "unit": u} for name, (v, u) in scan.scalars.items()},
                "warnings": [*series.warnings, *scan.warnings],
            }

    def tomo_corrected(
        self,
        entry: OpenDataset,
        dark: NDArray[Any] | None,
        flat: NDArray[Any],
        output: Output,
        settings: dict[str, Any],
    ) -> OpenDataset:
        """A flat/dark-corrected view of a tomography dataset, as a new open dataset (float32, same axes). Frames are
        corrected when read; the raw dataset is unchanged. `settings` (files, output) are kept in its options."""
        if not isinstance(entry.dataset, TomoSeries):
            raise PdXrayError(f"'{entry.path.name}' was not opened as a tomography scan.")
        corrected = map_frames(entry.dataset, lambda frame: flat_field_correct(frame, dark, flat, output))
        options = {**entry.options, "tomo_correction": {**settings, "source": entry.id}}
        added = self._add(
            OpenDataset(uuid.uuid4().hex[:12], entry.path, corrected, options, entry.folder, entry.storage)
        )
        with self._lock:
            self._corrections[added.id] = (entry.id, dark, flat, output)
        return added

    def tomo_sinograms(self, entry: OpenDataset) -> OpenDataset:
        """The sinograms of a tomography dataset (raw, or a corrected view from `tomo_corrected`), as a new open
        dataset with frame axes (time, row); see `SinogramView`. Nothing is read until a frame is shown."""
        with self._lock:
            correction = self._corrections.get(entry.id)
        if correction is not None:
            raw_id, dark, flat, output = correction
            series = self.get(raw_id).dataset
            if not isinstance(series, TomoSeries):
                raise PdXrayError(f"'{entry.path.name}' is not a tomography scan.")
            view = SinogramView(series, dark, flat, output)
        elif isinstance(entry.dataset, TomoSeries):
            view = SinogramView(entry.dataset)
        else:
            raise PdXrayError(f"'{entry.path.name}' was not opened as a tomography scan.")
        options = {**entry.options, "tomo_sinograms": {"source": entry.id}}
        return self._add(OpenDataset(uuid.uuid4().hex[:12], entry.path, view, options, entry.folder, entry.storage))

    def _add(self, entry: OpenDataset) -> OpenDataset:
        with self._lock:
            self._open[entry.id] = entry
        return entry

    def get(self, dataset_id: str) -> OpenDataset:
        """The open dataset with this id.

        Raises:
            NotFoundError: If no such dataset is open.
        """
        with self._lock:
            entry = self._open.get(dataset_id)
        if entry is None:
            raise NotFoundError(f"No open dataset with id '{dataset_id}'. It may have been closed.")
        return entry

    def list(self) -> list[OpenDataset]:
        with self._lock:
            return list(self._open.values())

    def close(self, dataset_id: str) -> None:
        """Close a dataset and drop its cached data.

        Raises:
            NotFoundError: If no such dataset is open.
        """
        with self._lock:
            entry = self._open.pop(dataset_id, None)
            self._corrections.pop(dataset_id, None)
        if entry is None:
            raise NotFoundError(f"No open dataset with id '{dataset_id}'.")
        self.cache.discard(lambda key: isinstance(key, tuple) and key[1] == dataset_id)
        with self._lock:
            for pipeline_id in [p for p, (owner, _) in self._pipelines.items() if owner == dataset_id]:
                del self._pipelines[pipeline_id]
        entry.dataset.close()

    def close_all(self) -> None:
        for entry in self.list():
            self.close(entry.id)

    def info(self, entry: OpenDataset) -> dict[str, Any]:
        """JSON description of an open dataset for the UI."""
        ds = entry.dataset
        height, width = entry.height_width
        return {
            "id": entry.id,
            "path": str(entry.path),
            "name": entry.path.name,
            "location": str(entry.path) if entry.storage is None else f"{entry.storage.url}{entry.path}",
            "options": entry.options,
            "shape": list(ds.shape),
            "dtype": str(ds.dtype),
            "axes": list(ds.axes),
            "frame_axes": list(entry.frame_axes),
            "frame_shape": list(entry.frame_shape),
            "height": height,
            "width": width,
            "channels": ds.shape[-1] if ds.axes[-1] == CHANNEL else 1,
            "levels": level_count(height, width, self.tile_size),
            "tile_size": self.tile_size,
            "nbytes": ds.nbytes,
            "metadata": jsonable(ds.metadata),
            "warnings": list(ds.warnings),
        }

    @staticmethod
    def parse_frame(entry: OpenDataset, frame: str) -> tuple[int, ...]:
        """Frame index from its URL form: comma-separated indices, one per frame axis ("12", "3,40"); "-" if none.

        Raises:
            PdXrayError: If the index is malformed or out of range.
        """
        shape = entry.frame_shape
        try:
            index = () if frame == "-" else tuple(int(part) for part in frame.split(","))
        except ValueError:
            raise PdXrayError(f"Frame index '{frame}' must be comma-separated integers.") from None
        if len(index) != len(shape) or any(not 0 <= i < n for i, n in zip(index, shape, strict=True)):
            axes = ", ".join(f"{a} < {n}" for a, n in zip(entry.frame_axes, shape, strict=True)) or "none ('-')"
            raise PdXrayError(f"Frame index '{frame}' doesn't fit the frame axes ({axes}).")
        return index

    def frame(self, entry: OpenDataset, index: tuple[int, ...], pipeline: str | None = None) -> NDArray[Any]:
        """One frame, (y, x) or (y, x, channel): native dtype, or float32 processed by a registered pipeline. Cached
        and read-only."""
        if pipeline is not None:
            return self.process(entry, index, pipeline)[0]

        def read() -> NDArray[Any]:
            array = np.asarray(entry.dataset[index] if index else entry.dataset[...])
            array.flags.writeable = False
            return array

        result: NDArray[Any] = self.cache.get_or_compute(("frame", entry.id, index), read)
        return result

    def register_pipeline(self, entry: OpenDataset, steps: Sequence[Any], cancel: CancelToken | None = None) -> str:
        """Validate pipeline steps, load their references, and return an id for previews of this dataset.

        Args:
            entry: Dataset; relative reference paths are relative to its folder.
            steps: Steps as in a pipeline file: [{"op", "params", "enabled"}].
            cancel: Optional cancel token for loading references.

        Raises:
            PdXrayError: For invalid steps or references (the message names the step).
        """
        pipeline = Pipeline.from_dict({"pd_xray_pipeline": 1, "steps": steps})
        text = json.dumps([entry.id, pipeline.to_dict()], sort_keys=True)
        pipeline_id = hashlib.sha256(text.encode()).hexdigest()[:16]
        with self._lock:
            if pipeline_id in self._pipelines:
                self._pipelines.move_to_end(pipeline_id)
                return pipeline_id
        resolved = pipeline.resolve(lambda reference: self.reference(reference, entry, cancel))
        with self._lock:
            self._pipelines[pipeline_id] = (entry.id, resolved)
            while len(self._pipelines) > _KEEP_PIPELINES:
                self._pipelines.popitem(last=False)
        return pipeline_id

    def reference(self, reference: Reference, entry: OpenDataset, cancel: CancelToken | None = None) -> NDArray[Any]:
        """Averaged reference frame (see `references.py`) for a dataset: relative paths start at its folder; a remote
        dataset's references are on its connection. Cached until a file changes."""
        storage = entry.storage
        if storage is None:
            files = reference_files(reference, entry.folder, self.roots)
            changed: tuple[Any, ...] = tuple(f.stat().st_mtime_ns for f in files)
        else:
            files = named_files(reference, entry.folder, storage)
            changed = tuple((e.size, e.modified) for e in (storage.stat(str(f)) for f in files))
        key = ("reference", entry.options.get("connection"), tuple(files), changed)

        def load() -> NDArray[Any]:
            array = average_files(files, cancel, storage)
            array.flags.writeable = False
            return array

        result: NDArray[Any] = self.cache.get_or_compute(key, load)
        return result

    def process(
        self, entry: OpenDataset, index: tuple[int, ...], pipeline: str, cancel: CancelToken | None = None
    ) -> tuple[NDArray[Any], tuple[tuple[str, float], ...]]:
        """A frame processed by a registered pipeline, with the seconds each step took. Cached.

        Raises:
            NotFoundError: If the pipeline id is unknown (expired).
            OperationCancelledError: If `cancel` is cancelled between steps.
        """
        with self._lock:
            registered = self._pipelines.get(pipeline)
        if registered is None or registered[0] != entry.id:
            raise NotFoundError("This preview expired; show the processed view again to recompute it.")
        resolved = registered[1]

        def compute() -> tuple[NDArray[Any], tuple[tuple[str, float], ...]]:
            timings: list[tuple[str, float]] = []
            step, started = "", time.perf_counter()

            def progress(update: Progress) -> None:  # called before each step and at the end
                nonlocal step, started
                now = time.perf_counter()
                if step:
                    timings.append((step, now - started))
                step, started = update.message, now

            array = resolved(self.frame(entry, index), progress, cancel)
            array.flags.writeable = False
            return array, tuple(timings)

        result: tuple[NDArray[Any], tuple[tuple[str, float], ...]] = self.cache.get_or_compute(
            ("processed", entry.id, index, pipeline), compute
        )
        return result

    def preview(
        self, entry: OpenDataset, index: tuple[int, ...], steps: Sequence[Any], cancel: CancelToken | None = None
    ) -> dict[str, Any]:
        """Process one frame for display and describe the result, so the UI can request its tiles.

        Returns:
            {"pipeline" (id for tile/stats requests), "height", "width", "levels", "stats", "timings": [{"op",
            "seconds"}]}. Cached results come back with the timings of their first computation.
        """
        pipeline = self.register_pipeline(entry, steps, cancel)
        array, timings = self.process(entry, index, pipeline, cancel)
        return {
            "pipeline": pipeline,
            "height": array.shape[0],
            "width": array.shape[1],
            "levels": level_count(array.shape[0], array.shape[1], self.tile_size),
            "stats": self.stats(entry, index, pipeline),
            "timings": [{"op": op, "seconds": seconds} for op, seconds in timings],
        }

    def level(
        self, entry: OpenDataset, index: tuple[int, ...], level: int, pipeline: str | None = None
    ) -> NDArray[Any]:
        """Pyramid level of a frame: as `frame` at level 0, float32 above (each the halved level below). Cached and
        read-only."""
        if level == 0:
            return self.frame(entry, index, pipeline)

        def shrink() -> NDArray[Any]:
            array = halve(self.level(entry, index, level - 1, pipeline))
            array.flags.writeable = False
            return array

        result: NDArray[Any] = self.cache.get_or_compute(("level", entry.id, index, pipeline, level), shrink)
        return result

    def stats(self, entry: OpenDataset, index: tuple[int, ...], pipeline: str | None = None) -> dict[str, float]:
        """Display statistics of a full-resolution frame (see `render.frame_stats`). Cached."""
        result: dict[str, float] = self.cache.get_or_compute(
            ("stats", entry.id, index, pipeline), lambda: frame_stats(self.frame(entry, index, pipeline))
        )
        return result

    def histogram(
        self,
        entry: OpenDataset,
        index: tuple[int, ...],
        bins: int = 256,
        low: float | None = None,
        high: float | None = None,
        pipeline: str | None = None,
    ) -> dict[str, Any]:
        """Histogram of a full-resolution frame over [low, high] (default: the frame's min and max). Cached.

        Returns:
            {"low", "high", "counts"}: `bins` pixel counts in equal bins.

        Raises:
            PdXrayError: For fewer than 2 or more than 4096 bins.
        """
        if not 2 <= bins <= 4096:
            raise PdXrayError(f"Histogram bins must be 2 to 4096, got {bins}.")
        if low is None or high is None:
            stats = self.stats(entry, index, pipeline)
            low = stats["min"] if low is None else low
            high = stats["max"] if high is None else high
        lo, hi = low, high
        counts: list[int] = self.cache.get_or_compute(
            ("histogram", entry.id, index, pipeline, bins, lo, hi),
            lambda: histogram(self.frame(entry, index, pipeline), bins, lo, hi),
        )
        return {"low": lo, "high": hi, "counts": counts}

    def tile(
        self,
        entry: OpenDataset,
        index: tuple[int, ...],
        level: int,
        column: int,
        row: int,
        fmt: ImageFormat,
        vmin: float | None = None,
        vmax: float | None = None,
        cmap: str = "grey",
        pipeline: str | None = None,
        tone: str | None = None,
    ) -> bytes:
        """Encoded 8-bit tile. Contrast limits default to the frame's automatic ones (`stats` low/high). Cached.

        `cmap` names a table in `COLORMAPS`. It applies to single-channel frames; colour frames are shown as they are.
        `pipeline` (from `preview`) shows the processed frame instead of the original. `tone` (from
        `render.parse_tone`) adjusts tones between vmin and vmax.

        Raises:
            NotFoundError: If the level or tile lies outside the frame, or the pipeline expired.
            PdXrayError: For an unknown colour map.
        """
        if cmap not in COLORMAPS:
            raise PdXrayError(f"Unknown colour map '{cmap}'. Known: {', '.join(COLORMAPS)}.")
        height, width = entry.height_width if pipeline is None else self.frame(entry, index, pipeline).shape[:2]
        levels = level_count(height, width, self.tile_size)
        if not 0 <= level < levels:
            raise NotFoundError(f"Level {level} doesn't exist; levels are 0 to {levels - 1}.")
        size, factor = self.tile_size, 2**level
        if not (0 <= row < math.ceil(height / factor / size) and 0 <= column < math.ceil(width / factor / size)):
            raise NotFoundError(f"Tile ({column}, {row}) is outside level {level}.")
        if vmin is None or vmax is None:
            stats = self.stats(entry, index, pipeline)
            vmin = stats["low"] if vmin is None else vmin
            vmax = stats["high"] if vmax is None else vmax

        def render() -> bytes:
            data = self.level(entry, index, level, pipeline)
            image = to_uint8(data[row * size : (row + 1) * size, column * size : (column + 1) * size], vmin, vmax, tone)
            if image.ndim == 2 and cmap != "grey":
                image = COLORMAPS[cmap][image]
            return encode(image, fmt)

        key = ("tile", entry.id, index, pipeline, level, column, row, fmt, vmin, vmax, cmap, tone)
        result: bytes = self.cache.get_or_compute(key, render)
        return result
