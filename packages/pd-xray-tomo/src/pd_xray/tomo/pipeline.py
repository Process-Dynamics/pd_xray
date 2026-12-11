"""Reconstruct a series of tomograms from one raw scan into an OME-Zarr store, with preview images.

The steps of `examples/pd-xray-tomo/reconstruction_series.ipynb`, without the plots, for many time steps:

1. Open the scan (`open_tomo_scan`, through a storage such as the NAS: only the bytes needed are read).
2. Once: averaged dark (+ read noise) and flat from the chosen frames; bad detector pixels (`find_defects`).
3. Per tomogram (projections n·P to (n+1)·P - 1 of the scan, then `projections_used` of those):
   row bands (`find_projection_defects`), centre of rotation (mirror method on a block of middle rows, after the same
   preprocessing), then slab by slab: `reconstruct_rows` (defects, zingers, flat/dark, flux, Paganin, rings, padding,
   FBP) and `OmeZarrWriter.write`. Previews are collected on the way and saved as TIFF when the tomogram is done.
4. The value range (raw uint16 0 and 65535) is fixed for the whole series: given, taken from the store being resumed,
   or measured on the first tomogram.
5. An existing store is continued only if it holds the same tomograms (time_steps) with the same shape and value
   range: finished tomograms are skipped, never written again. Other time steps go to another zarr_path. overwrite
   replaces the store.

Memory stays near one slab (rows x angles x width of projections, rows x width² of slices), however long the scan.
`plan_series` checks everything and estimates size and time without writing anything (a dry run).
"""

import dataclasses
import io
import json
import logging
import math
import posixpath
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pd_xray.core import CancelToken, PdXrayError, Progress, ProgressCallback, import_optional
from pd_xray.io.formats import FileStore
from pd_xray.io.omezarr import OmeZarrWriter, WritableStore, open_omezarr, write_file
from pd_xray.tomo.preprocessing import (
    Corrections,
    find_defects,
    find_projection_defects,
    prepare_block,
    row_margin,
)
from pd_xray.tomo.previews import outside_cylinder, render_cutaway
from pd_xray.tomo.reconstruction import AngleUnit, find_centre, reconstruct_rows, remove_rings
from pd_xray.tomo.references import mean_frames
from pd_xray.tomo.scans import TomoScan, open_tomo_scan

__all__ = [
    "SeriesConfig",
    "SeriesPlan",
    "parse_slice",
    "parse_time_steps",
    "plan_series",
    "reconstruct_series",
]

logger = logging.getLogger(__name__)

# Sections of a config file (YAML): only for grouping, every key is a `SeriesConfig` field.
SECTIONS = ("input", "output", "series", "references", "corrections", "reconstruction", "previews")
# Stored size / uint16 size (all levels) measured on 067 (13 GB for 2016³ with 3 levels); data-dependent.
STORED_RATIO = 0.75


@dataclass(frozen=True)
class SeriesConfig:
    """Everything a series reconstruction needs. Fields without a default must be given (they change the data).

    Attributes:
        scan_file: The raw scan (HDF5: projections, darks, flats, angles), path in the input storage.
        zarr_path: Output OME-Zarr store, path in the output storage, e.g. "067/recon/067.zarr".
        projections_per_tomogram: P: projections of one tomogram; None: all projections of the file are one.
        time_steps: Which tomograms (0 = the first P projections): "all", "4", "0,3,9", or "start:step:stop"
            (stop included: "1:5:11" is 1, 6, 11; "2:7" is 2 to 7).
        projections_used: Projections of each tomogram to use, as a Python slice: ":" all, "1:" without the first.
        dark_frames, flat_frames: Reference frames to average, as Python slices (e.g. "2:" drops 2 bad ones), counted
            over all reference files in order.
        angle_unit: "degree" or "radian", of the scan's angles.
        detector_max: Detector full scale (counts), for saturated pixels.
        pixel_defects: Find bad pixels from the references and fill them.
        projection_defects: Find row bands in each tomogram's projections and fill them.
        zinger_k: Zinger threshold in Poisson sigmas (5 is safe); None: off.
        read_noise: Add the darks' temporal std to the zinger sigma.
        air_columns: Detector column ranges [start, stop) that see only air, for flux normalisation; empty: off.
        paganin_px: Paganin width in pixels; 0: plain -ln T.
        rings: Ring removal parameters, e.g. {"decNum": 4, "wname": "db10", "sigma": 1.5}; None: off.
        pad: Columns padded on each side of the sinograms before FBP.
        filter: FBP filter, e.g. "shepp-logan", "ram-lak".
        cutoff: FBP filter cutoff (1: none).
        centre_offset: Centre of rotation offset in pixels for every tomogram; None: found for each.
        voxel_size_um: Pixel size in micrometres (stored with the volume).
        value_range: (low, high) values (1/pixel) stored as raw 0 and 65535, the same for the series; None: from the
            first tomogram (0.001 / 99.999 percentiles of three bands of slices, widened by `range_margin`).
        dark_files, flat_files: Where the darks / flats are, paths in the input storage: one HDF5 file, a folder (all
            its .h5/.hdf5 files, in natural name order) or a list of files; None: in `scan_file`.
        dark_dataset, flat_dataset: Their dataset in those files; None: the same name as in `scan_file`.
        preview_path: Folder for preview TIFFs in the output storage; None: "<zarr_path without .zarr>_previews";
            "" for none.
        preview_view: (elevation, azimuth) of the 3D preview, degrees.
        preview_radius_um: Radius of the shown cylinder; None: half the width minus the centre offset.
        preview_step: Binning of the volume for the 3D preview (display only).
        centre_rows: Rows averaged to find the centre.
        slab_rows: Rows reconstructed at once (128 matches the chunks: each slab is written at once).
        range_margin: Fraction of the measured range added on each side (automatic value range).
        levels: Extra resolution levels in the store (½, ¼, …), for viewing.
        workers: Chunks compressed and written in parallel.
        overwrite: Write over an existing store (finished time steps are redone).
        resume: Continue an existing store written with the same time_steps and settings: finished time steps are
            skipped (kept unchanged). A store with other tomograms is never changed: use another zarr_path.
    """

    scan_file: str
    zarr_path: str
    projections_per_tomogram: int | None
    time_steps: str
    projections_used: str
    dark_frames: str
    flat_frames: str
    angle_unit: AngleUnit
    detector_max: int
    pixel_defects: bool
    projection_defects: bool
    zinger_k: float | None
    read_noise: bool
    air_columns: tuple[tuple[int, int], ...]
    paganin_px: float
    rings: Mapping[str, Any] | None
    pad: int
    filter: str
    cutoff: float
    centre_offset: float | None
    voxel_size_um: float
    value_range: tuple[float, float] | None
    dark_files: str | list[str] | None = None
    flat_files: str | list[str] | None = None
    dark_dataset: str | None = None
    flat_dataset: str | None = None
    preview_path: str | None = None
    preview_view: tuple[float, float] = (25.0, -60.0)
    preview_radius_um: float | None = None
    preview_step: int = 4
    centre_rows: int = 16
    slab_rows: int = 128
    range_margin: float = 0.25
    levels: int = 3
    workers: int = 8
    overwrite: bool = False
    resume: bool = True

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SeriesConfig":
        """From a (YAML) mapping: fields at the top level or inside the sections in `SECTIONS`.

        Raises:
            PdXrayError: Listing every unknown or missing key.
        """
        flat: dict[str, Any] = {}
        for key, value in data.items():
            if key in SECTIONS and isinstance(value, Mapping):
                flat.update(value)
            else:
                flat[key] = value
        names = {f.name: f for f in dataclasses.fields(cls)}
        unknown = sorted(set(flat) - set(names))
        missing = sorted(n for n, f in names.items() if f.default is dataclasses.MISSING and n not in flat)
        if unknown or missing:
            raise PdXrayError(
                "Config: "
                + "; ".join(
                    part
                    for part in (
                        f"unknown keys {', '.join(unknown)}" if unknown else "",
                        f"missing keys {', '.join(missing)}" if missing else "",
                    )
                    if part
                )
                + "."
            )
        if flat.get("air_columns") is not None:
            flat["air_columns"] = tuple((int(a), int(b)) for a, b in flat["air_columns"])
        for key in ("value_range", "preview_view"):
            if flat.get(key) is not None:
                flat[key] = tuple(float(v) for v in flat[key])
        config = cls(**flat)
        config.validate()
        return config

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly copy (stored with the volume)."""
        result = dataclasses.asdict(self)
        result["rings"] = None if self.rings is None else dict(self.rings)
        plain: dict[str, Any] = json.loads(json.dumps(result))
        return plain

    @property
    def previews(self) -> str:
        """The preview folder ("" for none)."""
        if self.preview_path is not None:
            return self.preview_path.rstrip("/")
        stem = self.zarr_path.rstrip("/")
        return (stem[: -len(".zarr")] if stem.endswith(".zarr") else stem) + "_previews"

    def validate(self) -> None:
        """Check values that need no data.

        Raises:
            PdXrayError: Naming the first wrong value.
        """
        for name in ("projections_used", "dark_frames", "flat_frames"):
            if (parse_slice(getattr(self, name)).step or 1) < 1:
                raise PdXrayError(f"{name} must step forwards, got '{getattr(self, name)}'.")
        if self.angle_unit not in ("degree", "radian"):
            raise PdXrayError(f"angle_unit must be 'degree' or 'radian', got {self.angle_unit!r}.")
        if self.projections_per_tomogram is not None and self.projections_per_tomogram < 2:
            raise PdXrayError("projections_per_tomogram must be at least 2 (or null for the whole file).")
        if self.value_range is not None and not (
            len(self.value_range) == 2 and self.value_range[1] > self.value_range[0]
        ):
            raise PdXrayError(f"value_range must be [low, high] with high > low, got {self.value_range}.")
        if any(not 0 <= a < b for a, b in self.air_columns):
            raise PdXrayError(
                f"air_columns must be [start, stop] pairs with 0 <= start < stop, got {self.air_columns}."
            )
        for name in ("slab_rows", "centre_rows", "preview_step", "workers", "detector_max", "voxel_size_um"):
            if not getattr(self, name) > 0:
                raise PdXrayError(f"{name} must be positive, got {getattr(self, name)}.")
        if self.pad < 0 or self.paganin_px < 0 or self.levels < 0 or self.range_margin < 0:
            raise PdXrayError("pad, paganin_px, levels and range_margin can't be negative.")
        for name in ("dark_files", "flat_files"):
            value = getattr(self, name)
            if value is not None and not (isinstance(value, str) or (isinstance(value, list) and value)):
                raise PdXrayError(f"{name} must be a file or folder path, or a list of files, got {value!r}.")
        if self.slab_rows % self.preview_step:
            raise PdXrayError(f"slab_rows ({self.slab_rows}) must be a multiple of preview_step ({self.preview_step}).")


def parse_slice(text: str) -> slice:
    """Python slice text ("1:", ":", "2:-1", "::2", "5") -> slice. A single number selects only that index."""
    try:
        parts = [int(p) if p.strip() else None for p in str(text).split(":")]
    except ValueError:
        raise PdXrayError(f"Expected a slice such as '1:' or '2:-1', got '{text}'.") from None
    if len(parts) == 1 and parts[0] is not None:
        return slice(parts[0], None if parts[0] == -1 else parts[0] + 1)
    if not 2 <= len(parts) <= 3:
        raise PdXrayError(f"Expected a slice such as '1:' or '2:-1', got '{text}'.")
    return slice(*parts)


def parse_time_steps(spec: str, available: int) -> list[int]:
    """Tomogram numbers from "all", "4", "0,3,9" or "start:step:stop" / "start:stop" (stop included, like MATLAB).

    Raises:
        PdXrayError: If the text is malformed, selects nothing, or a number is not in 0 … available - 1.
    """
    text = str(spec).strip().lower()
    try:
        if text == "all":
            steps = list(range(available))
        elif ":" in text:
            parts = [int(p) for p in text.split(":")]
            if len(parts) == 2:
                start, step, stop = parts[0], 1, parts[1]
            elif len(parts) == 3:
                start, step, stop = parts
            else:
                raise ValueError
            if step < 1:
                raise PdXrayError(f"time_steps: the step must be at least 1, got '{spec}'.")
            steps = list(range(start, stop + 1, step))
        else:
            steps = [int(p) for p in text.split(",")]
    except ValueError:
        raise PdXrayError(f"time_steps: use 'all', '4', '0,3,9' or 'start:step:stop', got '{spec}'.") from None
    if not steps:
        raise PdXrayError(f"time_steps '{spec}' selects no tomogram.")
    wrong = [s for s in steps if not 0 <= s < available]
    if wrong:
        raise PdXrayError(f"time_steps '{spec}': tomograms {wrong} don't exist (the scan has 0 to {available - 1}).")
    if len(set(steps)) != len(steps):
        raise PdXrayError(f"time_steps '{spec}' repeats tomograms.")
    return steps


@dataclass
class _Series:
    """The scan and what the config selects from it."""

    scan: TomoScan
    projections: Any  # scan.projections (or a timed wrapper of it, in the benchmark)
    per_tomogram: int
    available: int
    tomograms: list[int]
    height: int
    width: int
    darks: Any = None  # (frame, y, x) dark frames, from the scan or other files; None: no darks
    flats: Any = None
    sources: dict[str, str] = field(default_factory=dict)  # where the darks / flats come from, for the report
    opened: list[Any] = field(default_factory=list)  # datasets of other files, closed with `close`

    def close(self) -> None:
        for dataset in self.opened:
            dataset.close()
        self.scan.close()

    def used(self, config: SeriesConfig, number: int) -> slice:
        """Absolute projection indices of tomogram `number`."""
        r = range(number * self.per_tomogram, (number + 1) * self.per_tomogram)[parse_slice(config.projections_used)]
        if len(r) < 2:
            raise PdXrayError(f"projections_used '{config.projections_used}' leaves {len(r)} projections.")
        return slice(r.start, r.stop, r.step)

    def angles(self, config: SeriesConfig, number: int) -> NDArray[np.float64]:
        assert self.scan.angles is not None
        return self.scan.angles[self.used(config, number)]


def _open(config: SeriesConfig, source: FileStore | None) -> _Series:
    scan = open_tomo_scan(config.scan_file, storage=source)
    try:
        n, height, width = scan.projections.shape
        if scan.angles is None:
            raise PdXrayError(f"{config.scan_file} has no angles matching its {n} projections.")
        per = config.projections_per_tomogram or n
        if per > n:
            raise PdXrayError(f"projections_per_tomogram is {per}, but the scan has {n} projections.")
        available = n // per
        tomograms = parse_time_steps(config.time_steps, available)
        if any(b > width for _, b in config.air_columns):
            raise PdXrayError(f"air_columns {config.air_columns} go beyond the detector width {width}.")
        series = _Series(scan, scan.projections, per, available, tomograms, height, width)
    except BaseException:
        scan.close()
        raise
    try:
        for number in tomograms[:1]:
            series.used(config, number)
        series.darks = _reference_frames(config, series, source, "dark")
        series.flats = _reference_frames(config, series, source, "flat")
        if series.flats is None:
            raise PdXrayError(f"No flats: {config.scan_file} has none; give flat_files (and flat_dataset).")
        if config.pixel_defects and series.darks is None:
            logger.warning("No darks: bad pixels are found from the flats only.")
        return series
    except BaseException:
        series.close()
        raise


class _Stacked:
    """(frame, y, x) frames of several datasets, one after the other (read one frame at a time)."""

    def __init__(self, datasets: Sequence[Any]) -> None:
        self._datasets = list(datasets)
        self._starts = np.cumsum([0] + [d.shape[0] for d in self._datasets])
        self.shape = (int(self._starts[-1]), *self._datasets[0].shape[1:])

    def __getitem__(self, index: int) -> NDArray[Any]:
        if not 0 <= index < self.shape[0]:
            raise IndexError(f"Frame {index} is out of range for {self.shape[0]} frames.")
        k = int(np.searchsorted(self._starts, index, side="right")) - 1
        return np.asarray(self._datasets[k][index - self._starts[k]])


def _natural(name: str) -> list[Any]:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", name)]


def _h5_files(where: str | list[str], source: FileStore | None) -> list[str]:
    """The files named, or the HDF5 files in a folder (natural order: dark2 before dark10)."""
    if isinstance(where, list):
        return [str(w) for w in where]
    is_dir = Path(where).is_dir() if source is None else source.stat(where).is_dir
    if not is_dir:
        return [where]
    if source is None:
        names = [p.name for p in Path(where).iterdir() if p.is_file()]
    else:
        names = [e.name for e in source.list(where) if not e.is_dir]
    files = sorted((n for n in names if n.lower().endswith((".h5", ".hdf5"))), key=_natural)
    if not files:
        raise PdXrayError(f"No .h5/.hdf5 files in the folder {where}.")
    return [posixpath.join(where, n) for n in files]


def _reference_frames(config: SeriesConfig, series: _Series, source: FileStore | None, kind: str) -> Any:
    """Dark or flat frames: from the scan, or stacked from the files in `dark_files` / `flat_files`."""
    where = getattr(config, f"{kind}_files")
    in_scan = series.scan.darks if kind == "dark" else series.scan.flats
    if where is None:
        if in_scan is not None:
            series.sources[kind] = f"{in_scan.shape[0]} frames in the scan file"
        return in_scan
    name = getattr(config, f"{kind}_dataset") or getattr(series.scan.layout, f"{kind}s")
    if not name:
        raise PdXrayError(f"Give {kind}_dataset: the scan file has no separate {kind} dataset to take the name from.")
    from pd_xray.io import open_dataset

    files = _h5_files(where, source)
    for path in files:
        dataset = open_dataset(path, storage=source, dataset=name)
        series.opened.append(dataset)
        if dataset.ndim != 3 or tuple(dataset.shape[1:]) != (series.height, series.width):
            raise PdXrayError(
                f"{path}:{name} is {tuple(dataset.shape)}; {kind}s must be (frame, {series.height}, {series.width})."
            )
    frames = _Stacked(series.opened[-len(files) :])
    where_text = where if isinstance(where, str) else f"{files[0]} …"
    series.sources[kind] = f"{frames.shape[0]} frames in {len(files)} file(s) ({where_text}), dataset {name}"
    return frames


def _references(config: SeriesConfig, series: _Series) -> tuple[Any, Any, Any, Any]:
    """(dark or None, read noise or None, flat, bad-pixel mask or None)."""
    dark = noise = None
    if series.darks is not None:
        dark, noise = mean_frames(series.darks, parse_slice(config.dark_frames))
    flat, _ = mean_frames(series.flats, parse_slice(config.flat_frames))
    pixels = find_defects(dark, flat, detector_max=config.detector_max) if config.pixel_defects else None
    return dark, noise, flat, pixels


def _corrections(config: SeriesConfig, defects: NDArray[np.bool_] | None, noise: Any) -> Corrections:
    return Corrections(
        defects=defects,
        zinger_k=config.zinger_k,
        read_noise=noise if (config.read_noise and noise is not None) else 0.0,
        air_columns=tuple(slice(a, b) for a, b in config.air_columns),
        paganin_px=config.paganin_px,
        rings=None if config.rings is None else dict(config.rings),
        pad=config.pad,
    )


def _find_centre(
    config: SeriesConfig, series: _Series, number: int, corrections: Corrections, dark: Any, flat: Any
) -> float:
    """Mirror-method centre of a block of middle rows, preprocessed and cleaned of rings like the reconstruction."""
    if config.centre_offset is not None:
        return float(config.centre_offset)
    middle, half = series.height // 2, min(config.centre_rows, series.height) // 2
    block = range(max(0, middle - half), min(series.height, middle - half + max(1, config.centre_rows)))
    margin = row_margin(corrections)
    lo, hi = max(0, block.start - margin), min(series.height, block.stop + margin)
    noise = corrections.read_noise
    local = dataclasses.replace(
        corrections,
        defects=None if corrections.defects is None else corrections.defects[lo:hi],
        read_noise=noise[lo:hi] if np.ndim(noise) == 2 else noise,  # type: ignore[index]
    )
    raw = series.projections[series.used(config, number), lo:hi]
    absorption, _ = prepare_block(
        raw, None if dark is None else dark[lo:hi], flat[lo:hi], local, rows=slice(block.start - lo, block.stop - lo)
    )
    sinograms = np.ascontiguousarray(absorption.transpose(1, 0, 2))
    if corrections.rings is not None:
        sinograms = remove_rings(sinograms, **corrections.rings)
    return find_centre(sinograms.mean(axis=0), series.angles(config, number), config.angle_unit, "mirror")


def _slab(
    config: SeriesConfig, series: _Series, number: int, rows: range, corrections: Corrections, centre: float, refs: Any
) -> NDArray[np.float32]:
    dark, _, flat, _ = refs
    assert series.scan.angles is not None
    return reconstruct_rows(
        series.projections,
        rows,
        series.scan.angles,
        config.angle_unit,
        flat=flat,
        dark=dark,
        centre_offset=centre,
        corrections=corrections,
        projections_used=series.used(config, number),
        filter=config.filter,
        cutoff=config.cutoff,
    )


def _measure_range(
    config: SeriesConfig, series: _Series, number: int, corrections: Corrections, centre: float, refs: Any
) -> tuple[float, float]:
    """0.001 / 99.999 percentiles of 8-row bands at ¼, ½ and ¾ height, widened by `range_margin` on each side."""
    band = min(8, series.height)
    starts = sorted({min(series.height - band, int(series.height * f)) for f in (0.25, 0.5, 0.75)})
    values = np.concatenate(
        [_slab(config, series, number, range(s, s + band), corrections, centre, refs).ravel()[::3] for s in starts]
    )
    low, high = (float(v) for v in np.percentile(values, [0.001, 99.999]))
    span = high - low
    return low - config.range_margin * span, high + config.range_margin * span


def _tiff(image: NDArray[Any], um_per_px: float, description: str) -> bytes:
    tifffile = import_optional("tifffile", "tiff", "pd-xray-io")
    buffer = io.BytesIO()
    if image.ndim == 3:  # RGB
        resolution = (1e4 / um_per_px, 1e4 / um_per_px)
        tifffile.imwrite(
            buffer,
            image,
            photometric="rgb",
            resolution=resolution,
            resolutionunit="CENTIMETER",
            description=description,
        )
    else:
        tifffile.imwrite(
            buffer,
            image.astype(np.float32),
            imagej=True,
            resolution=(1 / um_per_px, 1 / um_per_px),
            metadata={"unit": "um", "Info": description},
        )
    return buffer.getvalue()


@dataclass
class _Previews:
    """Collects full-size slices and a binned volume while the slabs go by."""

    height: int
    width: int
    step: int
    xy: dict[int, NDArray[np.float32]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        s = self.step
        self.xz = np.zeros((self.height, self.width), np.float32)
        self.yz = np.zeros((self.height, self.width), np.float32)
        self.small = np.zeros((self.height // s, self.width // s, self.width // s), np.float32)
        self.rows = (self.height // 4, self.height // 2, 3 * self.height // 4)
        self.mid = round((self.width - 1) / 2)

    def add(self, z0: int, slices: NDArray[np.float32]) -> None:
        z1, s = z0 + len(slices), self.step
        self.xz[z0:z1] = slices[:, self.mid, :]
        self.yz[z0:z1] = slices[:, :, self.mid]
        for z in self.rows:
            if z0 <= z < z1:
                self.xy[z] = slices[z - z0].copy()
        n = min(len(slices) // s, len(self.small) - z0 // s)  # slabs start at multiples of s
        if n > 0:
            w = self.width // s * s
            binned = slices[: n * s, :w, :w].reshape(n, s, w // s, s, w // s, s).mean(axis=(1, 3, 5))
            self.small[z0 // s : z0 // s + n] = binned

    def save(self, config: SeriesConfig, storage: WritableStore | None, number: int, centre: float) -> list[str]:
        """Write the TIFFs (NaN outside the cylinder); returns their paths."""
        folder, um = config.previews, config.voxel_size_um
        radius = config.preview_radius_um / um if config.preview_radius_um else self.width / 2 - abs(centre)
        middle = outside_cylinder(self.xy[self.rows[1]], radius, "xy")
        contrast_values = middle[np.isfinite(middle)]
        low, high = (float(v) for v in np.percentile(contrast_values, [0.5, 99.5]))
        images: list[tuple[str, NDArray[Any], float]] = [
            (f"t{number:04d}_xy_z{z:04d}.tif", outside_cylinder(image, radius, "xy"), um)
            for z, image in self.xy.items()
        ]
        images += [
            (f"t{number:04d}_xz_y{self.mid:04d}.tif", outside_cylinder(self.xz, radius, "xz"), um),
            (f"t{number:04d}_yz_x{self.mid:04d}.tif", outside_cylinder(self.yz, radius, "yz"), um),
        ]
        size = 1000
        elevation, azimuth = config.preview_view
        render = render_cutaway(self.small, radius / self.step, (low, high), elevation, azimuth, size=size)
        render_um = 2 * (math.hypot(radius / self.step, len(self.small) / 2) + 2) / size * self.step * um
        images.append((f"t{number:04d}_3d.tif", render, render_um))
        paths = []
        for name, image, pixel_um in images:
            path = posixpath.join(folder, name)
            text = f"tomogram {number}, {pixel_um:.3g} um/pixel, display contrast {low:.4g} to {high:.4g} 1/pixel"
            write_file(storage, path, _tiff(image, pixel_um, text))
            paths.append(path)
        return paths


def reconstruct_series(
    config: SeriesConfig,
    source: FileStore | None = None,
    destination: WritableStore | None = None,
    *,
    progress: ProgressCallback | None = None,
    cancel: CancelToken | None = None,
) -> dict[str, Any]:
    """Reconstruct the selected tomograms of a scan into one OME-Zarr store (time axis = the selected tomograms).

    Args:
        config: What to do (see `SeriesConfig`).
        source: Storage the scan is read from (e.g. the NAS); None: local disk.
        destination: Storage the store and previews are written to; None: local disk.
        progress: Called after every slab: rows done / rows to do (all tomograms), with a message.
        cancel: Checked between slabs. Finished tomograms stay in the store (resume later).

    Returns:
        Per time step (index on the store's time axis, as a string): the info stored with it (tomogram number,
        projections, angles, centre offset, clipped voxels, seconds, preview files).

    Raises:
        PdXrayError: If the config doesn't fit the scan or the store can't be written/resumed.
        OperationCancelledError: If cancelled.
        MissingDependencyError: If CIL, numcodecs or tifffile is missing.
    """
    started = time.perf_counter()
    series = _open(config, source)
    try:
        refs = _references(config, series)
        logger.info(
            "References: dark %s, flat averaged; %d bad pixels",
            "none" if refs[0] is None else "averaged",
            0 if refs[3] is None else int(refs[3].sum()),
        )
        existing = _existing(config, destination)
        problem = _store_problem(config, series, existing)
        if problem:
            raise PdXrayError(problem)
        value_range = config.value_range
        if value_range is None and existing is not None and not config.overwrite:
            value_range = existing.value_range
        first = series.tomograms[0]
        cached: dict[int, tuple[Corrections, float]] = {}
        if value_range is None:
            cached[first] = _prepare(config, series, first, refs)
            value_range = _measure_range(config, series, first, *cached[first], refs)
            logger.info("Value range measured on tomogram %d: %.4g to %.4g 1/pixel", first, *value_range)
        shape = (len(series.tomograms), series.height, series.width, series.width)
        attributes = {
            "pipeline": config.to_dict(),
            "source": _location(source, config.scan_file),
            "tomograms": series.tomograms,
            "projections_per_tomogram": series.per_tomogram,
            "units": "1/pixel",
            "method": "FBP (CIL, ASTRA)",
        }
        with OmeZarrWriter(
            config.zarr_path,
            shape,
            config.voxel_size_um,
            value_range,
            storage=destination,
            levels=config.levels,
            workers=config.workers,
            overwrite=config.overwrite,
            resume=config.resume,
            attributes=attributes,
        ) as writer:
            todo = [i for i in range(len(series.tomograms)) if i not in writer.done]
            if len(todo) < len(series.tomograms):
                logger.info("Resuming: time steps %s are already done", sorted(writer.done))
            total, done_rows = len(todo) * series.height, 0
            for count, index in enumerate(todo, start=1):
                number = series.tomograms[index]
                step_started = time.perf_counter()
                corrections, centre = cached.pop(number) if number in cached else _prepare(config, series, number, refs)
                used = series.used(config, number)
                angles = series.angles(config, number)
                logger.info(
                    "Tomogram %d (%d/%d): projections %d-%d, angles %.2f to %.2f, centre %+.2f px",
                    number,
                    count,
                    len(todo),
                    used.start,
                    used.stop - 1,
                    angles[0],
                    angles[-1],
                    centre,
                )
                previews = _Previews(series.height, series.width, config.preview_step)
                clipped_before = writer.clipped
                for z0 in range(0, series.height, config.slab_rows):
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    rows = range(z0, min(z0 + config.slab_rows, series.height))
                    slices = _slab(config, series, number, rows, corrections, centre, refs)
                    writer.write(index, slices)
                    previews.add(z0, slices)
                    del slices
                    done_rows += len(rows)
                    if progress is not None:
                        message = f"tomogram {number} ({count}/{len(todo)}), rows {rows.stop}/{series.height}"
                        progress(Progress(done_rows, total, message))
                files = previews.save(config, destination, number, centre) if config.previews else []
                clipped = writer.clipped - clipped_before
                info = {
                    "tomogram": number,
                    "projections": [used.start, used.stop, used.step or 1],
                    "angles": [float(angles[0]), float(angles[-1])],
                    "centre_offset_px": centre,
                    "defect_pixels": 0 if corrections.defects is None else int(corrections.defects.sum()),
                    "clipped_voxels": clipped,
                    "seconds": round(time.perf_counter() - step_started, 1),
                    "previews": files,
                }
                writer.finish(index, info)
                if clipped:
                    logger.warning("Tomogram %d: %d voxels outside the value range were clipped", number, clipped)
                logger.info("Tomogram %d done in %.0f s", number, info["seconds"])
            steps = dict(writer.steps)
        logger.info("Series done in %.0f s", time.perf_counter() - started)
        return steps
    finally:
        series.close()


def _prepare(config: SeriesConfig, series: _Series, number: int, refs: Any) -> tuple[Corrections, float]:
    """Corrections (with this tomogram's row bands) and its centre offset."""
    dark, noise, flat, pixels = refs
    defects = pixels
    if config.projection_defects:
        bands = find_projection_defects(series.projections, dark, flat, select=series.used(config, number))
        defects = bands if defects is None else defects | bands
    corrections = _corrections(config, defects, noise)
    return corrections, _find_centre(config, series, number, corrections, dark, flat)


@dataclass(frozen=True)
class _Existing:
    """The store already at `zarr_path`.

    Attributes:
        shape: (time steps, z, y, x) of level 0.
        value_range: Values of raw 0 and 65535.
        tomograms: Tomogram numbers on its time axis (None in a store that doesn't record them).
        done: Time-axis indices finished.
    """

    shape: tuple[int, ...]
    value_range: tuple[float, float]
    tomograms: list[int] | None
    done: list[int]

    def done_tomograms(self, selected: Sequence[int]) -> list[int]:
        numbers = self.tomograms if self.tomograms is not None else selected
        return [numbers[i] for i in self.done if i < len(numbers)]


def _existing(config: SeriesConfig, destination: FileStore | None) -> _Existing | None:
    """The store at `config.zarr_path`, or None if there is none."""
    try:
        stored = open_omezarr(config.zarr_path, storage=destination)
    except PdXrayError:
        return None
    with stored:
        tomograms = stored.metadata.get("tomograms")
        return _Existing(
            tuple(stored.shape),
            (stored.add_offset, stored.add_offset + stored.scale_factor * 65535),
            None if tomograms is None else [int(t) for t in tomograms],
            sorted(stored.time_steps_done),
        )


def _store_problem(config: SeriesConfig, series: _Series, existing: _Existing | None) -> str | None:
    """Why the existing store can't be continued with this config (None: no store, overwrite, or it can).

    A store keeps the tomograms it was created with on its time axis: another time_steps selection must go to another
    zarr_path, so finished tomograms are never relabelled or written over (unless overwrite is on).
    """
    if existing is None or config.overwrite:
        return None
    held_numbers = existing.tomograms if existing.tomograms is not None else list(range(existing.shape[0]))
    held = (
        f"{config.zarr_path} already holds tomograms {_short(held_numbers)} "
        f"(finished: {_short(existing.done_tomograms(series.tomograms)) or 'none'})"
    )
    keep = "Nothing has been written; the existing store is unchanged."
    if not config.resume:
        return f"{held}. Set resume (continue it), overwrite (replace it) or choose another zarr_path. {keep}"
    if existing.tomograms is not None and existing.tomograms != series.tomograms:
        stem = config.zarr_path.rstrip("/").removesuffix(".zarr")
        new = f"{stem}_t{series.tomograms[0]}-{series.tomograms[-1]}.zarr"
        return (
            f"{held}, but time_steps selects tomograms {_short(series.tomograms)}. A store keeps the time steps it "
            f"was created with: write these to another zarr_path (e.g. {new}). {keep}"
        )
    expected = (len(series.tomograms), series.height, series.width, series.width)
    if existing.shape != expected:
        return f"{held} with shape {existing.shape}, not {expected}: it can't be continued. {keep}"
    if config.value_range is not None and not np.allclose(existing.value_range, config.value_range, rtol=1e-9):
        return (
            f"{held} with value_range [{existing.value_range[0]:.6g}, {existing.value_range[1]:.6g}], not "
            f"{list(config.value_range)}: it can't be continued (set value_range: null to use the stored one). {keep}"
        )
    return None


def _file_names(storage: Any, folder: str) -> set[str]:
    """Names of the files in `folder` (empty if it doesn't exist)."""
    try:
        if storage is None:
            return {p.name for p in Path(folder).iterdir()}
        return {entry.name for entry in storage.list(folder)}
    except (OSError, PdXrayError):
        return set()


class _TimedReads:
    """Wraps projections and adds up the time and bytes of reading them."""

    def __init__(self, projections: Any) -> None:
        self._projections, self.shape, self.seconds, self.bytes = projections, projections.shape, 0.0, 0

    def __getitem__(self, key: Any) -> NDArray[Any]:
        started = time.perf_counter()
        data = np.asarray(self._projections[key])
        self.seconds += time.perf_counter() - started
        self.bytes += data.nbytes
        return data


@dataclass
class SeriesPlan:
    """What `reconstruct_series` would do, checked against the scan and the output storage (nothing is written).

    `problems` would stop the run; `warnings` might be fine. Times are estimates from one benchmark slab.
    """

    lines: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    tomograms: list[int] = field(default_factory=list)
    stored_bytes: int = 0
    seconds: float | None = None

    def report(self) -> str:
        out = list(self.lines)
        out += [f"WARNING: {w}" for w in self.warnings]
        out += [f"PROBLEM: {p}" for p in self.problems]
        if self.problems:
            out.append("Fix the problems above before running.")
        else:
            out.append("Ready to run." if self.tomograms else "Nothing to do: every selected tomogram is finished.")
        return "\n".join(out)


def _location(storage: Any, path: str) -> str:
    """Where `path` is in `storage` (None: the local disk), without credentials.

    E.g. "sftp://user@nas:22/volume1/scan/scan.h5" or "s3://bucket/folder/scan/scan.h5 at https://s3.lab".
    """
    base, at, endpoint = getattr(storage, "url", "file://").partition(" at ")  # S3: "s3://bucket/folder at <endpoint>"
    return f"{base.rstrip('/')}/{path}{at}{endpoint}"


def _storage_details(storage: Any) -> list[str]:
    """Report lines naming the S3 endpoint, bucket and folder (other storages: none, their URL says it all)."""
    if not hasattr(storage, "bucket"):
        return []
    endpoint = getattr(storage, "endpoint_url", None) or "AWS"
    return [f"  S3 endpoint {endpoint}, bucket {storage.bucket}, folder {storage.prefix or '(bucket root)'}"]


def _gb(n: float) -> str:
    return f"{n / 1e9:,.1f} GB"


def _duration(seconds: float) -> str:
    hours, rest = divmod(int(seconds), 3600)
    return f"{hours} h {rest // 60:02d} min" if hours else f"{rest // 60} min {rest % 60:02d} s"


def plan_series(
    config: SeriesConfig,
    source: FileStore | None = None,
    destination: WritableStore | None = None,
    *,
    benchmark: bool = True,
) -> SeriesPlan:
    """Dry run: check the config against the scan and the output, estimate size, memory and time. Writes nothing.

    With `benchmark`, the references are averaged, the centre of the first tomogram is found and one slab of it is
    reconstructed (reading ~ slab_rows / height of a tomogram from the source), to time reading and computing.

    Returns:
        The plan; print `plan.report()`.
    """
    plan = SeriesPlan()
    add = plan.lines.append
    try:
        series = _open(config, source)
    except (PdXrayError, OSError) as error:
        plan.problems.append(f"Can't use {_location(source, config.scan_file)}: {error}")
        return plan
    try:
        scan = series.scan
        n, height, width = scan.projections.shape
        frame_bytes = height * width * scan.projections.dtype.itemsize
        plan.tomograms = series.tomograms
        add(f"Read from:   {_location(source, config.scan_file)}")
        plan.lines.extend(_storage_details(source))
        add(f"  projections {n} x {height} x {width} {scan.projections.dtype}")
        add(f"  darks: {series.sources.get('dark', 'none')} (using '{config.dark_frames}')")
        add(f"  flats: {series.sources['flat']} (using '{config.flat_frames}')")
        leftover = n - series.available * series.per_tomogram
        add(
            f"  {series.available} tomograms of {series.per_tomogram} projections"
            + (f" ({leftover} projections left over, not used)" if leftover else "")
        )
        add(f"Time steps:  {len(series.tomograms)} tomogram(s): {_short(series.tomograms)}")
        steps = np.diff(scan.angles[: min(n, 50)]) if scan.angles is not None else np.array([1.0])
        angle_step = float(np.median(np.abs(steps))) or 1.0
        full_turn = 180.0 if config.angle_unit == "degree" else math.pi
        for number in sorted({series.tomograms[0], series.tomograms[-1]}):
            used, angles = series.used(config, number), series.angles(config, number)
            span = abs(float(angles[-1] - angles[0])) + angle_step
            add(
                f"  tomogram {number}: projections {used.start}-{used.stop - 1} ({len(angles)} used), angles "
                f"{angles[0]:.2f} to {angles[-1]:.2f} {config.angle_unit} (span {span:.2f})"
            )
            turns = span / full_turn
            if abs(turns - round(turns)) * full_turn > 2 * angle_step or round(turns) == 0:
                plan.warnings.append(
                    f"Tomogram {number} spans {span:.2f} {config.angle_unit}, not a multiple of "
                    f"{full_turn:g}: check projections_per_tomogram."
                )
        add(f"Write to:    {_location(destination, config.zarr_path)}")
        plan.lines.extend(_storage_details(destination))
        add(
            f"  volume per time step {height} x {width} x {width} uint16, {config.voxel_size_um} um voxels, "
            f"{config.levels} extra levels"
        )
        if config.previews:
            add(
                f"  previews:  {_location(destination, config.previews + '/t<NNNN>_{xy,xz,yz,3d}.tif')}"
                " (6 per tomogram)"
            )
        _check_output(config, destination, series, plan)
        if not plan.tomograms:
            return plan
        voxels = height * width * width
        plan.stored_bytes = int(len(plan.tomograms) * voxels * 2 * _level_factor(config.levels) * STORED_RATIO)
        upper = len(plan.tomograms) * voxels * 2 * _level_factor(config.levels)
        free = _free_space(destination, config.zarr_path)
        add(
            f"Size:        ~{_gb(plan.stored_bytes)} to write for {len(plan.tomograms)} tomogram(s) "
            f"(at most {_gb(upper)} uncompressed); free there: "
            + ("unknown (the server doesn't say)" if free is None else _gb(free))
        )
        if free is not None and free < plan.stored_bytes:
            plan.problems.append(f"Not enough space: ~{_gb(plan.stored_bytes)} needed, {_gb(free)} free.")
        elif free is not None and free < upper:
            plan.warnings.append(f"Space is tight: {_gb(free)} free, up to {_gb(upper)} if the data compress badly.")
        margin = row_margin(_corrections(config, None, None)) + 1
        used_n = len(series.angles(config, series.tomograms[0]))
        memory = (
            used_n * (config.slab_rows + 2 * margin) * width * 4 * 3
            + config.slab_rows * width * width * 4 * 3
            + (height // config.preview_step) * (width // config.preview_step) ** 2 * 4
        )
        add(
            f"Memory:      ~{_gb(memory)} host RAM; the GPU holds one slab "
            f"({config.slab_rows} rows, {used_n} angles, pad {config.pad})"
        )
        reads = (used_n * height * width * scan.projections.dtype.itemsize) * (1 + 1 / 8 * config.projection_defects)
        add(f"Reading:     ~{_gb(reads)} per tomogram from the source")
        if benchmark:
            _benchmark(config, series, plan, frame_bytes, reads)
        else:
            _check_gpu(plan)
    except (PdXrayError, OSError, MemoryError, RuntimeError) as error:
        plan.problems.append(str(error))
    finally:
        series.close()
    return plan


def _level_factor(levels: int) -> float:
    return sum(8.0**-n for n in range(levels + 1))


def _short(numbers: Sequence[int]) -> str:
    return ", ".join(map(str, numbers)) if len(numbers) <= 12 else f"{numbers[0]}, {numbers[1]}, … , {numbers[-1]}"


def _free_space(storage: Any, path: str) -> int | None:
    if storage is None:
        target = Path(path).absolute()
        while not target.exists() and target != target.parent:
            target = target.parent
        import shutil

        return shutil.disk_usage(target).free
    measure = getattr(storage, "free_space", None)
    return None if measure is None else measure(posixpath.dirname(path.rstrip("/")))


def _check_output(config: SeriesConfig, destination: Any, series: _Series, plan: SeriesPlan) -> None:
    """Existing data at the output: what happens to it, and which tomograms are left to do."""
    add = plan.lines.append
    existing = _existing(config, destination)
    if existing is None:
        add("Existing:    no store at zarr_path: a new one will be created")
    else:
        held = existing.tomograms if existing.tomograms is not None else list(range(existing.shape[0]))
        done = existing.done_tomograms(series.tomograms)
        add(
            f"Existing:    a store is at zarr_path: {len(held)} time step(s), tomograms {_short(held)}; "
            f"finished: {_short(done) or 'none'}"
        )
        problem = _store_problem(config, series, existing)
        if problem:
            plan.problems.append(problem)
            add("  -> stops before writing anything: the existing store stays as it is")
            plan.tomograms = []
            return
        if config.overwrite:
            plan.warnings.append(
                f"overwrite is on: the existing store at {config.zarr_path} is replaced "
                f"({len(done)} finished tomogram(s) {_short(done)} are lost and written again)."
            )
            add("  -> overwrite: the existing data is REPLACED")
        else:
            plan.tomograms = [t for t in series.tomograms if t not in done]
            add(f"  -> resume: finished tomograms are kept unchanged; to do: {_short(plan.tomograms) or 'nothing'}")
    if config.previews and plan.tomograms:
        names = _file_names(destination, config.previews)
        clash = [t for t in plan.tomograms if any(n.startswith(f"t{t:04d}_") for n in names)]
        if clash:
            add(f"  previews of tomogram(s) {_short(clash)} already in {config.previews}: they will be replaced")


def _check_gpu(plan: SeriesPlan) -> None:
    try:
        astra = import_optional("astra", "tomo", "astra-toolbox")
        import_optional("cil.recon", "tomo", "cil")
        if not astra.use_cuda():
            plan.problems.append("ASTRA finds no CUDA GPU: the reconstruction can't run here.")
    except PdXrayError as error:
        plan.problems.append(str(error))


def _benchmark(config: SeriesConfig, series: _Series, plan: SeriesPlan, frame_bytes: int, reads: float) -> None:
    add = plan.lines.append
    scan = series.scan
    started = time.perf_counter()
    refs = _references(config, series)
    frames = len(range(series.flats.shape[0])[parse_slice(config.flat_frames)])
    if series.darks is not None:
        frames += len(range(series.darks.shape[0])[parse_slice(config.dark_frames)])
    t_refs = time.perf_counter() - started
    rate = frames * frame_bytes / max(t_refs, 1e-6)
    number = plan.tomograms[0]
    timed = _TimedReads(scan.projections)
    probe = dataclasses.replace(series, projections=timed)
    started = time.perf_counter()
    corrections = _corrections(config, refs[3], refs[1])  # row bands are left out of the benchmark
    centre = _find_centre(config, probe, number, corrections, refs[0], refs[2])
    t_centre = time.perf_counter() - started
    first_row = max(0, (series.height - config.slab_rows) // 2)
    rows = range(first_row, min(series.height, first_row + config.slab_rows))
    read_before, seconds_before = timed.bytes, timed.seconds
    started = time.perf_counter()
    slices = _slab(config, probe, number, rows, corrections, centre, refs)
    t_slab = time.perf_counter() - started
    slab_read = timed.seconds - seconds_before
    rate = (timed.bytes - read_before) / max(slab_read, 1e-6)  # large reads, as in the run
    slabs = math.ceil(series.height / config.slab_rows)
    bands = reads / 9 / rate if config.projection_defects else 0.0  # every 8th projection, whole frames
    write = series.height * series.width**2 * 2 * _level_factor(config.levels) * STORED_RATIO / rate
    per_tomogram = slabs * t_slab + t_centre + bands + write
    plan.seconds = t_refs + per_tomogram * len(plan.tomograms)
    add(
        f"Benchmark:   references {t_refs:.0f} s; tomogram {number}: centre {centre:+.2f} px ({t_centre:.0f} s); "
        f"one slab of {len(rows)} rows {t_slab:.0f} s (of it reading {slab_read:.0f} s, {rate / 1e6:.0f} MB/s)"
    )
    values = slices[:, ::4, ::4].ravel()
    low, high = (float(v) for v in np.percentile(values, [0.001, 99.999]))
    span = high - low
    if config.value_range is None:
        add(
            f"  value range from this slab: {low - config.range_margin * span:.4g} to "
            f"{high + config.range_margin * span:.4g} (the run measures it on three bands)"
        )
    else:
        outside = float(np.mean((values < config.value_range[0]) | (values > config.value_range[1])))
        add(f"  this slab: {low:.4g} to {high:.4g}; value_range {config.value_range} clips {outside:.2e} of it")
        if outside > 1e-4:
            plan.warnings.append(f"value_range clips {outside:.1e} of the benchmark slab's voxels.")
    add(
        f"Time:        ~{_duration(per_tomogram)} per tomogram (slabs {_duration(slabs * t_slab)}, row bands "
        f"{_duration(bands)}, writing ~{_duration(write)} assuming write speed = read speed); "
        f"all {len(plan.tomograms)}: ~{_duration(plan.seconds)}"
    )
