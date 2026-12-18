"""Projection preprocessing before reconstruction: bad pixels, zingers, flux normalisation and Paganin phase retrieval.

Each step works on a block of raw projections (angle, y, x), e.g. some detector rows of every projection, so a
tomogram is processed slab by slab. Steps that look at neighbouring rows (defect filling, the 3x3 median, Paganin)
need a few rows of margin around the rows kept: `row_margin(corrections)`. Ring (stripe) removal needs CIL and is
applied to sinograms in `pd_xray.tomo.reconstruction`.

Order used by `prepare_block` (and `reconstruct_tomogram`):
1. Defective pixels (`find_defects` from the references, `find_projection_defects` for detector rows that read
   differently in projections than in flats) are filled by linear interpolation between the nearest good rows above
   and below, in projections, darks and flats alike. Zingers (single-frame outliers) are replaced by the 3x3 median
   of their frame.
2. Transmission T = (P - D) / (F - D).
3. Flux normalisation: each projection is divided by its mean T in air columns, so air is 1 everywhere (removes a
   flats/projections intensity mismatch and its drift over the scan).
4. Paganin (CIL `PaganinProcessor`): T is low-pass filtered with 1 / (1 + alpha k^2) per projection, then -ln.
   Single-material phase retrieval (Paganin et al. 2002); the result is "phase-contrast" absorption, much less
   noisy, slightly blurred.
   Without Paganin: -ln T. T is clipped to `MIN_TRANSMISSION` before the log.
"""

import math
import os
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pd_xray.core import CancelToken, PdXrayError, Progress, ProgressCallback
from pd_xray.tomo._cil import cil_module
from pd_xray.tomo.correction import MIN_TRANSMISSION

__all__ = [
    "Corrections",
    "fill_defects",
    "find_defects",
    "find_projection_defects",
    "normalise_flux",
    "paganin_filter",
    "prepare_block",
    "remove_outliers",
    "row_margin",
]


@dataclass(frozen=True, eq=False)
class Corrections:
    """Which preprocessing steps to apply before reconstruction, and their parameters. All off by default.

    Attributes:
        defects: Whole-frame (y, x) bool mask of bad detector pixels (e.g. `find_defects(...) |
            find_projection_defects(...)`), or None. Filled from the good rows above and below.
        zinger_k: Replace pixels further than `zinger_k` Poisson sigmas from their 3x3 median (5 is a safe start);
            None: off.
        read_noise: Detector read noise in counts (scalar, or a whole (y, x) frame such as the darks' temporal std),
            added to the Poisson sigma of the zinger test.
        air_columns: Detector column ranges with only air at every angle, for flux normalisation; empty: off.
        paganin_px: Paganin filter width sqrt(alpha) in pixels; 0: off (plain -ln T).
        rings: CIL `RingRemover` parameters (decNum, wname, sigma), e.g. {"decNum": 4, "wname": "db10",
            "sigma": 1.5}; None: off.
        pad: Columns added on each side of every sinogram (edge values) before FBP, removed after; 0: off.
    """

    defects: NDArray[np.bool_] | None = None
    zinger_k: float | None = None
    read_noise: float | NDArray[Any] = 0.0
    air_columns: tuple[slice, ...] = ()
    paganin_px: float = 0.0
    rings: Mapping[str, Any] | None = None
    pad: int = 0

    def summary(self) -> dict[str, Any]:
        """JSON-friendly description, e.g. for file attributes."""
        return {
            "defect_pixels": 0 if self.defects is None else int(np.count_nonzero(self.defects)),
            "zinger_k": self.zinger_k,
            "air_columns": [[s.start, s.stop] for s in self.air_columns],
            "paganin_px": self.paganin_px,
            "rings": None if self.rings is None else dict(self.rings),
            "pad": self.pad,
        }


def _longest_vertical_run(mask: NDArray[np.bool_]) -> int:
    run = np.zeros(mask.shape[-1], np.int64)
    longest = 0
    for row in mask:
        run = (run + 1) * row
        longest = max(longest, int(run.max(initial=0)))
    return longest


def row_margin(corrections: Corrections | None) -> int:
    """Rows needed on each side of the kept rows: the longest vertical run of defects + 1 (filling), 1 for the 3x3
    median of zingers, about 6 filter widths for Paganin."""
    if corrections is None:
        return 0
    margin = 1 if corrections.zinger_k is not None else 0
    if corrections.defects is not None:
        margin = max(margin, _longest_vertical_run(corrections.defects) + 1)
    if corrections.paganin_px > 0:
        margin = max(margin, math.ceil(6 * corrections.paganin_px) + 1)
    return margin


def find_defects(
    dark: NDArray[Any] | None,
    flat: NDArray[Any],
    *,
    detector_max: float | None = None,
    hot_sigma: float = 10.0,
    weak_fraction: float = 0.2,
    outlier_sigma: float = 8.0,
) -> NDArray[np.bool_]:
    """Mask of bad detector pixels from the averaged references.

    A pixel is bad if its dark is hot (more than `hot_sigma` robust sigmas above the median dark), its beam F - D is
    weak (below `weak_fraction` of the median), its flat reaches `detector_max` (saturated), or its beam differs from
    its 3x3 median by more than `outlier_sigma` robust sigmas.

    Args:
        dark: Averaged dark frame (y, x), or None.
        flat: Averaged flat frame (y, x).
        detector_max: Saturation value (e.g. 4095 for a 12-bit camera); None: not checked.
        hot_sigma, weak_fraction, outlier_sigma: Thresholds, see above.

    Returns:
        bool (y, x), True for bad pixels.
    """
    from scipy import ndimage

    flat = np.asarray(flat, np.float32)
    beam = flat if dark is None else flat - np.asarray(dark, np.float32)
    bad = beam < weak_fraction * np.median(beam)
    if dark is not None:
        dark = np.asarray(dark, np.float32)
        median = np.median(dark)
        mad = 1.4826 * np.median(np.abs(dark - median))
        bad |= dark > median + hot_sigma * max(float(mad), 1e-3)
    if detector_max is not None:
        bad |= flat >= detector_max
    residual = beam - ndimage.median_filter(beam, 3)
    mad = 1.4826 * np.median(np.abs(residual - np.median(residual)))
    bad |= np.abs(residual) > outlier_sigma * max(float(mad), 1e-3)
    return np.asarray(bad)


def find_projection_defects(
    projections: Any,
    dark: NDArray[Any] | None,
    flat: NDArray[Any],
    *,
    select: slice = slice(None),
    step: int = 8,
    threshold: float = 0.03,
    min_width: int = 64,
    window: int = 15,
    progress: ProgressCallback | None = None,
    cancel: CancelToken | None = None,
) -> NDArray[np.bool_]:
    """Detector rows that read differently in the projections than in the flats (e.g. a band of rows a few % low).

    Such a band is the same at every angle, so in the sinogram it is a stripe as wide as the band (hundreds of
    columns): too wide for ring filters, it reconstructs as a bright or dark disc centred on the rotation axis. Found
    from the mean absorption of every `step`-th projection (the sample averages out; the band doesn't): its excess
    over a vertical median of `window` rows, as medians of 16-column blocks. Rows with at least `min_width` columns
    of blocks above `threshold` are marked from their first to their last such block, plus 16 columns on each side.

    Args:
        projections: (angle, y, x) raw projections, indexable one frame at a time (e.g. `TomoScan.projections`).
        dark, flat: Averaged references (y, x).
        select: Which projections to consider (e.g. slice(1, None)); every `step`-th of them is read.
        step: Read every step-th projection (120 of 960 is enough).
        threshold: Absorption excess (|-ln T| difference) that counts; 0.03 is ~3 % in transmission.
        min_width: Minimum band width in columns (a multiple of 16).
        window: Rows of the vertical median (longer than the longest band).
        progress: Called after each projection read.
        cancel: Checked between projections.

    Returns:
        bool (y, x), True for pixels of such bands. Combine with `find_defects` for `Corrections.defects`.
    """
    from scipy import ndimage

    n, height, width = projections.shape
    chosen = range(n)[select][::step]
    if len(chosen) == 0:
        raise PdXrayError(f"No projections selected with {select} and step {step}.")
    offset = 0.0 if dark is None else np.asarray(dark, np.float32)
    beam = np.asarray(flat, np.float32) - offset
    lit = beam > 0
    total = np.zeros((height, width), np.float64)
    for done, i in enumerate(chosen):
        if cancel is not None:
            cancel.raise_if_cancelled()
        t = np.ones((height, width), np.float32)
        np.divide(np.asarray(projections[i], np.float32) - offset, beam, out=t, where=lit)
        total += -np.log(np.maximum(t, MIN_TRANSMISSION))
        if progress is not None:
            progress(Progress(done + 1, len(chosen), f"Projection {i}"))
    mean = (total / len(chosen)).astype(np.float32)
    excess = mean - ndimage.median_filter(mean, (window, 1))
    block = 16
    columns = width // block * block
    medians = np.median(excess[:, :columns].reshape(height, -1, block), axis=2)
    mask = np.zeros((height, width), bool)
    for row in range(height):
        hits = np.nonzero(np.abs(medians[row]) > threshold)[0]
        if len(hits) * block >= min_width:
            mask[row, max(0, hits[0] * block - block) : min(width, (hits[-1] + 2) * block)] = True
    return mask


def fill_defects(frames: NDArray[np.float32], defects: NDArray[np.bool_]) -> NDArray[np.float32]:
    """Fill defective pixels (in place) by linear interpolation between the nearest good rows above and below.

    Works for single pixels and for bands of rows. Pixels with good rows on one side only take that row's value;
    columns with no good row are left as they are.

    Args:
        frames: (..., y, x) float32, modified in place.
        defects: bool (y, x).

    Returns:
        `frames`.
    """
    ys, xs = np.nonzero(defects)
    if len(ys) == 0:
        return frames
    height = defects.shape[0]
    index = np.arange(height)[:, None]
    below = np.maximum.accumulate(np.where(defects, -1, index), axis=0)[ys, xs]  # nearest good row at or above y
    above = np.minimum.accumulate(np.where(defects, height, index)[::-1], axis=0)[::-1][ys, xs]  # at or below y
    has_below, has_above = below >= 0, above < height
    keep = has_below | has_above
    ys, xs, below, above = ys[keep], xs[keep], below[keep], above[keep]
    has_below, has_above = has_below[keep], has_above[keep]
    lower = np.where(has_below, below, above)
    upper = np.where(has_above, above, below)
    weight = np.where(upper > lower, (ys - lower) / np.maximum(upper - lower, 1), 0.0).astype(np.float32)
    frames[..., ys, xs] = (1 - weight) * frames[..., lower, xs] + weight * frames[..., upper, xs]
    return frames


def _median3x3(frames: NDArray[np.float32]) -> NDArray[np.float32]:
    """3x3 median of each frame of (..., y, x); stacks are split over threads (SciPy releases the GIL)."""
    from scipy import ndimage

    stack = frames.reshape(-1, *frames.shape[-2:])
    result = np.empty_like(stack)
    workers = min(len(stack), os.cpu_count() or 1, 32)
    chunks = np.array_split(np.arange(len(stack)), workers)

    def run(indices: NDArray[np.intp]) -> None:
        if len(indices):
            part = slice(int(indices[0]), int(indices[-1]) + 1)
            ndimage.median_filter(stack[part], size=(1, 3, 3), output=result[part])

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(run, chunks))
    return result.reshape(frames.shape)


def remove_outliers(
    raw: NDArray[Any],
    dark: NDArray[Any] | None,
    *,
    defects: NDArray[np.bool_] | None = None,
    zinger_k: float | None = None,
    read_noise: float | NDArray[Any] = 0.0,
) -> tuple[NDArray[np.float32], int]:
    """Fill defective pixels (`fill_defects`), then replace zingers by the 3x3 median of their frame.

    Zingers are pixels with |P - m| > zinger_k * sqrt(max(m - D, 1) + read_noise^2), m the 3x3 median: photon
    statistics decide what is an outlier. Real features span several pixels and survive a 3x3 median.

    Args:
        raw: Raw projections (angle, y, x) or one frame (y, x), counts.
        dark: Dark matching the last axes (y, x), or None (zero).
        defects: bool mask matching the last axes, or None.
        zinger_k: Threshold in sigmas; None: no zinger removal.
        read_noise: Read noise in counts, scalar or matching the last axes.

    Returns:
        (float32 copy of `raw` with replacements, number of zingers replaced).
    """
    frames = np.array(raw, np.float32)  # copy
    if defects is not None:
        fill_defects(frames, defects)
    if zinger_k is None:
        return frames, 0
    median = _median3x3(frames)
    offset = 0.0 if dark is None else np.asarray(dark, np.float32)
    sigma = np.sqrt(np.maximum(median - offset, 1.0) + np.square(np.asarray(read_noise, np.float32)))
    zingers = np.abs(frames - median) > zinger_k * sigma
    frames[zingers] = median[zingers]
    return frames, int(np.count_nonzero(zingers))


def normalise_flux(transmission: NDArray[np.float32], air_columns: Sequence[slice]) -> NDArray[np.float64]:
    """Divide each projection by its mean transmission in the air columns (in place); air becomes 1.

    Args:
        transmission: (angle, y, x) float32, modified in place.
        air_columns: Column ranges with only air at every angle.

    Returns:
        The level of each projection before normalisation, (angle,).

    Raises:
        PdXrayError: If no air columns are given or the level is not positive.
    """
    if not air_columns:
        raise PdXrayError("Flux normalisation needs at least one range of air columns.")
    air = np.concatenate([transmission[:, :, s] for s in air_columns], axis=2)
    level = np.asarray(air.mean(axis=(1, 2), dtype=np.float64), np.float64)
    if np.any(level <= 0) or not np.all(np.isfinite(level)):
        raise PdXrayError("The air columns have no beam in some projections; check AIR_COLUMNS.")
    transmission /= level[:, None, None].astype(np.float32)
    return level


def paganin_filter(transmission: NDArray[Any], width_px: float) -> NDArray[np.float32]:
    """Paganin phase retrieval of transmission projections with CIL's `PaganinProcessor`: -ln of the filtered T.

    CIL applies the filter 1 / (1 + alpha k^2) (`full_retrieval=False`: filter only). `width_px` = sqrt(alpha) /
    pixel size, so neither energy, distance nor delta/beta is needed: for a distance z, wavelength lambda and
    delta/beta, alpha = z lambda (delta/beta) / (4 pi). Around CIL: each frame is padded with its edge values (about
    6 widths; CIL's own padding is zeros, which darkens the edges) to an even size (CIL shifts odd sizes by ~0.5 px)
    and cropped back, and the filtered T is clipped to
    `MIN_TRANSMISSION` before the log (CIL's full retrieval gives NaN where it is <= 0). Projections are split over
    threads. CIL shows a tqdm progress bar on stderr.

    Args:
        transmission: (angle, y, x) or (y, x) transmission (air = 1).
        width_px: Filter width in pixels (> 0).

    Returns:
        float32 absorption-like values (-ln of the filtered T), same shape.

    Raises:
        PdXrayError: If the width is not positive.
        MissingDependencyError: If CIL is not installed.
    """
    if width_px <= 0:
        raise PdXrayError("The Paganin filter width must be positive.")
    framework = cil_module("cil.framework")
    processors = cil_module("cil.processors")
    t = np.asarray(transmission, np.float32)
    stack = t.reshape(-1, *t.shape[-2:])
    pad = math.ceil(6 * width_px)
    # CIL's frequency grid, arange(-N/2, N/2), is off-centre for odd N (shifts the image ~0.5 px): pad to even sizes
    odd_y, odd_x = (stack.shape[1] % 2), (stack.shape[2] % 2)
    padded = np.pad(stack, ((0, 0), (pad, pad + odd_y), (pad, pad + odd_x)), mode="edge")
    filtered = np.empty_like(padded)

    def run(indices: NDArray[np.intp]) -> None:
        if len(indices) == 0:
            return
        part = slice(int(indices[0]), int(indices[-1]) + 1)
        geometry = framework.AcquisitionGeometry.create_Parallel3D().set_panel(padded.shape[:0:-1])
        geometry.set_angles(np.zeros(part.stop - part.start)).set_labels(["angle", "vertical", "horizontal"])
        data = geometry.allocate(None)
        data.fill(padded[part])
        processor = processors.PaganinProcessor(full_retrieval=False)
        processor.set_input(data)
        output = processor.get_output(
            override_geometry={"propagation_distance": 1.0, "pixel_size": 1.0, "magnification": 1.0},
            override_filter={"alpha": width_px**2},  # lengths in pixels
        )
        filtered[part] = np.asarray(output.as_array(), np.float32).reshape(-1, *padded.shape[1:])

    workers = min(len(stack), os.cpu_count() or 1, 32)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(run, np.array_split(np.arange(len(stack)), workers)))
    result = filtered[:, pad : pad + t.shape[-2], pad : pad + t.shape[-1]].reshape(t.shape)
    return np.asarray(-np.log(np.maximum(result, MIN_TRANSMISSION)), np.float32)


def _correction_steps(
    raw: NDArray[Any],
    dark: NDArray[Any] | None,
    flat: NDArray[Any],
    corrections: Corrections | None,
    info: dict[str, Any],
    *,
    every: bool,
) -> Iterator[tuple[str, NDArray[Any]]]:
    """The steps of `prepare_block`, yielding (stage name, block) after each; `prepare_block` keeps the last.

    Blocks are (angle, y, x). A yielded block may be changed in place by the next step: copy what you keep. With
    `every`, plain -ln T ("absorption") is also yielded before Paganin. Zingers replaced and flux levels go to `info`.
    """
    if raw.ndim != 3 or flat.shape != raw.shape[1:] or (dark is not None and dark.shape != raw.shape[1:]):
        raise PdXrayError(f"Expected (angle, y, x) projections with (y, x) references, got {raw.shape}, {flat.shape}.")
    c = corrections or Corrections()
    yield "raw", raw
    if c.defects is not None or c.zinger_k is not None:
        frames, info["zingers"] = remove_outliers(
            raw, dark, defects=c.defects, zinger_k=c.zinger_k, read_noise=c.read_noise
        )
        if c.defects is not None:
            flat = fill_defects(np.array(flat, np.float32), c.defects)
            if dark is not None:
                dark = fill_defects(np.array(dark, np.float32), c.defects)
        yield "outliers", frames
    else:
        frames = np.array(raw, np.float32)
    beam = np.asarray(flat, np.float32) - (0 if dark is None else np.asarray(dark, np.float32))
    if dark is not None:
        frames -= dark
    np.divide(frames, beam, out=frames, where=beam > 0)
    frames[:, beam <= 0] = 1.0  # unlit pixels: treated as air
    yield "transmission", frames
    if c.air_columns:
        info["flux_levels"] = normalise_flux(frames, c.air_columns)
        yield "flux", frames
    if c.paganin_px <= 0 or every:
        yield "absorption", -np.log(np.maximum(frames, MIN_TRANSMISSION))
    if c.paganin_px > 0:
        yield "paganin", paganin_filter(frames, c.paganin_px)


def prepare_block(
    raw: NDArray[Any],
    dark: NDArray[Any] | None,
    flat: NDArray[Any],
    corrections: Corrections | None = None,
    *,
    rows: slice = slice(None),
) -> tuple[NDArray[np.float32], dict[str, Any]]:
    """Raw projections -> absorption, with the preprocessing steps of `corrections` (see the module notes).

    Args:
        raw: (angle, y, x) raw projections of some detector rows (with `row_margin` extra rows on each side where
            available).
        dark, flat: Averaged references for the same rows, (y, x).
        corrections: Steps to apply; None: plain -ln T. `defects` and `read_noise` frames must cover the same rows.
        rows: The rows of the block to return (e.g. without the margins).

    Returns:
        ((angle, kept rows, x) float32 absorption, info: zingers replaced, flux levels).

    Raises:
        PdXrayError: If shapes don't match.
    """
    info: dict[str, Any] = {}
    _, block = deque(_correction_steps(raw, dark, flat, corrections, info, every=False), maxlen=1)[0]  # the last
    return np.ascontiguousarray(block[:, rows, :]), info
