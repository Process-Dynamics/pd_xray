"""Parallel-beam reconstruction with CIL (Core Imaging Library) and its ASTRA GPU backend: centre of rotation, one
slice, and a whole tomogram written slab by slab.

CIL and ASTRA are not on PyPI. They are imported only when used; `python3 install.py` in the repository sets them
up (aarch64: CIL built from source, FBP filtering in SciPy). On x86 by hand:
`conda install -c conda-forge -c ccpi cil=26.0.0 astra-toolbox=2.5.0 matplotlib-base` (CIL's processors need
matplotlib).

Conventions:
- Sinograms are absorption (-ln T), (angle, x), float32. `sinogram(..., output="absorption")` gives them.
- Angles are one per projection; their unit is always stated ("degree" or "radian"), never guessed.
- The centre of rotation is an offset in pixels from the detector centre, positive towards higher columns:
  rotation axis column = (width - 1) / 2 + offset.
- Reconstructed values are attenuation per pixel (per `pixel_size` unit if given). A slice is (y, x), N x N with
  N = detector width; a volume is (z, y, x), z = detector row.
"""

import dataclasses
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from pd_xray.core import (
    CancelToken,
    PdXrayError,
    Progress,
    ProgressCallback,
)
from pd_xray.io.hdf5 import h5py_module
from pd_xray.tomo._cil import cil_module
from pd_xray.tomo.preprocessing import Corrections, prepare_block, row_margin

__all__ = [
    "CENTRE_METHODS",
    "AngleUnit",
    "CentreMethod",
    "acquisition_geometry",
    "find_centre",
    "reconstruct_rows",
    "reconstruct_slice",
    "reconstruct_tomogram",
    "remove_rings",
]

logger = logging.getLogger(__name__)

AngleUnit = Literal["degree", "radian"]
CentreMethod = Literal["mirror", "xcorrelation", "sharpness"]
CENTRE_METHODS: tuple[CentreMethod, ...] = ("mirror", "xcorrelation", "sharpness")


def _checked_angles(angles: Sequence[float] | NDArray[Any], unit: str, n: int) -> NDArray[np.float64]:
    if unit not in ("degree", "radian"):
        raise PdXrayError(f"Unknown angle unit '{unit}'; use 'degree' or 'radian'.")
    values = np.asarray(angles, np.float64).ravel()
    if len(values) != n:
        raise PdXrayError(f"{len(values)} angles for {n} projections; give one angle per projection.")
    if not np.all(np.isfinite(values)):
        raise PdXrayError("The angles contain NaN or infinite values.")
    return values


def acquisition_geometry(
    angles: Sequence[float] | NDArray[Any],
    angle_unit: AngleUnit,
    width: int,
    rows: int | None = None,
    centre_offset: float = 0.0,
    pixel_size: float = 1.0,
) -> Any:
    """CIL parallel-beam acquisition geometry, with labels in ASTRA's order.

    Use it to go beyond FBP in a notebook (e.g. iterative methods in `cil.optimisation`).

    Args:
        angles: Rotation angle of each projection.
        angle_unit: "degree" or "radian".
        width: Detector columns (x).
        rows: Detector rows for a 3D geometry, labels (vertical, angle, horizontal); None: 2D, (angle, horizontal).
        centre_offset: Centre of rotation offset in pixels (see the module notes).
        pixel_size: Detector pixel size; reconstructed values are then per this unit of length.

    Returns:
        `cil.framework.AcquisitionGeometry`.

    Raises:
        PdXrayError: If the angle unit is unknown or the angles aren't finite.
        MissingDependencyError: If CIL is not installed.
    """
    framework = cil_module("cil.framework")
    values = _checked_angles(angles, angle_unit, len(np.asarray(angles).ravel()))
    if rows is None:
        geometry = framework.AcquisitionGeometry.create_Parallel2D()
        geometry.set_panel(int(width), pixel_size=pixel_size)
        labels = ["angle", "horizontal"]
    else:
        geometry = framework.AcquisitionGeometry.create_Parallel3D()
        geometry.set_panel((int(width), int(rows)), pixel_size=(pixel_size, pixel_size))
        labels = ["vertical", "angle", "horizontal"]
    geometry.set_angles(values, angle_unit=angle_unit)
    geometry.set_labels(labels)
    geometry.set_centre_of_rotation(float(centre_offset), distance_units="pixels")
    return geometry


def _sinogram_data(sinogram: NDArray[Any], angles: Any, angle_unit: AngleUnit, centre_offset: float) -> Any:
    sinogram = np.asarray(sinogram)
    if sinogram.ndim != 2:
        raise PdXrayError(f"A sinogram is 2D (angle, x), got shape {sinogram.shape}.")
    _checked_angles(angles, angle_unit, sinogram.shape[0])
    geometry = acquisition_geometry(angles, angle_unit, sinogram.shape[1], None, centre_offset)
    data = geometry.allocate(None)
    data.fill(np.ascontiguousarray(sinogram, np.float32))
    return data


def _degrees(angles: Any, angle_unit: AngleUnit) -> NDArray[np.float64]:
    values = np.asarray(angles, np.float64).ravel()
    return values if angle_unit == "degree" else np.degrees(values)


def _mirror_centre(
    sinogram: NDArray[np.float32], degrees: NDArray[np.float64], tolerance: float, search_range: int
) -> float:
    """Offset minimising the RMS difference between rows ~180° apart, one mirrored about the axis (NumPy only)."""
    width = sinogram.shape[1]
    pairs = []
    for i in range(len(degrees)):
        j = int(np.argmin(np.abs(degrees - (degrees[i] + 180))))
        if abs(degrees[j] - degrees[i] - 180) <= tolerance:
            pairs.append((i, j))
    if not pairs:
        raise PdXrayError(
            f"Centre of rotation (mirror): no two projections are 180 ± {tolerance:.3g}° apart "
            f"(angles {degrees.min():.2f} to {degrees.max():.2f}°). Give a larger angle_tolerance (degrees)."
        )
    pairs = pairs[:: max(1, len(pairs) // 16)][:16]  # at most 16 pairs, spread over the scan
    first = sinogram[[i for i, _ in pairs]].astype(np.float64)
    second = sinogram[[j for _, j in pairs]].astype(np.float64)
    x = np.arange(width, dtype=np.float64)

    def cost(offset: float) -> float:
        mirrored_x = 2 * ((width - 1) / 2 + offset) - x
        inside = (mirrored_x >= 0) & (mirrored_x <= width - 1)
        if inside.sum() < width // 4:
            return float("inf")
        values = np.stack([np.interp(mirrored_x[inside], x, row) for row in second])
        return float(np.mean((first[:, inside] - values) ** 2))

    coarse = np.arange(-search_range, search_range + 0.25, 0.5)
    best = float(coarse[int(np.argmin([cost(o) for o in coarse]))])
    fine = np.arange(best - 1.0, best + 1.0001, 0.02)
    return float(fine[int(np.argmin([cost(o) for o in fine]))])


def find_centre(
    sinogram: NDArray[Any],
    angles: Sequence[float] | NDArray[Any],
    angle_unit: AngleUnit,
    method: CentreMethod = "mirror",
    *,
    angle_tolerance: float | None = None,
    search_range: int | None = None,
    initial_binning: int | None = None,
    smoothing: float = 0.0,
) -> float:
    """Centre of rotation offset from one absorption sinogram.

    For noisy data, average a few tens of rows first (`sinogram` of a block's mean over rows): the centre changes
    slowly with height, the noise does not.

    Args:
        sinogram: Absorption sinogram (angle, x).
        angles: Rotation angle of each projection.
        angle_unit: "degree" or "radian".
        method: "mirror" (default, NumPy): the offset that minimises the RMS difference between rows ~180° apart, one
            mirrored about the axis; uses up to 16 such pairs, insensitive to a constant baseline. On real data it
            varied by < 0.05 px over the height where "xcorrelation" scattered by ±0.3 px. "xcorrelation" (CIL):
            cross-correlates the first projection with the mirrored one closest to 180° later. "sharpness" (CIL):
            reconstructs the slice for many offsets (GPU) and keeps the sharpest; any angle set, but on wide detectors
            (~2000 px) its score jumps between whole and half-pixel offsets, so CIL's search often fails or ends far
            off; there, use `smoothing` ~3, `initial_binning` ~4 and a `search_range` ~100.
        angle_tolerance: "mirror", "xcorrelation": allowed distance from 180°, in degrees. None: two angle steps.
        search_range: "mirror", "sharpness": pixels searched either side of the detector centre (default width / 4).
        initial_binning: "sharpness": binning of CIL's coarse search (CIL default: width / 128, at most 16).
        smoothing: "sharpness": Gaussian sigma (pixels) along x applied to the sinogram first; 0: none.

    Returns:
        The offset in pixels from the detector centre (positive: higher columns). Check it by eye with
        `reconstruct_slice` before using it for a whole tomogram.

    Raises:
        PdXrayError: If the inputs don't fit, or the method fails (e.g. no projection 180° from another).
        MissingDependencyError: If CIL is not installed ("xcorrelation", "sharpness").
    """
    if method not in CENTRE_METHODS:
        raise PdXrayError(f"Unknown method '{method}'; use one of {', '.join(CENTRE_METHODS)}.")
    sinogram = np.asarray(sinogram, np.float32)
    if sinogram.ndim != 2:
        raise PdXrayError(f"A sinogram is 2D (angle, x), got shape {sinogram.shape}.")
    degrees = _degrees(_checked_angles(angles, angle_unit, sinogram.shape[0]), angle_unit)
    if angle_tolerance is None:
        angle_tolerance = 2 * float(np.median(np.abs(np.diff(degrees)))) if len(degrees) > 1 else 0.1
    if method == "mirror":
        offset = _mirror_centre(sinogram, degrees, angle_tolerance, search_range or sinogram.shape[1] // 4)
        logger.info("Centre of rotation (mirror): offset %.2f px", offset)
        return offset
    processors = cil_module("cil.processors")
    if method == "sharpness" and smoothing > 0:
        from scipy.ndimage import gaussian_filter1d

        sinogram = gaussian_filter1d(sinogram, smoothing, axis=1)
    if method == "xcorrelation":
        # CIL correlates the raw profiles; a baseline (e.g. air at -ln T ~ 1 when flats and projections differ in
        # beam intensity) pulls an unnormalised correlation towards zero shift. Bring air to ~0 first.
        sinogram = sinogram - np.float32(np.percentile(sinogram, 1))
    data = _sinogram_data(sinogram, angles, angle_unit, 0.0)
    if method == "sharpness":
        corrector = processors.CentreOfRotationCorrector.image_sharpness(
            backend="astra", search_range=search_range, initial_binning=initial_binning
        )
        hint = " Try method='mirror', or smoothing=3, initial_binning=4, search_range=100."
    else:
        corrector = processors.CentreOfRotationCorrector.xcorrelation(ang_tol=angle_tolerance)
        hint = " Give a larger angle_tolerance (degrees), or use method='sharpness'."
    try:
        corrector.set_input(data)
        found = corrector.get_output()
    except ValueError as error:  # CIL explains the problem (e.g. no projection 180° apart)
        raise PdXrayError(f"Centre of rotation ({method}): {' '.join(str(error).split())}{hint}") from error
    offset = float(found.geometry.get_centre_of_rotation(distance_units="pixels")["offset"][0])
    logger.info("Centre of rotation (%s): offset %.2f px", method, offset)
    return offset


def remove_rings(sinograms: NDArray[Any], decNum: int = 4, wname: str = "db10", sigma: float = 1.5) -> NDArray[Any]:  # noqa: N803
    """Remove vertical stripes (rings in the slices) with CIL's `RingRemover` (wavelet-Fourier, Münch et al. 2009).

    Args:
        sinograms: Absorption sinogram (angle, x), or several (row, angle, x).
        decNum: Wavelet decomposition levels; more removes wider stripes.
        wname: PyWavelets wavelet name, e.g. "db10".
        sigma: Damping width in Fourier space; larger is stronger (and removes more real vertical structure).

    Returns:
        float32, same shape.

    Raises:
        MissingDependencyError: If CIL is not installed.
    """
    processors = cil_module("cil.processors")
    framework = cil_module("cil.framework")
    values = np.ascontiguousarray(sinograms, np.float32)
    if values.ndim == 2:
        geometry = framework.AcquisitionGeometry.create_Parallel2D().set_panel(values.shape[1])
        geometry.set_angles(np.arange(values.shape[0], dtype=np.float64)).set_labels(["angle", "horizontal"])
    else:
        geometry = framework.AcquisitionGeometry.create_Parallel3D().set_panel((values.shape[2], values.shape[0]))
        geometry.set_angles(np.arange(values.shape[1], dtype=np.float64))
        geometry.set_labels(["vertical", "angle", "horizontal"])
    data = geometry.allocate(None)
    data.fill(values)
    result = processors.RingRemover(decNum=decNum, wname=wname, sigma=sigma, info=False)(data)
    return np.asarray(result.as_array(), np.float32).reshape(values.shape)


def _filter_rows(fbp: Any, acquisition_data: Any) -> None:
    """SciPy version of CIL's IPP-only FBP filtering (`filter_projections_*` in CIL 26 `FBP_filtering.cpp`).

    In place, per detector row: multiply by the weights, zero-pad to 2^fft_order centred, multiply the FFT by the
    filter, take the real inverse FFT and crop back. The preset filters are real and symmetric, so rfft/irfft give the
    same result as the C code's complex FFT.
    """
    geometry = acquisition_data.geometry
    if fbp._weights is None or fbp._weights.shape[0] != geometry.pixel_num_v:
        fbp._calculate_weights(geometry)
    weights = fbp._weights  # (vertical, horizontal)
    by_layout = {
        ("angle", "vertical", "horizontal"): weights,
        ("vertical", "angle", "horizontal"): weights[:, None, :],
        ("angle", "horizontal"): weights[0],
        ("vertical", "horizontal"): weights,
    }
    labels = tuple(geometry.dimension_labels)
    if labels not in by_layout:
        raise PdXrayError(f"FBP filtering: unsupported data layout {labels}.")
    from scipy import fft as scipy_fft

    array = acquisition_data.array  # float32, filtered in place
    width, columns = 2**fbp.fft_order, array.shape[-1]
    offset = (width - columns) // 2
    response = np.asarray(fbp.get_filter_array(), np.float32)[: width // 2 + 1]
    weighted = np.broadcast_to(by_layout[labels], array.shape)
    padded = np.zeros((*array.shape[1:-1], width), np.float32)
    for i in range(array.shape[0]):  # one angle (or row) at a time: bounded memory
        padded[..., offset : offset + columns] = array[i] * weighted[i]
        spectrum = scipy_fft.rfft(padded, axis=-1, workers=-1) * response
        array[i] = scipy_fft.irfft(spectrum, n=width, axis=-1, workers=-1)[..., offset : offset + columns]


def _cil_fbp(data: Any) -> Any:
    """CIL's FBP reconstructor (ASTRA backend); filtering with SciPy where CIL was built without Intel IPP (x86 only).

    Without IPP, `cil.recon.FBP` refuses to start, although only its filtering needs IPP: the subclass skips that
    check and replaces the filtering. Matches CIL 26 (`FBP.__init__`, `GenericFilteredBackProjection.__init__`).
    """
    recon = cil_module("cil.recon")
    if cil_module("cil.recon.FBP").has_ipp:
        return recon.FBP(data, backend="astra")

    class ScipyFBP(recon.FBP):  # type: ignore[misc,name-defined]
        def __init__(self, data: Any) -> None:
            recon.Reconstructor.__init__(self, data, None, "astra")
            self._fft_order = self._default_fft_order()
            self.set_filter("ram-lak")
            self.set_filter_inplace(False)
            self._weights = None
            self.set_split_processing(False)

        def _pre_filtering(self, acquisition_data: Any) -> None:
            _filter_rows(self, acquisition_data)

    return ScipyFBP(data)


def _fbp(data: Any, width: int, pad: int, filter: str, cutoff: float) -> NDArray[np.float32]:
    """FBP of CIL acquisition data (padded by `pad` columns), cropped back to width x width slices."""
    fbp = _cil_fbp(data)
    fbp.set_filter(filter, cutoff)
    image = np.asarray(fbp.run(verbose=0).as_array(), np.float32)
    return image[..., pad : pad + width, pad : pad + width] if pad else image


def reconstruct_slice(
    sinogram: NDArray[Any],
    angles: Sequence[float] | NDArray[Any],
    angle_unit: AngleUnit,
    centre_offset: float = 0.0,
    filter: str = "ram-lak",
    *,
    cutoff: float = 1.0,
    pad: int = 0,
) -> NDArray[np.float32]:
    """Filtered back-projection of one absorption sinogram (CIL FBP, ASTRA on the GPU).

    Args:
        sinogram: Absorption sinogram (angle, x).
        angles: Rotation angle of each projection.
        angle_unit: "degree" or "radian".
        centre_offset: Centre of rotation offset in pixels (see `find_centre`).
        filter: CIL FBP filter: "ram-lak", "shepp-logan", "cosine", "hamming" or "hann".
        cutoff: Filter cutoff as a fraction of the Nyquist frequency (1: none; lower is smoother).
        pad: Columns of edge values added on each side before FBP (against a bright rim at the edge of the field of
            view), removed from the slice.

    Returns:
        The slice (y, x), float32, N x N with N = sinogram width: attenuation per pixel.

    Raises:
        PdXrayError: If the inputs don't fit.
        MissingDependencyError: If CIL is not installed.
    """
    values = np.asarray(sinogram, np.float32)
    width = values.shape[-1]
    if pad:
        values = np.pad(values, ((0, 0), (pad, pad)), mode="edge")
    data = _sinogram_data(values, angles, angle_unit, centre_offset)
    return _fbp(data, width, pad, filter, cutoff)


def _projection_indices(n_angles: int, projections_used: slice | None) -> range:
    used = range(n_angles)[projections_used or slice(None)]
    if len(used) < 2:
        raise PdXrayError(f"projections_used {projections_used} leaves fewer than 2 of {n_angles} projections.")
    return used


def _read_block(
    projections: Any,
    rows: range,
    used: range,
    time: int | None,
    flat: NDArray[Any],
    dark: NDArray[Any] | None,
    corrections: Corrections,
) -> tuple[NDArray[Any], NDArray[Any] | None, NDArray[Any], Corrections, slice]:
    """Rows `rows` of the `used` projections plus `row_margin` rows on each side, with references and corrections
    cut to the same rows.

    Returns:
        (raw (angle, block rows, x), dark rows or None, flat rows, corrections for the block, the kept rows within
        the block).

    Raises:
        PdXrayError: If the rows or whole-frame inputs don't fit the projections.
    """
    height, width = tuple(projections.shape)[-2:]
    if rows.step != 1 or len(rows) == 0 or rows.start < 0 or rows.stop > height:
        raise PdXrayError(f"Rows must be a non-empty range with step 1 within 0 to {height}, got {rows}.")
    c = corrections
    for name, frame in (("flat", flat), ("dark", dark), ("defects", c.defects)):
        if frame is not None and frame.shape != (height, width):
            raise PdXrayError(f"The {name} frame is {frame.shape}; it must be a whole frame {(height, width)}.")
    margin = row_margin(c)
    lo, hi = max(0, rows.start - margin), min(height, rows.stop + margin)
    key = (slice(used.start, used.stop, used.step), slice(lo, hi), slice(None))
    raw = np.asarray(projections[key] if time is None else projections[(time,) + key])  # (angle, rows, x)
    if c.defects is not None or np.ndim(c.read_noise) == 2:
        noise = c.read_noise[lo:hi] if np.ndim(c.read_noise) == 2 else c.read_noise  # type: ignore[index]
        c = dataclasses.replace(c, defects=None if c.defects is None else c.defects[lo:hi], read_noise=noise)
    block_dark = None if dark is None else dark[lo:hi]
    return raw, block_dark, flat[lo:hi], c, slice(rows.start - lo, rows.stop - lo)


def reconstruct_rows(
    projections: Any,
    rows: range,
    angles: Sequence[float] | NDArray[Any],
    angle_unit: AngleUnit,
    *,
    flat: NDArray[Any],
    dark: NDArray[Any] | None = None,
    centre_offset: float = 0.0,
    corrections: Corrections | None = None,
    projections_used: slice | None = None,
    time: int | None = None,
    filter: str = "ram-lak",
    cutoff: float = 1.0,
) -> NDArray[np.float32]:
    """Reconstruct some detector rows in memory, with preprocessing: one slab of `reconstruct_tomogram`.

    Reads rows `rows` of the used projections plus `row_margin(corrections)` rows on each side (for the 3x3 median
    and Paganin), preprocesses them (`prepare_block`), removes rings (`corrections.rings`), pads and runs 3D FBP.

    Args:
        projections: (angle, y, x) raw projections, e.g. `TomoScan.projections`; with `time`, (time, angle, y, x).
        rows: Detector rows (step 1).
        angles: Rotation angle of every projection (all of them, also those not used).
        angle_unit: "degree" or "radian".
        flat, dark: Averaged references, whole frames (y, x).
        centre_offset: Centre of rotation offset in pixels.
        corrections: Preprocessing; None: plain -ln T.
        projections_used: Which projections to use, e.g. slice(1, None) to drop a bad first one; None: all.
        time: Time step of a series; None for (angle, y, x) projections.
        filter, cutoff: FBP filter (see `reconstruct_slice`).

    Returns:
        (z, y, x) float32 slices, z = rows.

    Raises:
        PdXrayError: If the inputs don't fit.
        MissingDependencyError: If CIL is not installed.
    """
    n_angles, _, width = tuple(projections.shape)[-3:]
    values = _checked_angles(angles, angle_unit, n_angles)
    used = _projection_indices(n_angles, projections_used)
    c = corrections or Corrections()
    raw, block_dark, block_flat, block_corrections, kept = _read_block(projections, rows, used, time, flat, dark, c)
    absorption, _ = prepare_block(raw, block_dark, block_flat, block_corrections, rows=kept)
    del raw
    sinograms = absorption.transpose(1, 0, 2)  # (row, angle, x), ASTRA order
    if c.rings is not None:
        sinograms = remove_rings(sinograms, **c.rings)
    if c.pad:
        sinograms = np.pad(sinograms, ((0, 0), (0, 0), (c.pad, c.pad)), mode="edge")
    geometry = acquisition_geometry(
        values[used.start : used.stop : used.step], angle_unit, sinograms.shape[2], len(rows), centre_offset
    )
    data = geometry.allocate(None)
    data.fill(np.ascontiguousarray(sinograms))
    del absorption, sinograms
    return _fbp(data, width, c.pad, filter, cutoff).reshape(len(rows), width, width)


def reconstruct_tomogram(
    projections: Any,
    destination: str | Path,
    angles: Sequence[float] | NDArray[Any],
    angle_unit: AngleUnit,
    *,
    flat: NDArray[Any],
    dark: NDArray[Any] | None = None,
    centre_offset: float = 0.0,
    corrections: Corrections | None = None,
    projections_used: slice | None = None,
    time: int | None = None,
    rows: range | None = None,
    slab_rows: int = 32,
    filter: str = "ram-lak",
    cutoff: float = 1.0,
    dataset: str = "volume",
    overwrite: bool = False,
    progress: ProgressCallback | None = None,
    cancel: CancelToken | None = None,
) -> Path:
    """Reconstruct a whole tomogram (or some detector rows) into an HDF5 volume, `slab_rows` rows at a time.

    Each slab is `reconstruct_rows`: those rows of every used projection (plus margins for the 3x3 median and
    Paganin) are read, preprocessed with `corrections`, cleaned of rings, reconstructed with FBP on the GPU and
    written. Memory: about 4 B * (slab_rows + 2 margins) * angles * width + 4 B * slab_rows * width**2, on the host
    and the GPU, so the tomogram never has to fit in memory. Slabs give the same slices as one big block.

    The volume is written to "<destination>.partial" and renamed when complete; on an error or cancel the partial
    file is deleted.

    Args:
        projections: (angle, y, x) raw projections, e.g. `TomoScan.projections`; with `time`, a (time, angle, y, x)
            series such as `TomoSeries`.
        destination: The HDF5 file to write.
        angles: Rotation angle of every projection.
        angle_unit: "degree" or "radian".
        flat: Averaged flat frame (y, x).
        dark: Averaged dark frame (y, x), or None.
        centre_offset: Centre of rotation offset in pixels (see `find_centre`).
        corrections: Preprocessing (bad pixels, zingers, flux, Paganin, rings, padding); None: plain -ln T.
        projections_used: Which projections to use, e.g. slice(1, None); None: all.
        time: Time step of a series; None for (angle, y, x) projections.
        rows: Detector rows to reconstruct (consecutive, step 1); None: all.
        slab_rows: Rows reconstructed at once.
        filter, cutoff: FBP filter (see `reconstruct_slice`).
        dataset: Dataset name in the file.
        overwrite: Replace an existing `destination`.
        progress: Called after each slab with rows done / rows total.
        cancel: Checked between slabs.

    Returns:
        `destination`. Its dataset is (z, y, x) float32, chunked per slice; attributes record the centre offset, rows,
        filter, preprocessing and angles.

    Raises:
        PdXrayError: If the inputs don't fit or `destination` exists (without `overwrite`).
        OperationCancelledError: If cancelled (nothing is left behind).
        MissingDependencyError: If CIL is not installed.
    """
    h5py = h5py_module()
    shape = tuple(projections.shape)
    expected = 3 if time is None else 4
    if len(shape) != expected:
        raise PdXrayError(f"Expected {expected}D projections, got shape {shape}.")
    if time is not None and not 0 <= time < shape[0]:
        raise PdXrayError(f"Time step {time} is out of range for {shape[0]} time steps.")
    n_angles, height, width = shape[-3:]
    _checked_angles(angles, angle_unit, n_angles)
    used = _projection_indices(n_angles, projections_used)
    for name, reference in (("dark", dark), ("flat", flat)):
        if reference is not None and reference.shape != (height, width):
            raise PdXrayError(f"The {name} frame is {reference.shape}; it must be a whole frame {(height, width)}.")
    rows = range(height) if rows is None else rows
    if rows.step != 1 or len(rows) == 0 or rows.start < 0 or rows.stop > height:
        raise PdXrayError(f"Rows must be a non-empty range with step 1 within 0 to {height}, got {rows}.")
    if slab_rows < 1:
        raise PdXrayError("slab_rows must be at least 1.")
    destination = Path(destination)
    if destination.exists() and not overwrite:
        raise PdXrayError(f"{destination} exists; choose another file or pass overwrite=True.")
    partial = destination.with_name(destination.name + ".partial")

    total = len(rows)
    started = time_now = perf_counter()
    try:
        with h5py.File(partial, "w") as file:
            volume = file.create_dataset(dataset, (total, width, width), np.float32, chunks=(1, width, width))
            volume.attrs.update(
                {
                    "axes": ["z", "y", "x"],
                    "units": "1/pixel",
                    "first_row": rows.start,
                    "centre_offset_px": float(centre_offset),
                    "filter": filter,
                    "filter_cutoff": float(cutoff),
                    "n_angles": len(used),
                    "projections_used": [used.start, used.stop, used.step],
                    "angle_unit": angle_unit,
                    "corrections": json.dumps((corrections or Corrections()).summary()),
                    "method": "FBP (CIL, ASTRA)",
                }
            )
            for start in range(rows.start, rows.stop, slab_rows):
                if cancel is not None:
                    cancel.raise_if_cancelled()
                stop = min(start + slab_rows, rows.stop)
                slices = reconstruct_rows(
                    projections,
                    range(start, stop),
                    angles,
                    angle_unit,
                    flat=flat,
                    dark=dark,
                    centre_offset=centre_offset,
                    corrections=corrections,
                    projections_used=projections_used,
                    time=time,
                    filter=filter,
                    cutoff=cutoff,
                )
                volume[start - rows.start : stop - rows.start] = slices
                done = stop - rows.start
                time_now = perf_counter()
                logger.debug("Rows %d-%d reconstructed (%.1f s so far)", start, stop - 1, time_now - started)
                if progress is not None:
                    progress(Progress(done, total, f"Reconstructed rows {rows.start}-{stop - 1}"))
        partial.replace(destination)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    logger.info("Reconstructed %d rows into %s in %.1f s", total, destination, time_now - started)
    return destination
