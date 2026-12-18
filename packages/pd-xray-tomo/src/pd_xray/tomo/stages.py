"""Every intermediate stage of the projection preprocessing, to show and compare what each correction does.

The stages are those of `prepare_block` (and so of `reconstruct_rows` and the series run), computed by the same
code; only the steps `corrections` switches on appear, in this order:

    raw           detector counts, native dtype
    outliers      defective pixels filled, zingers replaced (counts, float32)
    transmission  T = (P - D) / (F - D)
    flux          T divided by its mean in the air columns of each projection
    absorption    -ln T
    paganin       Paganin phase retrieval, -ln of the filtered T
    rings         sinograms only: after ring (stripe) removal; this is what FBP reconstructs

Reading a projection touches one frame; a sinogram, one row (plus `row_margin` rows) of every projection.
"""

from typing import Any

import numpy as np
from numpy.typing import NDArray

from pd_xray.core import PdXrayError
from pd_xray.tomo.preprocessing import Corrections, _correction_steps
from pd_xray.tomo.reconstruction import _projection_indices, _read_block, remove_rings

__all__ = ["STAGES", "correction_stages", "projection_stages", "sinogram_stages"]

STAGES = ("raw", "outliers", "transmission", "flux", "absorption", "paganin", "rings")


def correction_stages(
    raw: NDArray[Any],
    dark: NDArray[Any] | None,
    flat: NDArray[Any],
    corrections: Corrections | None = None,
    *,
    rows: slice = slice(None),
) -> tuple[dict[str, NDArray[Any]], dict[str, Any]]:
    """Raw projections -> absorption like `prepare_block`, keeping every intermediate stage.

    Args:
        raw: (angle, y, x) raw projections (with `row_margin` extra rows on each side where available).
        dark, flat: Averaged references for the same rows, (y, x).
        corrections: Steps to apply; None: transmission and -ln T only. `defects` and `read_noise` frames must cover
            the same rows.
        rows: The rows of the block to keep (e.g. without the margins).

    Returns:
        ({stage: (angle, kept rows, x)} in `STAGES` order: "raw" in the native dtype, the others float32;
        info: zingers replaced, flux levels per projection).

    Raises:
        PdXrayError: If shapes don't match.
    """
    info: dict[str, Any] = {}
    stages = {
        name: np.array(block[:, rows, :])  # a copy: later steps change blocks in place
        for name, block in _correction_steps(raw, dark, flat, corrections, info, every=True)
    }
    return stages, info


def _whole_frames(shape: tuple[int, ...], flat: NDArray[Any], dark: NDArray[Any] | None, c: Corrections) -> None:
    for name, frame in (("flat", flat), ("dark", dark), ("defects", c.defects)):
        if frame is not None and frame.shape != shape[-2:]:
            raise PdXrayError(f"The {name} frame is {frame.shape}; it must be a whole frame {shape[-2:]}.")


def projection_stages(
    projections: Any,
    index: int,
    *,
    flat: NDArray[Any],
    dark: NDArray[Any] | None = None,
    corrections: Corrections | None = None,
    time: int | None = None,
) -> tuple[dict[str, NDArray[Any]], dict[str, Any]]:
    """Every preprocessing stage of one whole projection.

    Args:
        projections: (angle, y, x) raw projections, e.g. `TomoScan.projections`; with `time`, (time, angle, y, x).
            Only the frame is read.
        index: Projection (angle index).
        flat, dark: Averaged references, whole frames (y, x).
        corrections: Steps to apply (whole-frame `defects` / `read_noise`); None: transmission and -ln T only.
            `rings` and `pad` act on sinograms and are not used here.
        time: Time step of a series; None for (angle, y, x) projections.

    Returns:
        ({stage: (y, x)}, info), see `correction_stages`.

    Raises:
        PdXrayError: If `index` or `time` is out of range or the frames don't fit.
    """
    shape = tuple(projections.shape)
    n = shape[-3]
    if not 0 <= index < n:
        raise PdXrayError(f"Projection {index} is out of range for {n} projections.")
    if time is not None and not 0 <= time < shape[0]:
        raise PdXrayError(f"Time step {time} is out of range for {shape[0]} time steps.")
    c = corrections or Corrections()
    _whole_frames(shape, flat, dark, c)
    raw = np.asarray(projections[index] if time is None else projections[time, index])[None]
    stages, info = correction_stages(raw, dark, flat, c)
    return {name: block[0] for name, block in stages.items()}, info


def sinogram_stages(
    projections: Any,
    row: int,
    *,
    flat: NDArray[Any],
    dark: NDArray[Any] | None = None,
    corrections: Corrections | None = None,
    projections_used: slice | None = None,
    time: int | None = None,
) -> tuple[dict[str, NDArray[Any]], dict[str, Any]]:
    """Every preprocessing stage of one sinogram, up to the ring removal before FBP (as in `reconstruct_rows`).

    Args:
        projections: (angle, y, x) raw projections; with `time`, (time, angle, y, x). Reads `row` plus
            `row_margin(corrections)` rows on each side, of the used projections.
        row: Detector row.
        flat, dark: Averaged references, whole frames (y, x).
        corrections: Steps to apply; with `rings`, a last "rings" stage. `pad` is left to the reconstruction.
        projections_used: Which projections, e.g. one tomogram's `slice(t * P, (t + 1) * P)`; None: all.
        time: Time step of a series; None for (angle, y, x) projections.

    Returns:
        ({stage: (angle, x)}, info), see `correction_stages`. The last stage is the sinogram FBP reconstructs
        (before `pad`).

    Raises:
        PdXrayError: If `row` is out of range or the inputs don't fit.
        MissingDependencyError: If Paganin or rings are asked for and CIL is not installed.
    """
    height = tuple(projections.shape)[-2]
    if not 0 <= row < height:
        raise PdXrayError(f"Row {row} is out of range; the projections have {height} rows (0 to {height - 1}).")
    c = corrections or Corrections()
    used = _projection_indices(tuple(projections.shape)[-3], projections_used)
    raw, block_dark, block_flat, block_corrections, kept = _read_block(
        projections, range(row, row + 1), used, time, flat, dark, c
    )
    stages, info = correction_stages(raw, block_dark, block_flat, block_corrections, rows=kept)
    sinograms = {name: block[:, 0, :] for name, block in stages.items()}
    if c.rings is not None:
        sinograms["rings"] = remove_rings(sinograms[list(sinograms)[-1]], **c.rings)
    return sinograms, info
