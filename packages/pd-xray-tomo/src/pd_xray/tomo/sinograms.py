"""Sinograms: one detector row of every projection of a tomogram, (angle, x).

For parallel-beam data each row reconstructs into one slice on its own, so a sinogram is the unit that reconstruction
and checks of the centre of rotation and rings work on. Reading one only touches that row of each projection.
"""

from typing import Any

import numpy as np
from numpy.typing import NDArray

from pd_xray.core import PdXrayError
from pd_xray.tomo.correction import Output, flat_field_correct

__all__ = ["sinogram"]


def sinogram(
    projections: Any,
    row: int,
    *,
    time: int | None = None,
    dark: NDArray[Any] | None = None,
    flat: NDArray[Any] | None = None,
    output: Output = "transmission",
) -> NDArray[Any]:
    """Read the sinogram of one detector row, optionally flat/dark-corrected.

    Args:
        projections: (angle, y, x) projections, e.g. `TomoScan.projections`; or, with `time`, a (time, angle, y, x)
            series such as `TomoSeries`. Anything indexable like a NumPy array (lazy datasets read only the row).
        row: Detector row (y index).
        time: Time step of a (time, angle, y, x) series; None for (angle, y, x) projections.
        dark: Averaged dark frame (y, x) (e.g. from `average_references`), or None. Needs `flat`.
        flat: Averaged flat frame (y, x). Given: the result is corrected with the references' `row`.
        output: With `flat`: "transmission" or "absorption" (see `flat_field_correct`).

    Returns:
        (angle, x): the native dtype without `flat`; float32 with it.

    Raises:
        PdXrayError: If `row` or `time` is out of range, the data has the wrong number of axes, `dark` is given
            without `flat`, or the references are not (y, x) frames of the projections' size.
    """
    shape = tuple(projections.shape)
    expected = 3 if time is None else 4
    if len(shape) != expected:
        hint = " Give `time` for a (time, angle, y, x) series." if len(shape) == 4 else ""
        raise PdXrayError(f"Expected {expected}D projections, got shape {shape}.{hint}")
    height = shape[-2]
    if not 0 <= row < height:
        raise PdXrayError(f"Row {row} is out of range; the projections have {height} rows (0 to {height - 1}).")
    if time is not None and not 0 <= time < shape[0]:
        raise PdXrayError(f"Time step {time} is out of range for {shape[0]} time steps.")
    if dark is not None and flat is None:
        raise PdXrayError("A dark frame needs a flat frame for the correction.")
    for name, reference in (("dark", dark), ("flat", flat)):
        if reference is not None and reference.shape != shape[-2:]:
            raise PdXrayError(f"The {name} frame is {reference.shape}; it must be a whole frame {shape[-2:]}.")
    raw = np.asarray(projections[:, row, :] if time is None else projections[time, :, row, :])
    if flat is None:
        return raw
    return flat_field_correct(raw, None if dark is None else dark[row], flat[row], output)
