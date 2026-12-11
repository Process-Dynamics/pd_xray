"""Tomography projection corrections. Kept apart from the radiography operations (`pd_xray.processing`) on purpose:
the two workflows evolve separately.

Flat/dark correction turns a raw projection into transmission T = (P - D) / (F - D) (0 = no beam, 1 = full beam),
with D and F the averaged dark and flat frames. Reconstruction needs absorption (line integrals) -ln T.
"""

from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from pd_xray.core import PdXrayError

__all__ = ["MIN_TRANSMISSION", "OUTPUTS", "Output", "flat_field_correct"]

Output = Literal["transmission", "absorption"]
OUTPUTS: tuple[Output, ...] = ("transmission", "absorption")
MIN_TRANSMISSION = 1e-6  # T is clipped to this before -ln, so ln(0) never happens


def flat_field_correct(
    projection: NDArray[Any],
    dark: NDArray[Any] | None,
    flat: NDArray[Any],
    output: Output = "transmission",
) -> NDArray[np.float32]:
    """Flat/dark-correct a projection, or a stack of them (a tomogram, a sinogram).

    Args:
        projection: Raw projection (y, x), or a stack (…, y, x); any numeric dtype. A sinogram (angle, x) works with
            the references' row: `flat_field_correct(series[t, :, row], dark[row], flat[row])`.
        dark: Averaged dark frame matching the projection's last axes, or None (no dark subtraction).
        flat: Averaged flat frame matching the projection's last axes.
        output: "transmission": T = (P - D) / (F - D). "absorption": -ln T, with T clipped to `MIN_TRANSMISSION`.

    Returns:
        float32, the projection's shape. Pixels where F <= D (dead or unlit) are 0 in both outputs.

    Raises:
        PdXrayError: If the shapes differ or `output` is unknown.
    """
    if output not in OUTPUTS:
        raise PdXrayError(f"Unknown output '{output}'; use one of {', '.join(OUTPUTS)}.")
    for name, reference in (("dark", dark), ("flat", flat)):
        if reference is not None and projection.shape[projection.ndim - reference.ndim :] != reference.shape:
            raise PdXrayError(f"The {name} frame is {reference.shape}, but projections are {projection.shape}.")
    signal = np.asarray(projection, np.float32)
    beam = np.asarray(flat, np.float32)
    if dark is not None:
        signal = signal - dark
        beam = beam - dark
    lit = np.broadcast_to(beam > 0, signal.shape)  # references apply to every frame of a stack
    result = np.zeros(signal.shape, np.float32)
    np.divide(signal, beam, out=result, where=lit)
    if output == "absorption":
        result[lit] = -np.log(np.maximum(result[lit], MIN_TRANSMISSION))
    return result
