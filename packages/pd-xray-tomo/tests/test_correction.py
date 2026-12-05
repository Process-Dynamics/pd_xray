import numpy as np
import pytest

from pd_xray.core import PdXrayError
from pd_xray.tomo import MIN_TRANSMISSION, flat_field_correct


def test_transmission_and_absorption() -> None:
    projection = np.array([[110, 60, 10, 50]], np.uint16)
    dark = np.array([[10, 10, 10, 50]], np.float32)
    flat = np.array([[210, 110, 110, 40]], np.float32)  # last pixel: flat below dark (dead)
    t = flat_field_correct(projection, dark, flat)
    assert t.dtype == np.float32 and np.allclose(t, [[0.5, 0.5, 0.0, 0.0]])
    a = flat_field_correct(projection, dark, flat, "absorption")
    assert np.allclose(a, [[np.log(2), np.log(2), -np.log(MIN_TRANSMISSION), 0.0]])
    assert np.allclose(flat_field_correct(projection, None, flat), [[110 / 210, 60 / 110, 10 / 110, 50 / 40]])


def test_checks() -> None:
    frame = np.ones((2, 3))
    with pytest.raises(PdXrayError, match="flat frame is"):
        flat_field_correct(frame, None, np.ones((3, 2)))
    with pytest.raises(PdXrayError, match="Unknown output"):
        flat_field_correct(frame, None, frame, "phase")  # type: ignore[arg-type]


def test_stacks_and_sinograms() -> None:
    rng = np.random.default_rng(0)
    stack = rng.integers(0, 1000, (5, 4, 6)).astype(np.uint16)
    dark = rng.uniform(0, 50, (4, 6)).astype(np.float32)
    flat = rng.uniform(500, 1000, (4, 6)).astype(np.float32)
    flat[1, 2] = 0  # dead pixel
    for output in ("transmission", "absorption"):
        one_by_one = np.stack([flat_field_correct(p, dark, flat, output) for p in stack])
        assert np.array_equal(flat_field_correct(stack, dark, flat, output), one_by_one)  # a tomogram at once
        sinogram = flat_field_correct(stack[:, 2], dark[2], flat[2], output)  # (angle, x) with row 2's references
        assert np.array_equal(sinogram, one_by_one[:, 2])
    with pytest.raises(PdXrayError, match="flat frame is"):
        flat_field_correct(stack[:, 2], None, flat)
