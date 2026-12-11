"""Sinograms: the right row of every projection, across files, corrected with the references' row."""

from pathlib import Path

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

from pd_xray.core import PdXrayError  # noqa: E402
from pd_xray.tomo import flat_field_correct, open_tomo_series, sinogram  # noqa: E402


def test_sinogram_of_a_series_across_files(tmp_path: Path) -> None:
    # Projection p of the sequence has value 100·p + y in row y, so every value says where it came from.
    files = []
    for i in range(3):
        p = np.arange(4 * i, 4 * i + 4)[:, None, None]
        data = (100 * p + np.arange(5)[None, :, None] + np.zeros((1, 1, 3))).astype(np.uint16)
        files.append(tmp_path / f"prj{i}.h5")
        with h5py.File(files[-1], "w") as f:
            f["exchange/data"] = data
    with open_tomo_series(files, projections_per_tomogram=6) as series:  # tomogram 1 = projections 6-11 (2 files)
        sino = sinogram(series, 2, time=1)
        assert sino.shape == (6, 3) and sino.dtype == np.uint16
        assert sino[:, 0].tolist() == [100 * p + 2 for p in range(6, 12)]
        with pytest.raises(PdXrayError, match="time"):
            sinogram(series, 2)
        with pytest.raises(PdXrayError, match="Row 5"):
            sinogram(series, 5, time=0)


def test_corrected_sinogram_uses_the_references_row() -> None:
    rng = np.random.default_rng(0)
    projections = rng.integers(100, 1000, (7, 5, 4)).astype(np.uint16)
    dark = rng.uniform(0, 50, (5, 4)).astype(np.float32)
    flat = rng.uniform(1500, 2000, (5, 4)).astype(np.float32)
    sino = sinogram(projections, 3, dark=dark, flat=flat, output="absorption")
    whole = flat_field_correct(projections, dark, flat, "absorption")  # every projection corrected, then row 3
    assert sino.dtype == np.float32
    np.testing.assert_allclose(sino, whole[:, 3, :], rtol=1e-6)
    with pytest.raises(PdXrayError, match="whole frame"):
        sinogram(projections, 3, flat=flat[3])
