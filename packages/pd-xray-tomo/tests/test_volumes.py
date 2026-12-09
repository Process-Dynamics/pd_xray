"""Reconstructed stores opened as one time series (by tomogram number)."""

from pathlib import Path

import numpy as np
import pytest

from pd_xray.core import PdXrayError
from pd_xray.io.omezarr import OmeZarrWriter
from pd_xray.tomo.volumes import open_volume_series

pytest.importorskip("numcodecs")

SHAPE = (20, 24, 28)  # z, y, x


def store(path: Path, tomograms: list[int], done: list[int], value_range: tuple[float, float] = (0.0, 1.0)) -> None:
    """A store whose time step t holds the value tomogram / 10 (+ z / 1000), finished for `done` (indices)."""
    shape = (len(tomograms), *SHAPE)
    z = np.arange(SHAPE[0], dtype=np.float32)[:, None, None] / 1000
    with OmeZarrWriter(path, shape, 1.1, value_range, levels=2, chunk=8, attributes={"tomograms": tomograms}) as writer:
        for t, number in enumerate(tomograms):
            writer.write(t, np.broadcast_to(number / 10 + z, SHAPE).astype(np.float32))
            if t in done:
                writer.finish(t, {"centre_offset_px": -t})


def test_stores_form_one_series_by_tomogram(tmp_path: Path) -> None:
    store(tmp_path / "a.zarr", [0, 4, 8], done=[0, 1, 2])
    store(tmp_path / "b.zarr", [2, 6, 10], done=[0, 1], value_range=(-1.0, 2.0))  # 10: not finished
    with open_volume_series([tmp_path / "b.zarr", tmp_path / "a.zarr"]) as series:
        assert series.tomograms == [0, 2, 4, 6, 8] and series.shape == (5, *SHAPE) and series.levels == 3
        step = 1 / 65535
        for t, number in enumerate(series.tomograms):
            np.testing.assert_allclose(series.read(t, 0, 5)[3, 4], number / 10 + 0.005, atol=3 * step)
        assert series.read(1, 2).shape == (5, 6, 7)  # level 2: 20 // 4, 24 // 4, 28 // 4
        np.testing.assert_allclose(series.read(4, 1, 2, 3, 4), 0.8 + 0.0045, atol=3 * step)  # z 4-5 averaged
        info = series.info(3)
        assert info["tomogram"] == 6 and info["store"].endswith("b.zarr") and info["centre_offset_px"] == -1
        assert info["value_range"] == pytest.approx([-1.0, 2.0])
        with pytest.raises(PdXrayError, match="out of range"):
            series.read(5)


def test_series_errors(tmp_path: Path) -> None:
    store(tmp_path / "a.zarr", [0, 1], done=[0, 1])
    store(tmp_path / "b.zarr", [1, 2], done=[0])
    with pytest.raises(PdXrayError, match="Tomogram 1 is in"):
        open_volume_series([tmp_path / "a.zarr", tmp_path / "b.zarr"])
    store(tmp_path / "c.zarr", [5], done=[])
    with pytest.raises(PdXrayError, match="No finished tomograms"):
        open_volume_series([tmp_path / "c.zarr"])
    with pytest.raises(PdXrayError, match="No OME-Zarr volume"):
        open_volume_series([tmp_path / "missing.zarr"])
