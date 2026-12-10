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


def test_labels_across_stores(tmp_path: Path) -> None:
    from pd_xray.io.omezarr import LabelClass, open_labels
    from pd_xray.tomo.labels import SeriesLabels

    store(tmp_path / "a.zarr", [0, 4, 8], done=[0, 1, 2])
    store(tmp_path / "b.zarr", [2, 6, 10], done=[0, 1])  # 10 unfinished: not in the series
    classes = [LabelClass(1, "Al", (0, 0, 255, 128)), LabelClass(2, "IMC", (255, 0, 0, 128))]
    mask = np.zeros(SHAPE[1:], np.uint8)
    mask[3:9, 4:20] = 2
    with open_volume_series([tmp_path / "a.zarr", tmp_path / "b.zarr"]) as series:  # tomograms 0, 2, 4, 6, 8
        labels = SeriesLabels(series)
        assert labels.classes == [] and labels.labelled == []
        assert not (tmp_path / "a.zarr" / "labels").exists()  # nothing written by opening
        labels.set_classes(classes)
        labels.write_slice(1, 5, mask)  # tomogram 2: store b, its time step 0
        labels.write_slice(4, 0, mask)  # tomogram 8: store a, time step 2
        assert labels.labelled == [(1, 5), (4, 0)]
        np.testing.assert_array_equal(open_labels(tmp_path / "b.zarr").read_slice(0, 5), mask)
        assert open_labels(tmp_path / "a.zarr").labelled == [(2, 0)]
        again = SeriesLabels(series)
        assert again.classes == classes and again.labelled == [(1, 5), (4, 0)]
        np.testing.assert_array_equal(again.read_slice(4, 0), mask)
        assert again.read_slice(0, 0) is None
        again.clear_slice(1, 5)
        assert again.labelled == [(4, 0)]


def test_remove_class_across_stores(tmp_path: Path) -> None:
    from pd_xray.io.omezarr import LabelClass, open_labels
    from pd_xray.tomo.labels import SeriesLabels

    store(tmp_path / "a.zarr", [0, 4], done=[0, 1])
    store(tmp_path / "b.zarr", [2], done=[0])
    classes = [LabelClass(1, "Al", (0, 0, 255, 128)), LabelClass(2, "IMC", (255, 0, 0, 128))]
    mask = np.zeros(SHAPE[1:], np.uint8)
    mask[:5] = 1
    mask[5:9] = 2
    with open_volume_series([tmp_path / "a.zarr", tmp_path / "b.zarr"]) as series:  # tomograms 0, 2, 4
        labels = SeriesLabels(series)
        labels.set_classes(classes)
        labels.write_slice(0, 3, mask)  # store a
        labels.write_slice(1, 4, mask)  # store b
        assert labels.remove_class(2, replace_with=1) == 2
        assert labels.classes == classes[:1]
        for path, (t, z) in ((tmp_path / "a.zarr", (0, 3)), (tmp_path / "b.zarr", (0, 4))):
            saved = open_labels(path)
            assert saved.classes == classes[:1]
            np.testing.assert_array_equal(saved.read_slice(t, z), np.where(mask == 2, 1, mask))
