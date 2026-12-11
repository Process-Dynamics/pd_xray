"""Tomography scans: layout detection, projections/darks/flats/angles split, and lazy time series."""

from pathlib import Path
from typing import BinaryIO

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

from pd_xray.tomo import (  # noqa: E402
    DATA_EXCHANGE,
    NXTOMO,
    TomoLayout,
    TomoLayoutError,
    detect_tomo_layout,
    open_tomo_scan,
    open_tomo_series,
)

# NXtomo frame order: 2 darks, 2 flats, 5 projections, 1 invalid frame. Frame i is filled with i.
KEYS = np.array([2, 2, 1, 1, 0, 0, 0, 0, 0, 3])
FRAMES = np.arange(10, dtype=np.uint16)[:, None, None] * np.ones((1, 4, 6), np.uint16)


def nxtomo(path: Path, offset: int = 0, n_frames: int = 10) -> Path:
    with h5py.File(path, "w") as f:
        f["entry/instrument/detector/data"] = FRAMES[:n_frames] + offset
        f["entry/instrument/detector/image_key"] = KEYS[:n_frames]
        f["entry/sample/rotation_angle"] = np.linspace(0, 90, 10)[:n_frames]
        f["entry/sample/rotation_angle"].attrs["units"] = "degree"
        f["entry/instrument/beam/incident_energy"] = 19.5
        f["entry/instrument/beam/incident_energy"].attrs["units"] = "keV"
    return path


def exchange(path: Path) -> Path:
    with h5py.File(path, "w") as f:
        f["exchange/data"] = FRAMES[4:9]
        f["exchange/data_dark"] = FRAMES[:2]
        f["exchange/data_white"] = FRAMES[2:4]
        f["exchange/theta"] = np.linspace(0, 180, 5)
    return path


def test_nxtomo_splits_frames_by_image_key(tmp_path: Path) -> None:
    path = nxtomo(tmp_path / "t0.h5")
    layout = detect_tomo_layout(path)
    assert layout is not None and layout.kind == NXTOMO
    with open_tomo_scan(path) as scan:
        assert scan.projections.shape == (5, 4, 6) and scan.projections.axes == ("angle", "y", "x")
        assert scan.projections.dtype == np.uint16
        assert scan.projections[0][0, 0] == 4 and scan.projections[-1][0, 0] == 8  # invalid frame 9 skipped
        assert scan.projections[[3, 1]][:, 0, 0].tolist() == [7, 5]  # order kept
        assert scan.projections[1:4, :2].shape == (3, 2, 6)
        assert scan.darks is not None and scan.darks[:][:, 0, 0].tolist() == [0, 1]
        assert scan.flats is not None and scan.flats[:][:, 0, 0].tolist() == [2, 3]
        assert scan.angles is not None and np.allclose(scan.angles, np.linspace(0, 90, 10)[4:9])
        assert scan.angles_unit == "degree"
        assert scan.scalars["entry/instrument/beam/incident_energy"] == (19.5, "keV")


def test_data_exchange(tmp_path: Path) -> None:
    with open_tomo_scan(exchange(tmp_path / "dx.h5")) as scan:
        assert scan.layout.kind == DATA_EXCHANGE
        assert scan.projections[2][0, 0] == 6
        assert scan.darks is not None and scan.darks.shape == (2, 4, 6)
        assert scan.flats is not None and scan.flats[1][0, 0] == 3
        assert scan.angles is not None and scan.angles[-1] == 180 and scan.angles_unit is None


def test_unknown_or_ambiguous_layout_is_not_guessed(tmp_path: Path) -> None:
    path = tmp_path / "custom.h5"
    with h5py.File(path, "w") as f:
        f["proj"] = FRAMES[4:9]
        f["dark"] = FRAMES[:2]
        f["angles"] = np.arange(4.0)  # wrong length
    assert detect_tomo_layout(path) is None
    with pytest.raises(TomoLayoutError, match="no known tomography layout"):
        open_tomo_scan(path)
    with open_tomo_scan(path, TomoLayout(data="proj", darks="dark", angles="angles")) as scan:
        assert scan.projections.shape == (5, 4, 6) and scan.flats is None and scan.angles is None
        assert "angles not used" in scan.warnings[0]
    with pytest.raises(TomoLayoutError, match="no dataset 'missing'"):
        open_tomo_scan(path, TomoLayout(data="missing"))
    both = exchange(tmp_path / "both.h5")
    with h5py.File(both, "a") as f:
        f["entry/instrument/detector/data"] = FRAMES
        f["entry/instrument/detector/image_key"] = KEYS
    assert detect_tomo_layout(both) is None


def test_series_is_lazy_and_bounded(tmp_path: Path) -> None:
    files = [nxtomo(tmp_path / f"t{i}.h5", offset=100 * i) for i in range(3)]
    nxtomo(tmp_path / "short.h5", n_frames=8)  # 4 projections instead of 5
    with open_tomo_series(files, max_open=1) as series:
        assert series.shape == (3, 5, 4, 6) and series.axes == ("time", "angle", "y", "x")
        assert len(series._scans) == 1  # only the first file opened up front
        assert series[2, 1][0, 0] == 205
        assert series[:, 0, 0, 0].tolist() == [4, 104, 204]
        assert len(series._scans) == 1  # older files closed again
        with series.scan(1) as scan:
            assert scan.darks is not None and scan.darks[0][0, 0] == 100
    with pytest.raises(TomoLayoutError, match="different numbers of projections"):
        open_tomo_series([files[0], tmp_path / "short.h5"])
    with (
        open_tomo_series([files[0], tmp_path / "short.h5"], counts=[5, 5]) as series,
        pytest.raises(TomoLayoutError, match="not 5 as counted"),
    ):
        series[1, 0]


def test_tomograms_span_files(tmp_path: Path) -> None:
    # Sequence: file i holds projections 4 + k + 100 i (k = 0 … 4). P = 4: tomogram 1 = sequence 4 … 7.
    files = [nxtomo(tmp_path / f"exp_prj{i}.h5", offset=100 * i) for i in range(3)]
    with open_tomo_series(files, projections_per_tomogram=4) as series:
        assert (series.n_tomograms, series.shape) == (3, (3, 4, 4, 6))
        assert "3 projections after tomogram 2 are not used" in series.warnings[-1]
        assert series[1, :, 0, 0].tolist() == [8, 104, 105, 106]
        assert [(p.file, p.start, p.stop) for p in series.parts(1)] == [(0, 4, 5), (1, 0, 3)]
        angles, unit = series.angles(1)  # the files' own angles, joined
        assert angles is not None and unit == "degree" and np.allclose(angles, np.linspace(0, 90, 10)[[8, 4, 5, 6]])
    with open_tomo_series(files, projections_per_tomogram=4, n_tomograms=3, tomograms=[2, 1], counts=[5, 5, 5]) as s:
        assert s[0, :, 0, 0].tolist() == [107, 108, 204, 205]
        assert s[:, 3, 0, 0].tolist() == [205, 106]
        assert s[1, 0].shape == (4, 6)
    for options, message in (
        ({"projections_per_tomogram": 4, "n_tomograms": 4}, "need 16 projections"),
        ({"projections_per_tomogram": 4, "tomograms": [3]}, r"Tomograms \[3\] don't exist"),
    ):
        with pytest.raises(TomoLayoutError, match=message):
            open_tomo_series(files, **options)  # type: ignore[arg-type]


def test_series_through_a_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Store:  # `storage=` stand-in: paths relative to tmp_path
        def open(self, path: str) -> BinaryIO:
            return (tmp_path / path).open("rb")

    for i in range(2):
        nxtomo(tmp_path / f"t{i}.h5", offset=100 * i)
    monkeypatch.chdir(tmp_path.parent)  # relative paths must not resolve locally
    with open_tomo_series(["t0.h5", "t1.h5"], storage=Store()) as series:  # type: ignore[arg-type]
        assert series[1, 4][0, 0] == 108
        layout = TomoLayout(data="exchange/data", angles="rot/theta", angles_file="angles.h5")
        with h5py.File(tmp_path / "angles.h5", "w") as f:
            f["rot/theta"] = np.arange(5.0) * 2
            f["rot/theta"].attrs["units"] = "deg"
        exchange(tmp_path / "dx.h5")
        with open_tomo_scan("dx.h5", layout, Store()) as scan:  # type: ignore[arg-type]
            assert scan.angles is not None and scan.angles.tolist() == [0, 2, 4, 6, 8] and scan.angles_unit == "deg"


def test_angles_from_another_file(tmp_path: Path) -> None:
    with h5py.File(tmp_path / "angles.h5", "w") as f:
        f["theta"] = np.arange(5.0)
        f["all_frames"] = np.arange(10.0)
        f["image"] = np.zeros((2, 3))
    nxtomo(tmp_path / "t0.h5")
    for name, expected in (("theta", [0, 1, 2, 3, 4]),):
        layout = TomoLayout(
            "entry/instrument/detector/data",
            "entry/instrument/detector/image_key",
            angles=name,
            angles_file=str(tmp_path / "angles.h5"),
        )
        with open_tomo_series([tmp_path / "t0.h5"], layout) as series:
            angles, _ = series.angles(0)
            assert angles is not None and angles.tolist() == expected
    for name, message in (("image", "must be 1D"), ("nope", "no dataset 'nope'")):
        bad = TomoLayout("entry/instrument/detector/data", angles=name, angles_file=str(tmp_path / "angles.h5"))
        with pytest.raises(TomoLayoutError, match=message):
            open_tomo_scan(tmp_path / "t0.h5", bad)


def test_one_angles_file_for_the_whole_sequence(tmp_path: Path) -> None:
    files = [nxtomo(tmp_path / f"p{i}.h5") for i in range(2)]  # 10 projections in all
    with h5py.File(tmp_path / "angles.h5", "w") as f:
        f["per_tomogram"] = np.arange(5.0)
        f["all"] = np.arange(10.0) * 10
        f["wrong"] = np.arange(7.0)
    data, key = "entry/instrument/detector/data", "entry/instrument/detector/image_key"
    for name, expected in (("per_tomogram", [0, 1, 2, 3, 4]), ("all", [50, 60, 70, 80, 90])):
        layout = TomoLayout(data, key, angles=name, angles_file=str(tmp_path / "angles.h5"))
        with open_tomo_series(files, layout, projections_per_tomogram=5, tomograms=[1]) as series:
            angles, _ = series.angles(0)
            assert angles is not None and angles.tolist() == expected
    layout = TomoLayout(data, key, angles="wrong", angles_file=str(tmp_path / "angles.h5"))
    with open_tomo_series(files, layout, projections_per_tomogram=5) as series:
        assert series.angles(0) == (None, None) and "angles not used" in series.warnings[-1]


def test_virtual_scan_with_missing_sources_is_refused(tmp_path: Path) -> None:
    """Like the beamline's files: one small file per tomogram whose data is a virtual dataset over other files."""
    (tmp_path / "raw").mkdir()
    layout = h5py.VirtualLayout((4, 4, 6), np.uint16)
    for i in range(2):
        with h5py.File(tmp_path / "raw" / f"prj{i}.h5", "w") as f:
            f["data"] = np.full((2, 4, 6), i + 1, np.uint16)
        layout[2 * i : 2 * i + 2] = h5py.VirtualSource(f"./raw/prj{i}.h5", "data", shape=(2, 4, 6))
    vds = tmp_path / "tomo.h5"
    with h5py.File(vds, "w") as f:
        f.create_virtual_dataset("exchange/data", layout, fillvalue=0)
        f["exchange/data_dark"] = FRAMES[:2]
        f["exchange/data_white"] = FRAMES[2:4]
    with open_tomo_scan(vds) as scan:
        assert scan.projections[:, 0, 0].tolist() == [1, 1, 2, 2]
    (tmp_path / "raw" / "prj1.h5").unlink()
    with pytest.raises(TomoLayoutError, match=r"prj1\.h5"):
        open_tomo_scan(vds)
