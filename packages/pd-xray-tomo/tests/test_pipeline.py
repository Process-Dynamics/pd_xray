"""Series pipeline: config parsing, and a small continuous scan (2 tomograms) reconstructed, resumed and planned.

The end-to-end tests need CIL with a CUDA GPU, numcodecs and tifffile (skipped otherwise).
"""

import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pd_xray.core import CancelToken, OperationCancelledError, PdXrayError, Progress
from pd_xray.tomo.pipeline import SeriesConfig, parse_slice, parse_time_steps

REQUIRED: dict[str, Any] = {
    "input": {"scan_file": "scan.h5"},
    "output": {"zarr_path": "out/series.zarr", "levels": 1},
    "series": {"projections_per_tomogram": 180, "time_steps": "all", "projections_used": ":"},
    "references": {"dark_frames": ":", "flat_frames": "1:"},
    "corrections": {
        "detector_max": 4095,
        "pixel_defects": True,
        "projection_defects": True,
        "zinger_k": 5.0,
        "read_noise": True,
        "air_columns": [[0, 6], [122, 128]],
        "paganin_px": 0.0,
        "rings": None,
        "pad": 0,
    },
    "reconstruction": {
        "angle_unit": "degree",
        "filter": "ram-lak",
        "cutoff": 1.0,
        "centre_offset": None,
        "voxel_size_um": 1.1,
        "value_range": None,
        "slab_rows": 8,
        "centre_rows": 8,
    },
}


def config(**changes: Any) -> SeriesConfig:
    data = {k: dict(v) for k, v in REQUIRED.items()}
    for key, value in changes.items():
        section = next(s for s, v in data.items() if key in v) if any(key in v for v in data.values()) else "output"
        data[section][key] = value
    return SeriesConfig.from_dict(data)


def test_time_steps_and_slices() -> None:
    assert parse_time_steps("1:5:11", 20) == [1, 6, 11]  # stop included
    assert parse_time_steps("1:5:10", 20) == [1, 6]
    assert parse_time_steps("2:4", 5) == [2, 3, 4]
    assert parse_time_steps("all", 3) == [0, 1, 2]
    assert parse_time_steps(" 0, 3 ,9", 10) == [0, 3, 9]
    for spec, message in (("0:5:20", "don't exist"), ("3:2", "selects no"), ("a", "use 'all'"), ("1,1", "repeats")):
        with pytest.raises(PdXrayError, match=message):
            parse_time_steps(spec, 10)
    assert parse_slice("1:") == slice(1, None) and parse_slice(":") == slice(None, None)
    assert parse_slice("2:-1") == slice(2, -1) and parse_slice("::2") == slice(None, None, 2)
    assert range(10)[parse_slice("3")] == range(3, 4)


def test_config_checks() -> None:
    assert config().previews == "out/series_previews" and config().air_columns == ((0, 6), (122, 128))
    data = {k: dict(v) for k, v in REQUIRED.items()}
    del data["corrections"]["zinger_k"]
    data["reconstruction"]["centre"] = 1.0
    with pytest.raises(PdXrayError, match="unknown keys centre; missing keys zinger_k"):
        SeriesConfig.from_dict(data)
    with pytest.raises(PdXrayError, match="multiple of preview_step"):
        config(slab_rows=6)
    with pytest.raises(PdXrayError, match="angle_unit"):
        config(angle_unit="deg")


# --- end to end ------------------------------------------------------------------------------------------------

WIDTH, HEIGHT, AXIS = 128, 24, 66.0  # axis at column 66: centre offset +2.5
DISCS = [(-20.0, 8.0, 9.0, 0.02), (14.0, -12.0, 6.0, 0.04), (5.0, 25.0, 4.0, 0.03)]


def scan_file(path: Path) -> Path:
    """Data Exchange file: 2 tomograms of 180 projections over 0-360° (continuous), 4 darks, 5 flats."""
    h5py = pytest.importorskip("h5py")
    angles = np.arange(360) * 1.0
    theta = np.radians(angles)[:, None]
    x = np.arange(WIDTH)[None, :] - AXIS
    absorption = np.zeros((360, WIDTH))
    for cx, cz, r, mu in DISCS:
        s = cx * np.cos(theta) + cz * np.sin(theta)
        absorption += mu * 2 * np.sqrt(np.clip(r**2 - (x - s) ** 2, 0, None))
    rng = np.random.default_rng(0)
    dark, beam = 100.0, 3000.0
    projections = dark + beam * np.exp(-absorption)[:, None, :] * np.ones((1, HEIGHT, 1))
    projections = rng.poisson(projections).astype(np.uint16)
    projections[37, 5, 40] = 4000  # a zinger
    with h5py.File(path, "w") as f:
        f["exchange/data"] = projections
        f["exchange/data_dark"] = rng.poisson(dark, (4, HEIGHT, WIDTH)).astype(np.uint16)
        f["exchange/data_white"] = rng.poisson(dark + beam, (5, HEIGHT, WIDTH)).astype(np.uint16)
        f["exchange/theta"] = angles
        f["exchange/theta"].attrs["units"] = "degree"
    return path


def test_references_from_other_files(tmp_path: Path) -> None:
    """Darks / flats in a folder of files (natural order) or a file list, same dataset name as in the scan."""
    h5py = pytest.importorskip("h5py")
    from pd_xray.storage import LocalStorage
    from pd_xray.tomo.pipeline import _open, _references

    scan_file(tmp_path / "scan.h5")
    with h5py.File(tmp_path / "scan.h5", "r") as f:
        darks, flats = f["exchange/data_dark"][()], f["exchange/data_white"][()]
    (tmp_path / "refs").mkdir()
    for i, part in ((2, darks[:1]), (10, darks[1:])):  # natural order: dark_2 before dark_10
        with h5py.File(tmp_path / "refs" / f"dark_{i}.h5", "w") as f:
            f["exchange/data_dark"] = part + 7
    with h5py.File(tmp_path / "flats.h5", "w") as f:
        f["exchange/data_white"] = flats[::-1]
    storage = LocalStorage(tmp_path)
    series = _open(config(dark_files="refs", flat_files=["flats.h5"], dark_frames="1:"), storage)
    try:
        assert (
            series.darks.shape == darks.shape
            and "2 file(s) (refs), dataset exchange/data_dark" in series.sources["dark"]
        )
        np.testing.assert_array_equal(series.darks[1], darks[1] + 7)
        dark, _, flat, _ = _references(config(dark_frames="1:"), series)
        np.testing.assert_allclose(dark, darks[1:].mean(axis=0) + 7, rtol=1e-6)
        np.testing.assert_allclose(flat, flats[:-1].mean(axis=0), rtol=1e-6)  # "1:" of the reversed flats
    finally:
        series.close()
    with pytest.raises(PdXrayError, match=r"not a dataset in dark_2\.h5"):
        _open(config(dark_files="refs", dark_dataset="exchange/data"), storage)
    with pytest.raises(PdXrayError, match="must be a file or folder"):
        config(flat_files=[])


def test_existing_store_is_never_relabelled(tmp_path: Path) -> None:
    """Other time_steps on an existing store: the dry run and the run stop, and the store stays as it was."""
    pytest.importorskip("numcodecs")
    from pd_xray.io.omezarr import OmeZarrWriter, open_omezarr
    from pd_xray.storage import LocalStorage
    from pd_xray.tomo.pipeline import plan_series, reconstruct_series

    scan_file(tmp_path / "scan.h5")
    storage = LocalStorage(tmp_path)
    shape = (1, HEIGHT, WIDTH, WIDTH)
    with OmeZarrWriter(
        "out/series.zarr", shape, 1.1, (-0.01, 0.05), storage=storage, levels=1, attributes={"tomograms": [0]}
    ) as writer:
        writer.write(0, np.full(shape[1:], 0.02, np.float32))
        writer.finish(0, {"tomogram": 0})
    (tmp_path / "out/series_previews").mkdir()
    (tmp_path / "out/series_previews/t0001_3d.tif").write_bytes(b"x")

    other = plan_series(config(time_steps="1"), storage, storage, benchmark=False)  # same shape, another tomogram
    assert "already holds tomograms 0 (finished: 0), but time_steps selects tomograms 1" in other.report()
    assert "out/series_t1-1.zarr" in other.report() and other.tomograms == []
    with pytest.raises(PdXrayError, match="another zarr_path"):
        reconstruct_series(config(time_steps="1"), storage, storage)
    with open_omezarr("out/series.zarr", storage=storage) as stored:
        assert stored.metadata["tomograms"] == [0] and stored.time_steps_done == [0]
        assert stored.values(stored[0, 0])[0, 0] == pytest.approx(0.02, abs=1e-6)

    assert "Nothing to do" in plan_series(config(time_steps="0"), storage, storage, benchmark=False).report()
    replaced = plan_series(config(time_steps="1", overwrite=True), storage, storage, benchmark=False).report()
    assert "existing data is REPLACED" in replaced and "1 finished tomogram(s) 0 are lost" in replaced
    assert "previews of tomogram(s) 1 already in out/series_previews" in replaced


@pytest.fixture
def needs_gpu() -> None:
    pytest.importorskip("cil.recon")
    astra = pytest.importorskip("astra")
    pytest.importorskip("numcodecs")
    pytest.importorskip("tifffile")
    if not astra.use_cuda():
        pytest.skip("ASTRA has no CUDA GPU here")


def test_series_reconstruct_resume_and_plan(tmp_path: Path, needs_gpu: None) -> None:
    from pd_xray.io.omezarr import open_omezarr
    from pd_xray.storage import LocalStorage
    from pd_xray.tomo.pipeline import plan_series, reconstruct_series

    scan_file(tmp_path / "scan.h5")
    storage = LocalStorage(tmp_path)
    cfg = config()

    plan = plan_series(cfg, storage, storage)
    assert not plan.problems, plan.report()
    assert "2 tomograms of 180 projections" in plan.report() and re.search(r"centre \+2\.[2-8]", plan.report())

    token = CancelToken()

    def stop_in_second(update: Progress) -> None:
        if "tomogram 1" in update.message:
            token.cancel()

    with pytest.raises(OperationCancelledError):
        reconstruct_series(cfg, storage, storage, progress=stop_in_second, cancel=token)
    with open_omezarr("out/series.zarr", storage=storage) as stored:
        assert stored.time_steps_done == [0]
        first_seconds = stored.steps["0"]["seconds"]

    steps = reconstruct_series(cfg, storage, storage)  # resumes: only tomogram 1
    assert steps["0"]["seconds"] == first_seconds and steps["1"]["tomogram"] == 1
    for info in steps.values():
        assert info["centre_offset_px"] == pytest.approx(2.5, abs=0.3)
        assert info["clipped_voxels"] == 0
        assert all((tmp_path / p).stat().st_size > 0 for p in info["previews"]) and len(info["previews"]) == 6
    assert steps["1"]["angles"] == [180.0, 359.0] and steps["1"]["projections"] == [180, 360, 1]

    with open_omezarr("out/series.zarr", storage=storage) as stored:
        assert stored.shape == (2, HEIGHT, WIDTH, WIDTH) and stored.time_steps_done == [0, 1]
        assert stored.metadata["tomograms"] == [0, 1]
        area = sum(np.pi * r**2 for _, _, r, _ in DISCS)
        for t in (0, 1):
            middle = stored.values(stored[t, HEIGHT // 2])
            assert (middle > 0.01).sum() == pytest.approx(area, rel=0.2)  # discs above half their attenuation
            assert np.percentile(middle, 99.9) == pytest.approx(0.04, rel=0.2)  # the densest disc

    replanned = plan_series(cfg, storage, storage, benchmark=False)
    assert "finished: 0, 1" in replanned.report() and "Nothing to do" in replanned.report()
    assert replanned.tomograms == []
