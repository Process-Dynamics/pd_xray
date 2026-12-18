"""Preprocessing stages: same result as prepare_block, projections and sinograms agree. Paganin/rings need CIL."""

import importlib.util

import numpy as np
import pytest

from pd_xray.core import PdXrayError
from pd_xray.tomo import Corrections, correction_stages, prepare_block, projection_stages, sinogram_stages

needs_cil = pytest.mark.skipif(importlib.util.find_spec("cil") is None, reason="CIL is installed with conda")


def _data(angles: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    dark = np.full((24, 20), 100, np.float32)
    flat = np.full((24, 20), 4000, np.float32)
    raw = (rng.poisson(1500, (angles, 24, 20)) + 100).astype(np.uint16)
    raw[1, 6, 7] = 4000  # zinger
    defects = np.zeros((24, 20), bool)
    defects[10:12, 3:15] = True  # a band of rows
    return raw, dark, flat, defects


def test_last_stage_is_prepare_block() -> None:
    raw, dark, flat, defects = _data()
    c = Corrections(defects=defects, zinger_k=5.0, air_columns=(slice(0, 3),))
    stages, info = correction_stages(raw, dark, flat, c, rows=slice(2, 20))
    assert list(stages) == ["raw", "outliers", "transmission", "flux", "absorption"]
    assert stages["raw"].dtype == np.uint16 and stages["raw"].shape == (4, 18, 20)
    expected, expected_info = prepare_block(raw, dark, flat, c, rows=slice(2, 20))
    np.testing.assert_array_equal(stages["absorption"], expected)
    assert info["zingers"] == expected_info["zingers"] >= 1
    np.testing.assert_array_equal(info["flux_levels"], expected_info["flux_levels"])
    # each stage is its own copy, taken before the next step changed the block in place
    np.testing.assert_allclose(stages["flux"], stages["transmission"] / info["flux_levels"][:, None, None], rtol=1e-6)
    np.testing.assert_allclose(stages["absorption"], -np.log(stages["flux"]), rtol=1e-5, atol=1e-6)


def test_plain_stages() -> None:
    raw, dark, flat, _ = _data()
    stages, info = correction_stages(raw, dark, flat)
    assert list(stages) == ["raw", "transmission", "absorption"] and info == {}
    np.testing.assert_allclose(stages["transmission"], (raw - 100) / 3900, rtol=1e-6)


def test_sinogram_stages_match_projection_stages() -> None:
    raw, dark, flat, defects = _data()
    series = np.stack([raw * 0, raw])  # (time, angle, y, x): time 1 is the data
    c = Corrections(defects=defects, zinger_k=5.0)
    for row in (0, 6, 11, 23):  # edges, the zinger row, inside the defect band
        sino, _ = sinogram_stages(series, row, flat=flat, dark=dark, corrections=c, time=1)
        for a in range(raw.shape[0]):
            frame, _ = projection_stages(series, a, flat=flat, dark=dark, corrections=c, time=1)
            assert list(frame) == list(sino)
            for name in frame:
                np.testing.assert_array_equal(sino[name][a], frame[name][row], err_msg=f"{name}, row {row}")
    used, _ = sinogram_stages(raw, 6, flat=flat, dark=dark, corrections=c, projections_used=slice(1, 3))
    assert used["absorption"].shape == (2, 20)
    with pytest.raises(PdXrayError, match="out of range"):
        sinogram_stages(raw, 24, flat=flat, dark=dark)
    with pytest.raises(PdXrayError, match="whole frame"):
        projection_stages(raw, 0, flat=flat[:10], dark=dark)


@needs_cil
def test_paganin_and_rings_stages() -> None:
    from pd_xray.tomo import remove_rings

    raw, dark, flat, _ = _data(angles=16)
    c = Corrections(paganin_px=1.5, rings={"decNum": 2, "wname": "db4", "sigma": 1.5})
    sino, _ = sinogram_stages(raw, 12, flat=flat, dark=dark, corrections=c)
    assert list(sino) == ["raw", "transmission", "absorption", "paganin", "rings"]
    np.testing.assert_allclose(sino["absorption"], -np.log((raw[:, 12] - 100) / 3900), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(sino["rings"], remove_rings(sino["paganin"], decNum=2, wname="db4", sigma=1.5))
    whole, _ = prepare_block(raw, dark, flat, c)
    np.testing.assert_allclose(sino["paganin"], whole[:, 12], atol=1e-4)  # Paganin row margin: known <= 3e-5
