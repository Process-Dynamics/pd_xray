"""Projection preprocessing: outliers, flux, Paganin, block margins. Paganin needs CIL (skipped without it)."""

import importlib.util

import numpy as np
import pytest

from pd_xray.core import PdXrayError
from pd_xray.tomo import (
    Corrections,
    fill_defects,
    find_defects,
    find_projection_defects,
    mean_frames,
    normalise_flux,
    paganin_filter,
    prepare_block,
    remove_outliers,
    row_margin,
)

needs_cil = pytest.mark.skipif(importlib.util.find_spec("cil") is None, reason="CIL is installed with conda")


def test_remove_outliers_replaces_zingers_and_defects_only() -> None:
    rng = np.random.default_rng(0)
    raw = (rng.poisson(1000, (3, 20, 20)) + 100).astype(np.uint16)
    raw[1, 5, 5] = 3000  # zinger
    defects = np.zeros((20, 20), bool)
    defects[10, 10] = True
    raw[:, 10, 10] = 0
    clean, count = remove_outliers(raw, np.full((20, 20), 100.0), defects=defects, zinger_k=5.0)
    assert clean.dtype == np.float32 and count == 1
    assert abs(clean[1, 5, 5] - 1100) < 150 and np.all(np.abs(clean[:, 10, 10] - 1100) < 150)
    untouched = np.ones((3, 20, 20), bool)
    untouched[1, 5, 5] = untouched[:, 10, 10] = False
    np.testing.assert_array_equal(clean[untouched], raw[untouched])


def test_find_defects() -> None:
    rng = np.random.default_rng(1)
    dark = rng.normal(100, 1, (30, 30)).astype(np.float32)
    flat = rng.normal(3000, 20, (30, 30)).astype(np.float32)
    dark[3, 3] = 400  # hot
    flat[7, 7] = 500  # weak
    flat[9, 9] = 4095  # saturated
    bad = find_defects(dark, flat, detector_max=4095)
    assert bad[3, 3] and bad[7, 7] and bad[9, 9] and bad.sum() == 3


def test_normalise_flux() -> None:
    t = np.full((2, 4, 10), 0.32, np.float32)
    t[1] *= 1.05
    t[:, :, 3:7] = 0.1
    level = normalise_flux(t, (slice(0, 2), slice(8, 10)))
    np.testing.assert_allclose(level, [0.32, 0.336], rtol=1e-5)
    np.testing.assert_allclose(t[:, :, 0], 1.0, rtol=1e-6)
    with pytest.raises(PdXrayError, match="air"):
        normalise_flux(t, ())


@needs_cil
def test_paganin_filter() -> None:
    np.testing.assert_allclose(paganin_filter(np.full((40, 40), 0.5), 3.0), np.log(2), rtol=1e-5)
    t = np.ones((64, 64), np.float32)
    t[30:34, 30:34] = 0.5
    result = paganin_filter(t, 3.0)
    assert (1 - np.exp(-result)).sum() == pytest.approx((1 - t).sum(), rel=1e-3)  # T's integral is preserved
    assert result.max() < -np.log(0.5) and result[0, 0] == pytest.approx(0, abs=1e-4)  # smoothed, air stays air
    # Matches the analytic filter 1 / (1 + w^2 k^2) on a periodic image (no edge effects)
    wave = 1 - 0.2 * np.cos(2 * np.pi * 4 * np.arange(64) / 64)[None, :] * np.ones((64, 1))
    k = 2 * np.pi * 4 / 64
    expected = -np.log(1 - 0.2 / (1 + 9 * k**2) * np.cos(2 * np.pi * 4 * np.arange(64) / 64))
    np.testing.assert_allclose(paganin_filter(wave, 3.0)[32, 20:44], expected[20:44], atol=2e-3)
    assert np.isfinite(paganin_filter(np.zeros((8, 8)), 1.0)).all()


@needs_cil
def test_prepare_block_margins_match_whole_frame() -> None:
    rng = np.random.default_rng(2)
    dark = np.full((40, 30), 100, np.float32)
    flat = np.full((40, 30), 4000, np.float32)
    raw = (rng.poisson(1200, (3, 40, 30)) + 100).astype(np.float32)
    c = Corrections(zinger_k=5.0, air_columns=(slice(0, 4),), paganin_px=1.5)
    whole, info = prepare_block(raw, dark, flat, c)
    assert whole.shape == (3, 40, 30) and info["flux_levels"].shape == (3,)
    margin = row_margin(c)
    assert margin == 10
    lo, hi = 15 - margin, 25 + margin
    part, _ = prepare_block(raw[:, lo:hi], dark[lo:hi], flat[lo:hi], c, rows=slice(15 - lo, 25 - lo))
    # flux levels use only the block's rows, so allow their small difference
    np.testing.assert_allclose(part, whole[:, 15:25], atol=0.02)
    plain, _ = prepare_block(raw, dark, flat)
    np.testing.assert_allclose(plain, -np.log((raw - 100) / 3900), rtol=1e-5, atol=1e-6)


def test_mean_frames() -> None:
    frames = np.arange(4 * 2 * 3, dtype=np.uint16).reshape(4, 2, 3)
    mean, std = mean_frames(frames, slice(1, None))
    np.testing.assert_allclose(mean, frames[1:].mean(0))
    np.testing.assert_allclose(std, frames[1:].std(0), rtol=1e-5)
    with pytest.raises(PdXrayError, match="No frames"):
        mean_frames(frames, slice(9, None))


def test_fill_defects_interpolates_rows() -> None:
    ramp = np.tile(np.arange(20, dtype=np.float32)[:, None] * 3 + 7, (2, 1, 5))  # (2, 20, 5), linear in y
    defects = np.zeros((20, 5), bool)
    defects[8:12, 1:4] = True  # a 4-row band
    defects[0, 0] = True  # top edge: only a good row below
    damaged = ramp.copy()
    damaged[:, defects] = 0
    np.testing.assert_allclose(fill_defects(damaged, defects)[:, 8:12], ramp[:, 8:12], rtol=1e-6)
    assert damaged[0, 0, 0] == ramp[0, 1, 0]
    assert row_margin(Corrections(defects=defects)) == 5
    assert row_margin(Corrections(defects=defects, paganin_px=3.0)) == 19


def test_find_projection_defects_finds_a_band_not_the_sample() -> None:
    """A 3-row band reading 8 % low in projections only (as on the real detector); a rotating sample averages out."""
    rng = np.random.default_rng(3)
    n, h, w = 48, 60, 256
    dark, flat = np.full((h, w), 60.0, np.float32), np.full((h, w), 400.0, np.float32)
    x = np.arange(w)
    projections = np.empty((n, h, w), np.float32)
    for i in range(n):
        centre = 128 + 60 * np.cos(2 * np.pi * i / n)  # a particle moving across the detector
        t = 0.33 * np.exp(-0.5 * np.clip(1 - ((x - centre) / 20) ** 2, 0, None))[None, :] * np.ones((h, 1))
        t[30:33, 64:192] *= 0.92
        projections[i] = rng.poisson(t * 340) + 60
    mask = find_projection_defects(projections, dark, flat, step=2)
    assert mask[30:33, 80:176].all() and mask.sum() <= 3 * (128 + 64)
    assert not mask[:28].any() and not mask[35:].any()


@needs_cil
def test_paganin_filter_odd_sizes_are_not_shifted() -> None:
    """CIL's filter grid is off-centre for odd sizes; the wrapper pads to even sizes."""
    for n in (64, 65):
        t = np.ones((n, n), np.float32)
        t[30:34, 30:34] = 0.5
        result = paganin_filter(t, 3.0)
        centre = [(result * g).sum() / result.sum() for g in np.indices(result.shape)]
        np.testing.assert_allclose(centre, 31.5, atol=0.01)
