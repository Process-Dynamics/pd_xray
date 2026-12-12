"""Reconstruction with CIL + ASTRA: centre of rotation sign and value, slice values, slab-wise volumes = slices.

Skipped without CIL or a CUDA GPU (CIL is installed with conda, see docs/tomo.md).
"""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cil.recon")
astra = pytest.importorskip("astra")
pytest.importorskip("h5py")
if not astra.use_cuda():
    pytest.skip("ASTRA has no CUDA GPU here", allow_module_level=True)

import h5py  # noqa: E402

from pd_xray.core import CancelToken, OperationCancelledError, PdXrayError  # noqa: E402
from pd_xray.tomo import (  # noqa: E402
    Corrections,
    find_centre,
    reconstruct_rows,
    reconstruct_slice,
    reconstruct_tomogram,
    remove_rings,
)

WIDTH, AXIS = 128, 66.0  # rotation axis at column 66; the detector centre is 63.5, so the offset is +2.5
# (CIL's sharpness search fails on much narrower detectors.)
# x, z from the axis, radius, attenuation per pixel (realistic: absorption stays below ~1)
DISCS = [(-20.0, 8.0, 9.0, 0.02), (14.0, -12.0, 6.0, 0.04), (5.0, 25.0, 4.0, 0.03)]


def disc_sinogram(angles_deg: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Exact parallel-beam absorption sinogram (angle, x) of the discs: chord length * attenuation."""
    theta = np.radians(angles_deg)[:, None]
    x = np.arange(WIDTH)[None, :] - AXIS
    result = np.zeros((len(angles_deg), WIDTH))
    for cx, cz, r, mu in DISCS:
        s = cx * np.cos(theta) + cz * np.sin(theta)
        result += scale * mu * 2 * np.sqrt(np.clip(r**2 - (x - s) ** 2, 0, None))
    return result.astype(np.float32)


ANGLES = np.linspace(0, 180, 360, endpoint=False)


def test_find_centre_offset_and_sign() -> None:
    sino = disc_sinogram(ANGLES)
    offset = AXIS - (WIDTH - 1) / 2
    assert find_centre(sino, ANGLES, "degree", "sharpness") == pytest.approx(offset, abs=0.3)
    # 0 to 179.5°: the default tolerance (two angle steps) pairs 0° with 179.5°
    assert find_centre(sino, ANGLES, "degree") == pytest.approx(offset, abs=0.3)  # mirror
    assert find_centre(sino, ANGLES, "degree", "xcorrelation") == pytest.approx(offset, abs=0.5)
    assert find_centre(sino, np.radians(ANGLES), "radian") == pytest.approx(offset, abs=0.5)
    # air at -ln T ~ 1.1 (flats brighter than the projections' open beam) must not bias it towards 0
    assert find_centre(sino + 1.1, ANGLES, "degree") == pytest.approx(offset, abs=0.3)
    assert find_centre(sino + 1.1, ANGLES, "degree", "xcorrelation") == pytest.approx(offset, abs=0.5)
    for method in ("mirror", "xcorrelation"):
        with pytest.raises(PdXrayError, match=r"180.*angle_tolerance"):
            find_centre(sino, ANGLES, "degree", method, angle_tolerance=0.1)  # type: ignore[arg-type]
    with pytest.raises(PdXrayError, match="angle unit"):
        find_centre(sino, ANGLES, "degrees", "sharpness")  # type: ignore[arg-type]


def test_find_centre_wide_detector() -> None:
    """2016 px, 960 angles, noisy like a fast scan: CIL's default sharpness search fails here (its score jumps
    between whole and half-pixel offsets); mirror, xcorrelation and smoothed sharpness find the centre."""
    width, offset = 2016, 12.3
    rng = np.random.default_rng(0)
    angles = np.linspace(0, 180, 960, endpoint=False)
    theta = np.radians(angles)[:, None]
    x = np.arange(width)[None, :] - ((width - 1) / 2 + offset)
    radii, phis = rng.uniform(0, 650, 300), rng.uniform(0, 2 * np.pi, 300)
    particles = [
        (r * np.cos(p), r * np.sin(p), rng.uniform(2, 12), rng.uniform(0.005, 0.02))
        for r, p in zip(radii, phis, strict=True)
    ]
    absorption = np.zeros((len(angles), width))
    for cx, cz, r, mu in [(0.0, 0.0, 700.0, 0.001), *particles]:
        s = cx * np.cos(theta) + cz * np.sin(theta)
        absorption += mu * 2 * np.sqrt(np.clip(r**2 - (x - s) ** 2, 0, None))
    counts = 115  # open-beam counts above the dark
    sino = (-np.log(np.maximum(rng.poisson(counts * np.exp(-absorption)) / counts, 1e-6))).astype(np.float32)
    assert find_centre(sino, angles, "degree") == pytest.approx(offset, abs=0.2)
    assert find_centre(sino, angles, "degree", "xcorrelation") == pytest.approx(offset, abs=0.5)
    smoothed = find_centre(sino, angles, "degree", "sharpness", smoothing=3, initial_binning=4, search_range=100)
    assert smoothed == pytest.approx(offset, abs=0.5)
    with pytest.raises(PdXrayError, match="mirror"):  # the hint in the error
        find_centre(sino, angles, "degree", "sharpness")


def test_slice_values() -> None:
    image = reconstruct_slice(disc_sinogram(ANGLES), ANGLES, "degree", centre_offset=2.5)
    assert image.shape == (WIDTH, WIDTH) and image.dtype == np.float32
    # Disc 2 (attenuation 0.04) is centred at x = +14, z = -12 from the axis; which way z points is CIL's choice.
    c = (WIDTH - 1) / 2
    column = round(c + 14)
    values = [float(np.median(image[round(c + z) - 2 : round(c + z) + 3, column - 2 : column + 3])) for z in (-12, 12)]
    assert max(values) == pytest.approx(0.04, rel=0.1)
    assert np.median(image[:5, :5]) == pytest.approx(0.0, abs=0.002)  # air


@pytest.mark.parametrize("rows", [None, 3])
def test_scipy_filtering_matches_cil_ipp(rows: int | None) -> None:
    """The SciPy filtering used where CIL has no IPP (aarch64) equals CIL's IPP filtering. Runs on x86 only."""
    from cil.recon import FBP
    from cil.recon.FBP import has_ipp

    from pd_xray.tomo.reconstruction import _filter_rows, acquisition_geometry

    if not has_ipp:
        pytest.skip("CIL was built without IPP: nothing to compare with")
    sino = disc_sinogram(ANGLES)
    values = sino if rows is None else np.stack([sino * (r + 1) for r in range(rows)])  # (vertical, angle, x)
    data = acquisition_geometry(ANGLES, "degree", WIDTH, rows, 2.5).allocate(None)
    data.fill(values)
    for name, cutoff in (("ram-lak", 1.0), ("shepp-logan", 0.8)):
        fbp = FBP(data, backend="astra")
        fbp.set_filter(name, cutoff)
        ipp, ours = data.copy(), data.copy()
        fbp._pre_filtering(ipp)
        _filter_rows(fbp, ours)
        expected = ipp.as_array()
        np.testing.assert_allclose(ours.as_array(), expected, atol=1e-5 * float(np.abs(expected).max()))


def test_volume_in_slabs_matches_slices(tmp_path: Path) -> None:
    rows = 7
    scales = np.arange(1, rows + 1) / 4  # row r is the phantom scaled by (r + 1) / 4
    absorption = np.stack([disc_sinogram(ANGLES, s) for s in scales], axis=1)  # (angle, row, x)
    dark = np.full((rows, WIDTH), 100, np.float32)
    flat = np.linspace(20000, 30000, rows * WIDTH, dtype=np.float32).reshape(rows, WIDTH)
    raw = ((flat - dark) * np.exp(-absorption) + dark).astype(np.float32)
    out = reconstruct_tomogram(
        raw[None], tmp_path / "vol.h5", ANGLES, "degree", flat=flat, dark=dark, centre_offset=2.5,
        time=0, rows=range(1, 6), slab_rows=2,
    )  # fmt: skip
    with h5py.File(out, "r") as f:
        volume = f["volume"]
        assert volume.shape == (5, WIDTH, WIDTH) and volume.dtype == np.float32
        assert volume.attrs["first_row"] == 1 and volume.attrs["centre_offset_px"] == 2.5
        for i, row in enumerate(range(1, 6)):
            expected = reconstruct_slice(absorption[:, row], ANGLES, "degree", 2.5)
            np.testing.assert_allclose(volume[i], expected, atol=1e-3 * float(np.abs(expected).max()))
    assert not (tmp_path / "vol.h5.partial").exists()
    with pytest.raises(PdXrayError, match="exists"):
        reconstruct_tomogram(raw, out, ANGLES, "degree", flat=flat)
    cancel = CancelToken()
    cancel.cancel()
    with pytest.raises(OperationCancelledError):
        reconstruct_tomogram(raw, tmp_path / "cancelled.h5", ANGLES, "degree", flat=flat, cancel=cancel)
    assert list(tmp_path.iterdir()) == [out]  # nothing left behind


def test_slice_padding_and_cutoff() -> None:
    """Padding only adds air outside the field of view; a lower cutoff smooths but keeps values."""
    sino = disc_sinogram(ANGLES)
    plain = reconstruct_slice(sino, ANGLES, "degree", 2.5)
    padded = reconstruct_slice(sino, ANGLES, "degree", 2.5, pad=32)
    assert padded.shape == plain.shape
    np.testing.assert_allclose(padded, plain, atol=0.05 * float(plain.max()))
    smooth = reconstruct_slice(sino, ANGLES, "degree", 2.5, "hann", cutoff=0.5)
    assert np.abs(np.diff(smooth, axis=1)).mean() < np.abs(np.diff(plain, axis=1)).mean()
    c, column = (WIDTH - 1) / 2, round((WIDTH - 1) / 2 + 14)
    disc = [float(np.median(smooth[round(c + z) - 1 : round(c + z) + 2, column - 1 : column + 2])) for z in (-12, 12)]
    assert max(disc) == pytest.approx(0.04, rel=0.15)


def test_remove_rings_removes_a_stripe() -> None:
    sino = disc_sinogram(ANGLES)
    striped = sino.copy()
    striped[:, 40] += 0.05  # one miscalibrated pixel: a ring
    cleaned = remove_rings(striped, decNum=2)  # the default (4 levels) is meant for ~2000 px detectors
    reference = remove_rings(sino, decNum=2)
    assert abs(float(np.mean(cleaned[:, 40] - reference[:, 40]))) < 0.3 * 0.05  # most of the stripe is gone
    stack = remove_rings(np.stack([striped, striped]), decNum=2)
    np.testing.assert_allclose(stack[1], cleaned, atol=1e-5)


def test_volume_with_corrections_in_slabs_matches_one_block(tmp_path: Path) -> None:
    """Margins make slab-wise preprocessing (3x3 median, Paganin) equal to one big block."""
    rows = 24
    rng = np.random.default_rng(1)
    scales = 1 + 0.02 * np.arange(rows)
    absorption = np.stack([disc_sinogram(ANGLES, s) for s in scales], axis=1)  # (angle, row, x)
    dark = np.full((rows, WIDTH), 100, np.float32)
    flat = np.full((rows, WIDTH), 4000, np.float32)
    level = rng.uniform(0.3, 0.35, len(ANGLES))[:, None, None]  # open beam below the flats, drifting
    raw = rng.poisson((flat - dark) * level * np.exp(-absorption)).astype(np.float32) + dark
    raw[5, 10, 20] += 3000  # a zinger
    defects = np.zeros((rows, WIDTH), bool)
    defects[12, 50] = True
    raw[:, 12, 50] = 0
    defects[9:12, 30:90] = True  # a band across the slab boundary at row 9 (rows 4-8, 9-13, ...)
    raw[:, 9:12, 30:90] *= 0.9
    corrections = Corrections(
        defects=defects, zinger_k=5.0, air_columns=(slice(0, 8), slice(WIDTH - 8, WIDTH)), paganin_px=2.0,
        rings={"decNum": 3, "wname": "db10", "sigma": 1.5}, pad=16,
    )  # fmt: skip
    whole = reconstruct_rows(raw, range(0, rows), ANGLES, "degree", flat=flat, dark=dark, centre_offset=2.5,
                             corrections=corrections, projections_used=slice(1, None))  # fmt: skip
    out = reconstruct_tomogram(
        raw, tmp_path / "vol.h5", ANGLES, "degree", flat=flat, dark=dark, centre_offset=2.5,
        corrections=corrections, projections_used=slice(1, None), rows=range(4, 20), slab_rows=5,
    )  # fmt: skip
    with h5py.File(out, "r") as f:
        volume = f["volume"][:]
        assert f["volume"].attrs["n_angles"] == len(ANGLES) - 1
        assert '"paganin_px": 2.0' in f["volume"].attrs["corrections"]
    np.testing.assert_allclose(volume, whole[4:20], atol=2e-3 * float(np.abs(whole).max()))
    assert np.isfinite(volume).all()
    assert abs(float(np.median(volume[:, :6, :6]))) < 0.002  # air ~0 after flux normalisation
