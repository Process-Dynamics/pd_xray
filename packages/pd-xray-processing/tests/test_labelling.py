"""Labelling helpers."""

import numpy as np
import pytest

from pd_xray.core import PdXrayError
from pd_xray.processing import similar_region


def test_similar_region() -> None:
    image = np.zeros((6, 7), np.float32)
    image[1:3, 1:3] = 10.0
    image[4, 5] = 10.0  # same value, not connected
    image[3, 3] = 9.5  # diagonal neighbour of (2, 2): joins with 8-connectivity
    image[0, 6] = np.nan
    region = similar_region(image, 1, 1, 0.6)
    expected = np.zeros_like(region)
    expected[1:3, 1:3] = True
    expected[3, 3] = True
    np.testing.assert_array_equal(region, expected)
    assert similar_region(image, 1, 1, 0.1).sum() == 4
    background = similar_region(image, 0, 0, 0.5)
    assert not background[0, 6] and background[5, 0]  # NaN never joins
    assert not similar_region(image, 0, 6, 100).any()  # seeded on NaN
    with pytest.raises(PdXrayError, match="outside"):
        similar_region(image, 6, 0, 1)
    with pytest.raises(PdXrayError, match="0 or more"):
        similar_region(image, 0, 0, -1)


def test_thresholds_and_bands() -> None:
    from pd_xray.processing import intensity_bands, otsu_thresholds

    rng = np.random.default_rng(0)
    image = rng.normal(0.0, 0.2, (60, 60)).astype(np.float32)  # three overlapping phases: 0, 1, 2
    image[20:40] += 1.0
    image[40:] += 2.0
    image[0, 0] = np.nan
    low, high = otsu_thresholds(image, 3)
    assert 0.35 < low < 0.65 and 1.35 < high < 1.65
    bands = intensity_bands(image, [low, high])
    assert bands[0, 0] == 255  # NaN
    assert (bands[1:20] == 0).mean() > 0.98 and (bands[20:40] == 1).mean() > 0.95 and (bands[40:] == 2).mean() > 0.98
    assert intensity_bands(np.array([[1.0, 2.0, 3.0]]), [2.0]).tolist() == [[0, 0, 1]]  # equal: lower band
    noisy = rng.normal(0.0, 0.6, (60, 60)).astype(np.float32) + (np.arange(60) >= 30)
    assert (intensity_bands(noisy, [0.5], sigma=3)[:, 33:] == 1).mean() > (
        intensity_bands(noisy, [0.5])[:, 33:] == 1
    ).mean()
    with pytest.raises(PdXrayError, match="increasing"):
        intensity_bands(image, [1.0, 0.5])
    with pytest.raises(PdXrayError, match="too few"):
        otsu_thresholds(np.zeros((5, 5)), 3)


def test_clean_labels() -> None:
    from pd_xray.processing import clean_labels

    mask = np.zeros((12, 14), np.uint8)
    mask[1:8, 1:8] = 1
    mask[4, 4] = 0  # a 1-pixel hole
    mask[10, 12] = 1  # a speck
    mask[1:4, 10:13] = 2
    removed = clean_labels(mask, "remove_small", 5)
    assert removed[10, 12] == 0 and removed[1, 1] == 1 and removed[2, 11] == 2
    filled = clean_labels(mask, "fill_holes", 0)
    assert filled[4, 4] == 1
    eroded = clean_labels(mask, "erode", 1, value=1)
    assert eroded[1, 1] == 0 and eroded[3, 3] == 1 and (eroded == 2).sum() == 9  # class 2 untouched
    grown = clean_labels(mask, "dilate", 2)
    assert grown[1, 9] == 1 and (grown == 2).sum() >= 9 and grown[2, 10] == 2  # no class takes another's pixels
    assert ((grown != mask) & (mask != 0)).sum() == 0
    two = np.zeros((20, 30), np.uint8)
    yy, xx = np.ogrid[:20, :30]
    two[((yy - 10) ** 2 + (xx - 9) ** 2 <= 36) | ((yy - 10) ** 2 + (xx - 19) ** 2 <= 36)] = 1  # two touching disks
    split = clean_labels(two, "split", 3)
    assert ndi_count(split == 1) == 2 and ndi_count(two == 1) == 1
    with pytest.raises(PdXrayError, match="Unknown"):
        clean_labels(mask, "blur", 1)  # type: ignore[arg-type]
    with pytest.raises(PdXrayError, match="size"):
        clean_labels(mask, "erode", 0)


def ndi_count(binary: np.ndarray) -> int:
    from scipy import ndimage

    return int(ndimage.label(binary)[1])
