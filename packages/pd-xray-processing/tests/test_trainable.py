"""Trainable pixel segmenter: it should separate phases that overlap in intensity but differ in texture, learning
from a few scribbled pixels."""

import numpy as np
import pytest

from pd_xray.core import PdXrayError
from pd_xray.processing import FeatureConfig, segment_from_labels, train_segmenter


def _two_texture_image(seed: int = 0) -> np.ndarray:
    """(y, x) float32: left half smooth, right half finely textured, both with the SAME mean, plus noise. The two
    halves are indistinguishable by intensity but obvious by texture."""
    rng = np.random.default_rng(seed)
    image = np.full((64, 64), 0.5, np.float32)
    rows, columns = np.mgrid[0:64, 0:64]
    texture = 0.25 * np.sin(columns) * np.cos(rows)  # 2D texture (~6 px period), zero mean, so it adds no brightness
    image[:, 32:] += texture[:, 32:]  # right half textured, left half smooth, both centred on 0.5
    image += rng.normal(0, 0.02, image.shape).astype(np.float32)
    return image.astype(np.float32)


def _scribbles() -> np.ndarray:
    """Class 1 in the left (smooth) half, class 2 in the right (textured) half: a few pixels each."""
    labels = np.zeros((64, 64), np.uint8)
    labels[10:14, 8:16] = 1
    labels[48:52, 48:56] = 2
    return labels


def test_separates_phases_that_overlap_in_intensity() -> None:
    image = _two_texture_image()
    result = segment_from_labels(image, _scribbles())
    assert result.shape == (64, 64)
    assert result.dtype == np.uint8
    assert set(np.unique(result)) <= {1, 2}
    left = result[:, :32]
    right = result[:, 32:]
    # texture features let the forest get the great majority of each half right
    assert (left == 1).mean() > 0.9
    assert (right == 2).mean() > 0.9


def test_intensity_only_cannot_separate_them() -> None:
    # With texture and edges off (intensity features alone), the overlapping halves are NOT cleanly separable.
    image = _two_texture_image()
    result = segment_from_labels(
        image, _scribbles(), features=FeatureConfig(intensity=True, edges=False, texture=False)
    )
    accuracy = max((result[:, :32] == 1).mean(), 1 - (result[:, :32] == 1).mean())
    assert accuracy < 0.9  # intensity alone is near chance on the left half


def test_nan_pixels_stay_unlabelled() -> None:
    image = _two_texture_image()
    image[:8, :8] = np.nan
    result = segment_from_labels(image, _scribbles())
    assert np.all(result[:8, :8] == 0)


def test_min_proba_leaves_uncertain_pixels_unlabelled() -> None:
    image = _two_texture_image()
    segmenter = train_segmenter(image, _scribbles())
    all_labelled = segmenter.predict(image, min_proba=0.0)
    confident = segmenter.predict(image, min_proba=0.99)
    assert (confident == 0).sum() > (all_labelled == 0).sum()


def test_needs_at_least_two_classes() -> None:
    labels = np.zeros((64, 64), np.uint8)
    labels[10:14, 8:16] = 1  # only one class painted
    with pytest.raises(PdXrayError, match="two classes"):
        segment_from_labels(_two_texture_image(), labels)


def test_rejects_non_2d_slice() -> None:
    with pytest.raises(PdXrayError, match="y, x"):
        segment_from_labels(np.zeros((4, 4, 4), np.float32), np.zeros((4, 4, 4), np.uint8))


def test_rejects_mismatched_labels() -> None:
    with pytest.raises(PdXrayError, match="uint8 mask"):
        segment_from_labels(_two_texture_image(), np.zeros((32, 32), np.uint8))
