"""Trainable pixel segmentation: learn a classifier from a few labelled pixels (brush scribbles) and label the whole
slice from it.

A random forest on a multi-scale feature stack (intensity, edges, texture) — the Trainable Weka / ilastik approach.
Unlike thresholding, it uses local structure, so it can separate phases that overlap in intensity but differ in
texture (e.g. textured dendrites vs. smooth liquid). scikit-learn is an optional extra (`pd-xray-processing[ml]`),
imported lazily.
"""

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from skimage.feature import multiscale_basic_features

from pd_xray.core import PdXrayError, import_optional

__all__ = ["FeatureConfig", "TrainableSegmenter", "segment_from_labels", "train_segmenter"]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FeatureConfig:
    """Which per-pixel features the segmenter uses, and at what scales (for `skimage.multiscale_basic_features`).

    Attributes:
        intensity: Include the (Gaussian-blurred) intensity at each scale.
        edges: Include the gradient magnitude at each scale.
        texture: Include the Hessian eigenvalues at each scale (structure vs. smooth: separates dendrites from liquid).
        sigma_min, sigma_max: Smallest and largest Gaussian scale in pixels (the scales double from min to max).
    """

    intensity: bool = True
    edges: bool = True
    texture: bool = True
    sigma_min: float = 1.0
    sigma_max: float = 16.0


_DEFAULT_FEATURES = FeatureConfig()
"""Default features (a module singleton: `FeatureConfig()` can't be a call in an argument default)."""


def _features(image: NDArray[Any], config: FeatureConfig) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    """The (N, F) feature stack of a (y, x) slice and its (y, x) finite mask. NaN pixels are filled before filtering."""
    values = np.asarray(image, np.float32)
    if values.ndim != 2:
        raise PdXrayError(f"The segmenter needs a (y, x) slice, got shape {values.shape}.")
    if not (config.intensity or config.edges or config.texture):
        raise PdXrayError("Enable at least one of intensity, edges or texture features.")
    finite = np.isfinite(values)
    if not finite.any():
        raise PdXrayError("The slice has no finite values to segment.")
    filled = np.where(finite, values, np.float32(np.median(values[finite])))
    stack = multiscale_basic_features(
        filled,
        intensity=config.intensity,
        edges=config.edges,
        texture=config.texture,
        sigma_min=config.sigma_min,
        sigma_max=config.sigma_max,
        channel_axis=None,
    )
    return np.asarray(stack, np.float32).reshape(-1, stack.shape[-1]), finite


def _fit(
    flat: NDArray[np.float32],
    finite: NDArray[np.bool_],
    labels: NDArray[Any],
    *,
    trees: int,
    max_samples: int,
    random_state: int,
) -> Any:
    """Fit a random forest mapping the feature stack `flat` to the non-zero values of `labels` (training pixels)."""
    ensemble = import_optional("sklearn.ensemble", "ml", "pd-xray-processing")
    labels = np.asarray(labels)
    if labels.shape != finite.shape or labels.dtype != np.uint8:
        raise PdXrayError(f"Labels must be a (y, x) uint8 mask matching the slice, got {labels.shape} {labels.dtype}.")
    train = (labels.reshape(-1) > 0) & finite.reshape(-1)
    y = labels.reshape(-1)[train]
    if np.unique(y).size < 2:
        raise PdXrayError("Label at least two classes (paint some of each) before training the segmenter.")
    x = flat[train]
    if len(y) > max_samples:  # cap very large scribbles for speed (keeps training interactive)
        keep = np.random.default_rng(random_state).choice(len(y), max_samples, replace=False)
        x, y = x[keep], y[keep]
    classifier = ensemble.RandomForestClassifier(
        n_estimators=trees, n_jobs=-1, random_state=random_state, class_weight="balanced"
    )
    classifier.fit(x, y)
    logger.info("Trained segmenter on %d pixels, %d classes, %d features", len(y), np.unique(y).size, x.shape[1])
    return classifier


def _predict(
    classifier: Any, flat: NDArray[np.float32], finite: NDArray[np.bool_], min_proba: float
) -> NDArray[np.uint8]:
    """Label every finite pixel of `flat`; NaN pixels and (with `min_proba`) uncertain pixels get 0."""
    out = np.zeros(finite.size, np.uint8)
    index = np.flatnonzero(finite.reshape(-1))
    if index.size:
        if min_proba > 0:
            proba = classifier.predict_proba(flat[index])
            best = proba.argmax(axis=1)
            confident = proba[np.arange(len(best)), best] >= min_proba
            out[index] = np.where(confident, classifier.classes_[best], 0).astype(np.uint8)
        else:
            out[index] = classifier.predict(flat[index]).astype(np.uint8)
    return out.reshape(finite.shape)


@dataclass(frozen=True)
class TrainableSegmenter:
    """A fitted pixel classifier and the features it was trained with; `predict` labels a whole (y, x) slice.

    Fit it on one slice's scribbles (`train_segmenter`), then predict that slice or others of the same kind of data.

    Attributes:
        classifier: The fitted scikit-learn estimator (its classes are the mask values it was trained on).
        features: The feature configuration (the same features are computed when predicting).
    """

    classifier: Any
    features: FeatureConfig

    def predict(self, image: NDArray[Any], min_proba: float = 0.0) -> NDArray[np.uint8]:
        """Label every pixel of a (y, x) slice.

        Args:
            image: (y, x) values, the same kind of data the segmenter was trained on. NaN pixels get 0.
            min_proba: Leave a pixel unlabelled (0) if its top class probability is below this (0: label everything).

        Returns:
            (y, x) uint8 class indices (0 = not labelled: a NaN pixel, or below `min_proba`).
        """
        flat, finite = _features(image, self.features)
        return _predict(self.classifier, flat, finite, min_proba)


def train_segmenter(
    image: NDArray[Any],
    labels: NDArray[Any],
    *,
    features: FeatureConfig = _DEFAULT_FEATURES,
    trees: int = 100,
    max_samples: int = 200_000,
    random_state: int = 0,
) -> TrainableSegmenter:
    """Train a random forest to tell the classes of `labels` apart, from the labelled pixels of `image`.

    Args:
        image: (y, x) values (any real dtype). NaN pixels are never used for training.
        labels: (y, x) uint8 scribbles, 0 = not a training pixel; each non-zero value is a class to learn.
        features: Which features to compute (see `FeatureConfig`).
        trees: Number of trees in the random forest (more is slower, slightly better).
        max_samples: Cap on training pixels (a huge scribble is subsampled to keep training interactive).
        random_state: Seed, for a reproducible forest.

    Returns:
        A `TrainableSegmenter`; call `.predict` on this or another slice.

    Raises:
        PdXrayError: For a non-2D slice, a mismatched `labels` mask, or fewer than two labelled classes.
        MissingDependencyError: If scikit-learn is not installed (`pip install "pd-xray-processing[ml]"`).
    """
    flat, finite = _features(image, features)
    classifier = _fit(flat, finite, labels, trees=trees, max_samples=max_samples, random_state=random_state)
    return TrainableSegmenter(classifier, features)


def segment_from_labels(
    image: NDArray[Any],
    labels: NDArray[Any],
    *,
    features: FeatureConfig = _DEFAULT_FEATURES,
    trees: int = 100,
    min_proba: float = 0.0,
    max_samples: int = 200_000,
    random_state: int = 0,
) -> NDArray[np.uint8]:
    """Train on `labels` and label the whole `image` in one call (the features are computed once).

    Args, Returns and Raises: see `train_segmenter` and `TrainableSegmenter.predict` (`min_proba` leaves uncertain
    pixels unlabelled).
    """
    flat, finite = _features(image, features)
    classifier = _fit(flat, finite, labels, trees=trees, max_samples=max_samples, random_state=random_state)
    return _predict(classifier, flat, finite, min_proba)
