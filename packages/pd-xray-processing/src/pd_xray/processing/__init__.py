"""Image processing operations and pipelines for pd_xray. Works on NumPy frames, independent of file formats.

Tomography (scans, flat/dark correction, later reconstruction) is in the separate `pd-xray-tomo` package
(`pd_xray.tomo`)."""

from pd_xray.processing.labelling import (
    CLEAN_OPERATIONS,
    CleanOperation,
    clean_labels,
    intensity_bands,
    otsu_thresholds,
    similar_region,
)
from pd_xray.processing.operations import OPERATIONS, TONE_PARAMS, Operation, Param, average_frames, tone_map
from pd_xray.processing.pipeline import Pipeline, Step, apply_pipeline
from pd_xray.processing.trainable import FeatureConfig, TrainableSegmenter, segment_from_labels, train_segmenter

__all__ = [
    "CLEAN_OPERATIONS",
    "OPERATIONS",
    "TONE_PARAMS",
    "CleanOperation",
    "FeatureConfig",
    "Operation",
    "Param",
    "Pipeline",
    "Step",
    "TrainableSegmenter",
    "apply_pipeline",
    "average_frames",
    "clean_labels",
    "intensity_bands",
    "otsu_thresholds",
    "segment_from_labels",
    "similar_region",
    "tone_map",
    "train_segmenter",
]
