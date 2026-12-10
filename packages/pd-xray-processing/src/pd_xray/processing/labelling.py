"""Helpers for labelling slices for segmentation (masks are (y, x) uint8 class indices, 0 = not labelled).

Pre-annotation: `otsu_thresholds` + `intensity_bands` give a first labelling by value (each band mapped to a class);
`clean_labels` tidies a mask (small objects, holes, erode/dilate/open/close, splitting touching objects). Cleaning
only ever turns pixels into "not labelled" or fills not-labelled pixels: it never relabels one class as another.
"""

import itertools
from typing import Any, Literal, get_args

import numpy as np
import scipy.ndimage as ndi
from numpy.typing import NDArray
from skimage.feature import peak_local_max
from skimage.filters import threshold_multiotsu
from skimage.segmentation import flood, watershed

from pd_xray.core import PdXrayError

__all__ = ["CLEAN_OPERATIONS", "CleanOperation", "clean_labels", "intensity_bands", "otsu_thresholds", "similar_region"]

CleanOperation = Literal["remove_small", "fill_holes", "erode", "dilate", "open", "close", "split"]
CLEAN_OPERATIONS: tuple[str, ...] = get_args(CleanOperation)
NO_BAND = 255
"""Band of NaN pixels in `intensity_bands`."""


def similar_region(image: NDArray[Any], row: int, column: int, tolerance: float) -> NDArray[np.bool_]:
    """The connected region around a pixel whose values are within `tolerance` of that pixel's value (flood fill,
    8-connected), e.g. for a magic wand.

    Args:
        image: (y, x) values, any real dtype.
        row, column: The seed pixel.
        tolerance: Largest allowed difference from the seed value, in the image's units (≥ 0). NaN pixels never join.

    Returns:
        (y, x) bool mask.

    Raises:
        PdXrayError: If the image isn't 2D, the pixel is outside it or the tolerance is negative.
    """
    image = np.asarray(image)
    if image.ndim != 2:
        raise PdXrayError(f"similar_region needs a (y, x) image, got shape {image.shape}.")
    if not (0 <= row < image.shape[0] and 0 <= column < image.shape[1]):
        raise PdXrayError(f"Pixel ({row}, {column}) is outside the {image.shape} image.")
    if not tolerance >= 0:
        raise PdXrayError(f"The tolerance must be 0 or more, got {tolerance}.")
    values = np.asarray(image, np.float64)
    if not np.isfinite(values[row, column]):
        return np.zeros(image.shape, bool)
    values = np.where(np.isfinite(values), values, np.inf)  # NaN never joins (inf is never within the tolerance)
    region: NDArray[np.bool_] = flood(values, (row, column), connectivity=2, tolerance=tolerance)
    return region


def _smoothed(image: NDArray[Any], sigma: float) -> NDArray[np.float32]:
    """Gaussian-blurred float32 copy (sigma in pixels; 0: none). NaN pixels stay NaN and don't spread."""
    values = np.asarray(image, np.float32)
    if values.ndim != 2:
        raise PdXrayError(f"Pre-annotation needs a (y, x) image, got shape {values.shape}.")
    if not sigma >= 0:
        raise PdXrayError(f"The blur must be 0 or more pixels, got {sigma}.")
    if sigma == 0:
        return values
    finite = np.isfinite(values)
    weight = ndi.gaussian_filter(finite.astype(np.float32), sigma)
    blurred = ndi.gaussian_filter(np.where(finite, values, 0).astype(np.float32), sigma)
    with np.errstate(invalid="ignore", divide="ignore"):
        result: NDArray[np.float32] = np.asarray(blurred / weight, np.float32)  # edges next to NaN keep their level
    result[~finite] = np.nan
    return result


def otsu_thresholds(image: NDArray[Any], bands: int = 2, sigma: float = 0.0) -> list[float]:
    """Thresholds that split the image's values into `bands` intensity bands (Otsu; multi-Otsu for 3 or more).

    Args:
        image: (y, x) values. NaN pixels are ignored.
        bands: Number of bands, 2 to 6 (thresholds: one fewer).
        sigma: Gaussian blur in pixels before thresholding (smoother bands in noisy data); 0: none.

    Returns:
        Increasing thresholds, in the image's units.

    Raises:
        PdXrayError: For a non-2D image, bands outside 2-6, or too few distinct values.
    """
    if not 2 <= bands <= 6:
        raise PdXrayError(f"Use 2 to 6 bands, got {bands}.")
    values = _smoothed(image, sigma)
    finite = values[np.isfinite(values)]
    try:
        thresholds = threshold_multiotsu(finite, classes=bands)
    except ValueError:
        raise PdXrayError(f"The slice has too few distinct values for {bands} bands.") from None
    return [float(t) for t in thresholds]


def intensity_bands(image: NDArray[Any], thresholds: list[float], sigma: float = 0.0) -> NDArray[np.uint8]:
    """Band of each pixel: 0 up to the first threshold, 1 up to the second, …; NaN pixels get `NO_BAND` (255).

    Args:
        image: (y, x) values.
        thresholds: Increasing thresholds (a value equal to a threshold is in the lower band), at most 6.
        sigma: Gaussian blur in pixels first (as in `otsu_thresholds`); 0: none.

    Returns:
        (y, x) uint8 band indices.

    Raises:
        PdXrayError: For a non-2D image or thresholds not increasing.
    """
    if not 1 <= len(thresholds) <= 6 or any(b <= a for a, b in itertools.pairwise(thresholds)):
        raise PdXrayError(f"Give 1 to 6 increasing thresholds, got {thresholds}.")
    values = _smoothed(image, sigma)
    result = np.searchsorted(np.asarray(thresholds, np.float64), values, side="left").astype(np.uint8)
    result[~np.isfinite(values)] = NO_BAND
    return result


def _disk(radius: int) -> NDArray[np.bool_]:
    y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    disk: NDArray[np.bool_] = x * x + y * y <= radius * radius
    return disk


def _component_sizes(binary: NDArray[np.bool_]) -> tuple[NDArray[np.int32], NDArray[np.int64]]:
    """8-connected components of `binary` and the size of each (index 0: background)."""
    components, _ = ndi.label(binary, structure=np.ones((3, 3)))
    return components, np.bincount(components.ravel())


def _clean_class(binary: NDArray[np.bool_], operation: str, size: int) -> NDArray[np.bool_]:
    """One class's pixels after the operation (may include pixels outside `binary`: holes, growth)."""
    disk = _disk(size)
    if operation == "remove_small":
        components, sizes = _component_sizes(binary)
        keep = sizes >= size
        keep[0] = False
        return keep[components]
    if operation == "fill_holes":
        if size == 0:
            return np.asarray(ndi.binary_fill_holes(binary), bool)
        components, sizes = _component_sizes(~binary)
        small = sizes <= size
        small[0] = False
        return binary | small[components]
    if operation == "erode":
        return np.asarray(ndi.binary_erosion(binary, disk), bool)
    if operation == "dilate":
        return np.asarray(ndi.binary_dilation(binary, disk), bool)
    if operation == "open":
        return np.asarray(ndi.binary_opening(binary, disk), bool)
    if operation == "close":
        return np.asarray(ndi.binary_closing(binary, disk, border_value=0), bool) | binary
    # split: watershed on the distance to the edge, one seed per object at least `size` apart; lines become 0
    distance = ndi.distance_transform_edt(binary)
    peaks = peak_local_max(distance, min_distance=max(1, size), labels=ndi.label(binary)[0], exclude_border=False)
    markers = np.zeros(binary.shape, np.int32)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    regions = watershed(-distance, markers, mask=binary, watershed_line=True)
    return np.asarray(regions > 0, bool)


def clean_labels(
    mask: NDArray[np.uint8], operation: CleanOperation, size: int, value: int | None = None
) -> NDArray[np.uint8]:
    """Tidy a label mask, one class at a time.

    Operations (`size` in pixels):
        remove_small: drop objects (8-connected) smaller than `size` pixels.
        fill_holes: fill holes up to `size` pixels inside a class (0: every enclosed hole).
        erode, dilate, open, close: with a disk of radius `size`.
        split: separate touching objects with a 1-pixel unlabelled line (watershed; seeds at least `size` apart).

    Pixels only ever become 0 (not labelled), or a class grows into pixels that were 0: classes never take each
    other's pixels. With every class (`value` None), classes are done in index order; a 0 pixel goes to the first
    class that grows into it.

    Args:
        mask: (y, x) uint8 class indices, 0 = not labelled.
        operation: See above.
        size: Pixels (≥ 0; at least 1 for erode/dilate/open/close/split).
        value: Only this class; None: every class in the mask.

    Returns:
        A new (y, x) uint8 mask.

    Raises:
        PdXrayError: For an unknown operation, a bad size or a non-2D mask.
    """
    mask = np.asarray(mask)
    if mask.ndim != 2 or mask.dtype != np.uint8:
        raise PdXrayError(f"clean_labels needs a (y, x) uint8 mask, got {mask.shape} {mask.dtype}.")
    if operation not in CLEAN_OPERATIONS:
        raise PdXrayError(f"Unknown operation '{operation}'; use one of {', '.join(CLEAN_OPERATIONS)}.")
    smallest = 0 if operation in ("remove_small", "fill_holes") else 1
    if not smallest <= size <= 1000:
        raise PdXrayError(f"'{operation}' needs a size of {smallest} to 1000 pixels, got {size}.")
    result = mask.copy()
    free = mask == 0  # pixels a class may grow into
    for v in [value] if value is not None else [int(v) for v in np.unique(mask) if v]:
        binary = mask == v
        cleaned = _clean_class(binary, operation, size)
        result[binary & ~cleaned] = 0
        grown = cleaned & ~binary & free
        result[grown] = v
        free &= ~grown
    return result
