"""Dark and flat (reference) frames for tomography: every frame of a 3D HDF5 dataset in one or more files, averaged
into one float32 frame. Reference files are independent of the projection files (any number, any frame count)."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pd_xray.core import CancelToken, OperationCancelledError, PdXrayError, Progress, ProgressCallback
from pd_xray.io import FileStore, open_dataset

__all__ = ["average_references", "mean_frames", "sum_frames"]

_BLOCK = 16  # frames read at once


def sum_frames(
    path: str | Path, dataset: str, frame: Sequence[int] | None = None, storage: FileStore | None = None
) -> tuple[NDArray[np.float64], int]:
    """Sum and count of the frames of a 3D HDF5 dataset, read a few frames at a time.

    Args:
        path: The file (local, or in `storage`).
        dataset: The dataset with the frames, (frame, y, x).
        frame: Required frame shape (y, x), e.g. the projections'; None: any.
        storage: Read the file from here instead of the local disk.

    Returns:
        (sum as float64 (y, x), number of frames).

    Raises:
        PdXrayError: If the dataset isn't 3D or its frames have another shape.
    """
    with open_dataset(path, None, storage, dataset=dataset) as frames:
        if frames.ndim != 3 or (frame is not None and tuple(frames.shape[1:]) != tuple(frame)):
            wanted = "" if frame is None else f" with frames of the projections' size {tuple(frame)}"
            raise PdXrayError(
                f"{Path(path).name}: '{dataset}' is {frames.shape}; references must be (frame, y, x){wanted}."
            )
        total = np.zeros(frames.shape[1:], np.float64)
        for start in range(0, frames.shape[0], _BLOCK):
            total += np.asarray(frames[start : start + _BLOCK], np.float64).sum(axis=0)
        return total, int(frames.shape[0])


def average_references(
    files: Sequence[str | Path],
    dataset: str,
    frame: Sequence[int] | None = None,
    storage: FileStore | None = None,
    progress: ProgressCallback | None = None,
    cancel: CancelToken | None = None,
) -> NDArray[np.float32]:
    """Mean of every frame of `dataset` in every file: one averaged dark or flat frame.

    Args:
        files: Reference files (darks, or flats), e.g. taken before and after a scan.
        dataset: The 3D dataset with the frames in each file.
        frame: Required frame shape (y, x); None: any (all files must still match).
        storage: Read the files from here instead of the local disk.
        progress: Called before each file.
        cancel: Checked between files.

    Returns:
        float32 (y, x).

    Raises:
        PdXrayError: If there are no frames or shapes differ.
        OperationCancelledError: If cancelled.

    Example:
        >>> dark = average_references(sorted(Path("exp/darks").glob("*.h5")), "exchange/data")
        >>> flat = average_references(sorted(Path("exp/flats").glob("*.h5")), "exchange/data", dark.shape)
    """
    summed: NDArray[np.float64] | None = None
    count = 0
    for done, file in enumerate(files):
        if cancel is not None and cancel.cancelled:
            raise OperationCancelledError("Averaging references cancelled.")
        if progress is not None:
            progress(Progress(done, len(files), f"Averaging {Path(file).name}"))
        part, n = sum_frames(file, dataset, frame if summed is None else summed.shape, storage)
        summed, count = (part if summed is None else summed + part), count + n
    if summed is None or count == 0:
        raise PdXrayError("No reference frames to average.")
    if progress is not None:
        progress(Progress(len(files), len(files), "Averaged"))
    return np.asarray(summed / count, np.float32)


def mean_frames(frames: Any, select: slice = slice(None)) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Mean and temporal standard deviation of some frames of a (frame, y, x) stack, read one frame at a time.

    Use it for the darks/flats stored with a scan (`TomoScan.darks`), e.g. dropping bad first frames:
    `dark, read_noise = mean_frames(scan.darks, slice(2, None))`.

    Args:
        frames: (frame, y, x), anything indexable like a NumPy array (lazy datasets read one frame at a time).
        select: Which frames to use.

    Returns:
        (mean, std), float32 (y, x).

    Raises:
        PdXrayError: If the stack isn't 3D or no frame is selected.
    """
    if len(frames.shape) != 3:
        raise PdXrayError(f"Expected (frame, y, x) frames, got shape {tuple(frames.shape)}.")
    chosen = range(frames.shape[0])[select]
    if len(chosen) == 0:
        raise PdXrayError(f"No frames selected with {select} out of {frames.shape[0]}.")
    total = np.zeros(frames.shape[1:], np.float64)
    squares = np.zeros(frames.shape[1:], np.float64)
    for i in chosen:
        frame = np.asarray(frames[i], np.float64)
        total += frame
        squares += frame * frame
    mean = total / len(chosen)
    std = np.sqrt(np.maximum(squares / len(chosen) - mean * mean, 0.0))
    return mean.astype(np.float32), std.astype(np.float32)
