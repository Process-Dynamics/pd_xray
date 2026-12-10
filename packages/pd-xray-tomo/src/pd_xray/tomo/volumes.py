"""Reconstructed series for viewing: the finished tomograms of one or more OME-Zarr stores (from `reconstruct_series`)
as one time series, ordered by tomogram number. Reads values (1/pixel) from any stored resolution level, lazily.
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pd_xray.core import PdXrayError
from pd_xray.io.formats import FileStore
from pd_xray.io.omezarr import ChunkCache, OmeZarrVolume, open_omezarr

__all__ = ["VolumeSeries", "open_volume_series"]

logger = logging.getLogger(__name__)

Index = int | slice


@dataclass(frozen=True)
class _Step:
    store: int  # index into the stores
    t: int  # time step inside that store
    tomogram: int


class VolumeSeries:
    """Finished tomograms of several stores, one time axis ordered by tomogram number.

    Time steps still being written (not in a store's `time_steps_done`) are left out. All stores must have the same
    (z, y, x) shape and voxel size; their value ranges may differ (values are converted per store).

    Attributes:
        paths: The stores, as given.
        tomograms: Tomogram number of each time step.
        shape: (time, z, y, x) at full resolution.
        levels: Resolution levels in every store (0: full; n: 2^n smaller per axis).
        voxel_size_um: Voxel edge at full resolution.
    """

    def __init__(self, paths: Sequence[str | Path], storage: FileStore | None = None, cache: ChunkCache | None = None):
        if not paths:
            raise PdXrayError("Choose at least one volume store (.zarr).")
        self.paths = [str(p) for p in paths]
        self._levels: list[list[OmeZarrVolume]] = []
        try:
            steps: dict[int, tuple[_Step, str]] = {}
            for i, path in enumerate(self.paths):
                first = open_omezarr(path, 0, storage, cache)
                stores = [first]
                self._levels.append(stores)
                level = 1
                while True:
                    try:
                        stores.append(open_omezarr(path, level, storage, cache))
                    except PdXrayError:
                        break
                    level += 1
                numbers = first.metadata.get("tomograms") or list(range(first.shape[0]))
                for t in sorted(first.time_steps_done):
                    number = int(numbers[t])
                    if number in steps:
                        raise PdXrayError(f"Tomogram {number} is in {steps[number][1]} and in {path}; open only one.")
                    steps[number] = (_Step(i, t, number), path)
            first = self._levels[0][0]
            for stores, path in zip(self._levels, self.paths, strict=True):
                if stores[0].shape[1:] != first.shape[1:] or stores[0].voxel_size_um != first.voxel_size_um:
                    raise PdXrayError(
                        f"{path} is {stores[0].shape[1:]} voxels of {stores[0].voxel_size_um} um, "
                        f"{self.paths[0]} {first.shape[1:]} of {first.voxel_size_um} um: they can't form one series."
                    )
            if not steps:
                raise PdXrayError("No finished tomograms in " + ", ".join(self.paths) + ".")
        except BaseException:
            self.close()
            raise
        self._steps = [steps[n][0] for n in sorted(steps)]
        self.tomograms = [s.tomogram for s in self._steps]
        self.shape = (len(self._steps), *first.shape[1:])
        self.levels = min(len(stores) for stores in self._levels)
        self.voxel_size_um = first.voxel_size_um

    def level_shape(self, level: int) -> tuple[int, int, int]:
        """(z, y, x) of a resolution level."""
        return tuple(self._store(0, level).shape[1:])  # type: ignore[return-value]

    def _store(self, t: int, level: int) -> OmeZarrVolume:
        if not 0 <= level < self.levels:
            raise PdXrayError(f"Level {level} doesn't exist; levels are 0 to {self.levels - 1}.")
        return self._levels[self._steps[t].store][level]

    def read(
        self, t: int, level: int = 0, z: Index = slice(None), y: Index = slice(None), x: Index = slice(None)
    ) -> NDArray[np.float32]:
        """Values (float32, 1/pixel) of time step `t` at a resolution level; z, y, x index that level."""
        if not 0 <= t < self.shape[0]:
            raise PdXrayError(f"Time step {t} is out of range for {self.shape[0]} tomograms.")
        store = self._store(t, level)
        values: NDArray[np.float32] = store.values(store[self._steps[t].t, z, y, x])
        return values

    def location(self, t: int) -> tuple[str, int]:
        """The store holding time step `t`, and the time step's index in that store."""
        if not 0 <= t < self.shape[0]:
            raise PdXrayError(f"Time step {t} is out of range for {self.shape[0]} tomograms.")
        step = self._steps[t]
        return self.paths[step.store], step.t

    def info(self, t: int) -> dict[str, Any]:
        """What was recorded with time step `t` (tomogram, centre offset, clipped voxels, …) and its store."""
        step = self._steps[t]
        store = self._levels[step.store][0]
        lowest = store.add_offset
        return {
            **store.steps.get(str(step.t), {}),
            "tomogram": step.tomogram,
            "store": self.paths[step.store],
            "value_range": [lowest, lowest + store.scale_factor * 65535],
        }

    def close(self) -> None:
        for stores in self._levels:
            for store in stores:
                store.close()

    def __enter__(self) -> "VolumeSeries":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def open_volume_series(
    paths: Sequence[str | Path], storage: FileStore | None = None, cache: ChunkCache | None = None
) -> VolumeSeries:
    """Open reconstructed stores (written by `reconstruct_series`) as one time series; see `VolumeSeries`.

    Args:
        paths: The stores (.zarr folders), local or on `storage`.
        storage: Read through this storage (e.g. the NAS) instead of the local disk.
        cache: Keep decoded chunks here (e.g. the server's cache), so neighbouring slices are fast.

    Raises:
        PdXrayError: If a store can't be opened, two stores hold the same tomogram, or their shapes differ.
        MissingDependencyError: If numcodecs is not installed.
    """
    return VolumeSeries(paths, storage, cache)
