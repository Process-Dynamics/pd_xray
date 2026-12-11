"""Labels of a reconstructed series for segmentation training: one label set ("manual", …) across the stores of a
`VolumeSeries`, indexed by the series' time steps. Each time step's masks live in its own store (`labels/<name>` in
it, see `pd_xray.io.omezarr.OmeZarrLabels`); the classes are kept the same in every store.
"""

import threading
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pd_xray.core import PdXrayError
from pd_xray.io.formats import FileStore
from pd_xray.io.omezarr import LabelClass, OmeZarrLabels, open_labels
from pd_xray.tomo.volumes import VolumeSeries

__all__ = ["SeriesLabels"]


class SeriesLabels:
    """One label set of a series: xy-slice masks by (time step, z) of the series. Thread-safe.

    The classes are those of the first store with any; a store with other classes gets them when a slice is saved
    there. Nothing is written until classes or slices are saved (then the label set is created in the store);
    saving needs a writable store (local disk or a storage with `upload`).

    Args:
        series: The series (its stores are where the labels are saved).
        name: Label set name, e.g. "manual".
        storage: The storage the series was opened from (None: local disk).

    Raises:
        PdXrayError: For an invalid name.
    """

    def __init__(self, series: VolumeSeries, name: str = "manual", storage: FileStore | None = None) -> None:
        self.series, self.name, self._storage = series, name, storage
        self._lock = threading.Lock()
        self._stores: dict[str, OmeZarrLabels | None] = {}  # None: no label set there yet
        for path in dict.fromkeys(series.location(t)[0] for t in range(series.shape[0])):
            try:
                self._stores[path] = open_labels(path, name, storage)
            except FileNotFoundError:
                self._stores[path] = None
        self.classes: list[LabelClass] = next((s.classes for s in self._stores.values() if s and s.classes), [])

    def _created(self, path: str) -> OmeZarrLabels:
        store = self._stores[path]
        if store is None:
            store = self._stores[path] = open_labels(path, self.name, self._storage, create=True)
        return store

    @property
    def labelled(self) -> list[tuple[int, int]]:
        """Saved slices as sorted (series time step, z) pairs."""
        where = {self.series.location(t): t for t in range(self.series.shape[0])}
        return sorted(
            (where[path, t], z)
            for path, store in self._stores.items()
            for t, z in (store.labelled if store else [])
            if (path, t) in where  # time steps not in the series (unfinished) are left out
        )

    def read_slice(self, t: int, z: int) -> NDArray[np.uint8] | None:
        """The saved (y, x) uint8 mask, or None if the slice was never saved."""
        path, step = self.series.location(t)
        store = self._stores[path]
        return None if store is None else store.read_slice(step, z)

    def write_slice(self, t: int, z: int, mask: NDArray[Any]) -> None:
        """Save a (y, x) uint8 mask (0: not labelled, else a class index)."""
        path, step = self.series.location(t)
        with self._lock:
            store = self._created(path)
            if store.classes != self.classes:
                store.set_classes(self.classes)
            store.write_slice(step, z, mask)

    def clear_slice(self, t: int, z: int) -> None:
        """Forget a saved slice."""
        path, step = self.series.location(t)
        with self._lock:
            store = self._stores[path]
            if store is not None:
                store.clear_slice(step, z)

    def remove_class(self, index: int, replace_with: int = 0) -> int:
        """Remove a class in every store; its saved pixels become `replace_with` (see `OmeZarrLabels.remove_class`).

        Returns:
            Number of saved slices changed.
        """
        with self._lock:
            if index not in {c.index for c in self.classes}:
                raise PdXrayError(f"There is no class {index}.")
            changed = 0
            for store in self._stores.values():
                if store is None:
                    continue  # nothing saved in that store yet
                if store.classes != self.classes:
                    store.set_classes(self.classes)
                changed += store.remove_class(index, replace_with)
            self.classes = [c for c in self.classes if c.index != index]
            return changed

    def set_classes(self, classes: Sequence[LabelClass]) -> None:
        """Replace the classes in every store (see `OmeZarrLabels.set_classes`)."""
        with self._lock:
            for path in self._stores:
                self._created(path).set_classes(classes)
            self.classes = list(classes)
