"""Averaging dark/flat frames over files, and counting projections."""

from pathlib import Path

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

from pd_xray.core import PdXrayError  # noqa: E402
from pd_xray.tomo import TomoLayoutError, average_references, count_projections  # noqa: E402


def test_average_over_files_with_different_frame_counts(tmp_path: Path) -> None:
    for name, values in (("a.h5", [100, 100, 100]), ("b.h5", [140])):  # mean of all 4 frames: 110
        with h5py.File(tmp_path / name, "w") as f:
            f["scan/flat"] = np.array(values, np.uint16)[:, None, None] + np.zeros((1, 2, 3), np.uint16)
    seen = []
    mean = average_references([tmp_path / "a.h5", tmp_path / "b.h5"], "scan/flat", progress=seen.append)
    assert mean.dtype == np.float32 and mean.shape == (2, 3) and np.allclose(mean, 110)
    assert [p.current for p in seen] == [0, 1, 2]
    with pytest.raises(PdXrayError, match="projections' size"):
        average_references([tmp_path / "a.h5"], "scan/flat", frame=(4, 4))


def test_count_projections(tmp_path: Path) -> None:
    for name, n, shape in (("p0.h5", 3, (4, 5)), ("p1.h5", 2, (4, 5)), ("odd.h5", 2, (4, 6))):
        with h5py.File(tmp_path / name, "w") as f:
            f["exchange/data"] = np.zeros((n, *shape), np.uint16)
    layout, counts, frame, dtype = count_projections([tmp_path / "p0.h5", tmp_path / "p1.h5"])
    assert (layout.kind, counts, frame, dtype) == ("data_exchange", [3, 2], (4, 5), np.uint16)
    with pytest.raises(TomoLayoutError, match="every file must match"):
        count_projections([tmp_path / "p0.h5", tmp_path / "odd.h5"])
