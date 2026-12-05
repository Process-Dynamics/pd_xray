from pathlib import Path

import numpy as np
import pytest

from pd_xray.core import PdXrayError
from pd_xray.storage import LocalStorage

h5py = pytest.importorskip("h5py")

from pd_xray.server import isolated  # noqa: E402
from pd_xray.server.isolated import HDF5CrashError, run_isolated  # noqa: E402


def test_crash_becomes_an_error() -> None:
    crash = "__import__('ctypes').string_at(0)"  # segmentation fault in the child
    with pytest.raises(HDF5CrashError, match="segmentation fault"):
        run_isolated(eval, crash, None)  # type: ignore[arg-type]
    with pytest.raises(PdXrayError, match="ZeroDivisionError"):  # other errors come back as readable messages
        run_isolated(eval, "1 / 0", None)  # type: ignore[arg-type]
    with pytest.raises(FileNotFoundError):
        run_isolated(eval, "open('/nonexistent')", None)  # type: ignore[arg-type]


def test_reads_files_on_a_storage_through_the_parent(tmp_path: Path) -> None:
    with h5py.File(tmp_path / "a.h5", "w") as f:
        f["entry/data"] = np.zeros((3, 40, 50), np.uint16)  # too large to list
        f["entry/energy"] = 25.0
    nodes = run_isolated(isolated.hdf5_contents, Path("/a.h5"), LocalStorage(tmp_path))
    assert [(n["name"], n["value"]) for n in nodes] == [
        ("/", None),
        ("/entry", None),
        ("/entry/data", None),
        ("/entry/energy", 25.0),
    ]
    run_isolated(isolated.probe_dataset, Path("/a.h5"), LocalStorage(tmp_path), None, {"dataset": "entry/data"})


def test_counts_read_several_files_on_the_storage(tmp_path: Path) -> None:
    for name, n in (("p0.h5", 3), ("p1.h5", 2)):
        with h5py.File(tmp_path / name, "w") as f:
            f["exchange/data"] = np.zeros((n, 4, 5), np.uint16)
    files = [Path("/p0.h5"), Path("/p1.h5")]
    layout, counts, frame, dtype = run_isolated(isolated.tomo_counts, files[0], LocalStorage(tmp_path), files, None)
    assert (layout.kind, counts, frame, dtype) == ("data_exchange", [3, 2], [4, 5], "uint16")
    with pytest.raises(FileNotFoundError):
        run_isolated(isolated.tomo_counts, files[0], LocalStorage(tmp_path), [*files, Path("/p2.h5")], None)
