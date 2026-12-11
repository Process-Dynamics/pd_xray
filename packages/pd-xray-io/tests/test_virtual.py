"""Virtual datasets read through a storage: must equal HDF5's own (local) reading of the same VDS."""

from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

from pd_xray.io import open_dataset  # noqa: E402
from pd_xray.io.hdf5 import hdf5_tree  # noqa: E402
from pd_xray.io.virtual import VirtualDataset, VirtualSourceError  # noqa: E402

SHAPE = (12, 5, 7)


class FileStore:
    """Files under `root` by relative path, as file objects (like a NAS or S3 storage)."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def open(self, path: str) -> BinaryIO:
        return (self.root / path).open("rb")

    def stat(self, path: str) -> Any:
        raise NotImplementedError

    def list(self, path: str) -> list[Any]:
        raise NotImplementedError


def frames(first: int, n: int) -> np.ndarray:
    """Frames whose pixels encode (frame, y, x), so any misplaced element shows."""
    f, y, x = np.meshgrid(np.arange(first, first + n), np.arange(SHAPE[1]), np.arange(SHAPE[2]), indexing="ij")
    return (f * 1000 + y * 10 + x).astype(np.uint16)


def make_vds(root: Path) -> Path:
    """Frames 0-3 from two block files, 4-9 interleaved from three writers (stride 3), 10 from the file itself,
    frame 11 unmapped (fill value). Only x columns 1-6 of the interleaved part map (column 0 = fill)."""
    (root / "dev").mkdir()
    layout = h5py.VirtualLayout(SHAPE, np.uint16)
    for i in range(2):
        with h5py.File(root / "dev" / f"block{i}.h5", "w") as f:
            f["d"] = frames(2 * i, 2)
        layout[2 * i : 2 * i + 2] = h5py.VirtualSource(f"./dev/block{i}.h5", "d", shape=(2, *SHAPE[1:]))
    for w in range(3):
        with h5py.File(root / "dev" / f"w{w}.h5", "w") as f:
            f["d"] = np.stack([frames(4 + w + 3 * k, 1)[0] for k in range(2)])
        source = h5py.VirtualSource(f"./dev/w{w}.h5", "d", shape=(2, *SHAPE[1:]))
        layout[4 + w : 10 : 3, :, 1:] = source[:, :, 1:]
    path = root / "tomo.h5"
    with h5py.File(path, "w") as f:
        f["own"] = frames(10, 1)
        layout[10:11] = h5py.VirtualSource(".", "own", shape=(1, *SHAPE[1:]))
        f.create_virtual_dataset("data", layout, fillvalue=7)
        f["data"].attrs["units"] = "counts"
        theta = h5py.VirtualLayout((12,), np.float64)
        with h5py.File(root / "theta.h5", "w") as t:
            t["theta"] = np.linspace(0, 180, 12)
        theta[:] = h5py.VirtualSource("./theta.h5", "theta", shape=(12,))
        f.create_virtual_dataset("theta", theta)
    return path


@pytest.mark.parametrize(
    "key",
    [
        (),
        5,
        -1,
        (slice(None), 2),
        (slice(1, 11, 2), slice(None), 3),
        ([9, 0, 4, 4], 1),
        (slice(None), [4, 0, 2], [6, 0]),
        (Ellipsis, 0),
        (slice(10, 2, -3),),
    ],
)
def test_reads_equal_local_hdf5(tmp_path: Path, key: Any) -> None:
    path = make_vds(tmp_path)
    with h5py.File(path, "r") as local:
        whole = local["data"][()]  # HDF5's own reading (sources found on disk)
    assert 7 in whole[11] and 7 in whole[4:10, :, 0]  # unmapped regions read as the fill value
    with (
        path.open("rb") as handle,
        h5py.File(handle, "r") as remote,
        VirtualDataset(remote["data"], "tomo.h5", FileStore(tmp_path)) as virtual,
    ):
        assert virtual.shape == SHAPE and virtual.attrs["units"] == "counts"
        got = virtual[key]
    assert got.dtype == np.uint16
    lists = [i for i, k in enumerate(key if isinstance(key, tuple) else (key,)) if isinstance(k, list)]
    expected = whole[:, key[1]][:, :, key[2]] if len(lists) == 2 else whole[key]  # outer indexing, as h5py
    np.testing.assert_array_equal(got, expected)


def test_open_dataset_and_tree_through_store(tmp_path: Path) -> None:
    path = make_vds(tmp_path)
    store = FileStore(tmp_path)
    with h5py.File(path, "r") as local:
        expected = local["data"][()]
    with open_dataset("tomo.h5", storage=store, dataset="data") as ds:
        np.testing.assert_array_equal(ds[3:6], expected[3:6])
    theta = next(node for node in hdf5_tree("tomo.h5", store) if node.name == "/theta")
    assert theta.value is None and "Virtual dataset" in theta.warnings[0]  # not silently read as fill values


def test_missing_or_absolute_sources(tmp_path: Path) -> None:
    path = make_vds(tmp_path)
    (tmp_path / "dev" / "w1.h5").unlink()
    with path.open("rb") as handle, h5py.File(handle, "r") as f, pytest.raises(VirtualSourceError, match=r"w1\.h5"):
        VirtualDataset(f["data"], "tomo.h5", FileStore(tmp_path))
    with h5py.File(tmp_path / "abs.h5", "w") as f:
        layout = h5py.VirtualLayout((2,), np.float64)
        layout[:] = h5py.VirtualSource(str(tmp_path / "theta.h5"), "theta", shape=(12,))[:2]
        f.create_virtual_dataset("x", layout)
    with (tmp_path / "abs.h5").open("rb") as handle, h5py.File(handle, "r") as f, pytest.raises(VirtualSourceError):
        VirtualDataset(f["x"], "abs.h5", FileStore(tmp_path))


def test_unlimited_mapping_follows_the_source(tmp_path: Path) -> None:
    """A growing writer's VDS (unlimited count): only frames the source has so far are mapped."""
    with h5py.File(tmp_path / "grow.h5", "w") as f:
        f.create_dataset("d", data=frames(0, 3), maxshape=(None, *SHAPE[1:]), chunks=(1, *SHAPE[1:]))
    with h5py.File(tmp_path / "v.h5", "w") as f:
        layout = h5py.VirtualLayout((6, *SHAPE[1:]), np.uint16, maxshape=(None, *SHAPE[1:]))
        source = h5py.VirtualSource("./grow.h5", "d", shape=(3, *SHAPE[1:]), maxshape=(None, *SHAPE[1:]))
        layout[0 : h5py.h5s.UNLIMITED] = source[0 : h5py.h5s.UNLIMITED]
        f.create_virtual_dataset("data", layout, fillvalue=9)
    with h5py.File(tmp_path / "v.h5", "r") as local:
        expected = local["data"][()]
    with (
        (tmp_path / "v.h5").open("rb") as handle,
        h5py.File(handle, "r") as f,
        VirtualDataset(f["data"], "v.h5", FileStore(tmp_path)) as virtual,
    ):
        np.testing.assert_array_equal(virtual[()], expected)
