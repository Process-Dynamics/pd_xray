"""Shared test data: a beamline-like tomogram file, for opening scans through SFTP/S3."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

N_ANGLES, HEIGHT, WIDTH = 6, 8, 10


def projections() -> np.ndarray:
    """(angle, y, x) uint16 frames whose pixels encode their position."""
    a, y, x = np.meshgrid(np.arange(N_ANGLES), np.arange(HEIGHT), np.arange(WIDTH), indexing="ij")
    return (1000 + a * 100 + y * 10 + x).astype(np.uint16)


def write_beamline_tomogram(root: Path) -> str:
    """Like the TOMCAT files: a small per-tomogram file whose datasets are all virtual: projections over `t_prj.h5`,
    itself virtual over two writers' files (interleaved frames), dark/flat files under `_device_data/GigaFRoST/` and
    a `_theta.h5` file next to it.

    Returns:
        The tomogram file's path relative to `root`.
    """
    h5py = pytest.importorskip("h5py")
    device = root / "scan" / "_device_data" / "GigaFRoST"
    device.mkdir(parents=True)
    data, frame = projections(), (HEIGHT, WIDTH)
    writers = h5py.VirtualLayout((N_ANGLES, *frame), np.uint16)  # t_prj.h5: frames interleaved over 2 writers
    for i in range(2):
        with h5py.File(device / f"t_prj{i}.h5", "w") as f:
            f.create_dataset("02-tomcat-gf/data", data=data[i::2], chunks=(1, *frame))
        writers[i::2] = h5py.VirtualSource(f"./t_prj{i}.h5", "02-tomcat-gf/data", (N_ANGLES // 2, *frame))
    with h5py.File(device / "t_prj.h5", "w") as f:
        f.create_virtual_dataset("02-tomcat-gf/data", writers, fillvalue=0)
    layout = h5py.VirtualLayout((N_ANGLES, *frame), np.uint16)  # the tomogram file maps onto t_prj.h5 (nested)
    layout[:] = h5py.VirtualSource("./_device_data/GigaFRoST/t_prj.h5", "02-tomcat-gf/data", (N_ANGLES, *frame))
    with h5py.File(root / "scan" / "t_theta.h5", "w") as f:
        f["exchange/theta"] = np.linspace(0, 180, N_ANGLES, endpoint=False)
    with h5py.File(root / "scan" / "t.h5", "w") as f:
        f.create_virtual_dataset("exchange/data", layout, fillvalue=0)
        for name, value, n in (("dark", 100, 2), ("white", 3000, 3)):
            with h5py.File(device / f"t_{name}.h5", "w") as part:
                part["02-tomcat-gf/data"] = np.full((n, *frame), value, np.uint16)
            refs = h5py.VirtualLayout((n, *frame), np.uint16)
            refs[:] = h5py.VirtualSource(f"./_device_data/GigaFRoST/t_{name}.h5", "02-tomcat-gf/data", (n, *frame))
            f.create_virtual_dataset(f"exchange/data_{name}", refs, fillvalue=0)
        theta = h5py.VirtualLayout((N_ANGLES,), np.float64)
        theta[:] = h5py.VirtualSource("./t_theta.h5", "exchange/theta", (N_ANGLES,))
        f.create_virtual_dataset("exchange/theta", theta)
    return "scan/t.h5"


@pytest.fixture
def beamline_tomogram() -> Callable[[Path], str]:
    return write_beamline_tomogram
