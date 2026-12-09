"""OME-Zarr volumes: quantised round trip, resolution levels, lazy indexing, writes through a storage."""

import io
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("numcodecs")

from pd_xray.core import PdXrayError
from pd_xray.io.omezarr import OmeZarrWriter, open_omezarr

SHAPE = (2, 70, 50, 60)  # (t, z, y, x): not multiples of the chunk
LOW, HIGH = -2.0, 2.0


def volume(t: int) -> np.ndarray:
    rng = np.random.default_rng(t)
    z, y, _ = np.meshgrid(*(np.arange(n) for n in SHAPE[1:]), indexing="ij")
    return (np.sin(z / 7 + t) + np.cos(y / 5) * 0.5 + rng.normal(0, 0.05, SHAPE[1:])).astype(np.float32)


def write_all(path: Any, storage: Any = None, slab: int = 23, steps: tuple[int, ...] = (0, 1)) -> OmeZarrWriter:
    with OmeZarrWriter(path, SHAPE, 1.1, (LOW, HIGH), storage=storage, levels=2, chunk=16, workers=4) as writer:
        for t in steps:
            data = volume(t)
            for z0 in range(0, SHAPE[1], slab):
                writer.write(t, data[z0 : z0 + slab])
            writer.finish(t)
    return writer


def mean2(a: np.ndarray) -> np.ndarray:
    z, y, x = (n // 2 * 2 for n in a.shape)
    return a[:z, :y, :x].reshape(z // 2, 2, y // 2, 2, x // 2, 2).mean(axis=(1, 3, 5))


def test_round_trip_and_levels(tmp_path: Path) -> None:
    writer = write_all(tmp_path / "v.zarr")
    assert writer.clipped == 0
    step = (HIGH - LOW) / 65535
    for level in range(3):
        with open_omezarr(tmp_path / "v.zarr", level) as ds:
            assert ds.axes == ("time", "z", "y", "x") and ds.dtype == np.uint16
            assert ds.voxel_size_um == pytest.approx(1.1 * 2**level) and ds.time_steps_done == [0, 1]
            for t in (0, 1):
                expected = volume(t).astype(np.float64)
                for _ in range(level):
                    expected = mean2(expected)
                assert ds.shape[1:] == expected.shape
                np.testing.assert_allclose(ds.values(ds[t]), expected, atol=step / 2 + 1e-6)


def test_indexing_matches_numpy(tmp_path: Path) -> None:
    write_all(tmp_path / "v.zarr", slab=70)
    with open_omezarr(tmp_path / "v.zarr") as ds:
        whole = ds[:]
        for key in [1, (0, 33), (1, slice(None), 17), (0, slice(5, 60, 7), slice(None, None, -3), 59),
                    (slice(None), -1, slice(10, 40), slice(2, 3)), (0, slice(69, 0, -16))]:  # fmt: skip
            np.testing.assert_array_equal(ds[key], whole[key])


def test_zarr_python_reads_it(tmp_path: Path) -> None:
    zarr = pytest.importorskip("zarr")
    write_all(tmp_path / "v.zarr")
    group = zarr.open_group(str(tmp_path / "v.zarr"), mode="r")
    assert group.attrs["multiscales"][0]["axes"][1] == {"name": "z", "type": "space", "unit": "micrometer"}
    with open_omezarr(tmp_path / "v.zarr", 1) as ds:
        np.testing.assert_array_equal(group["1"][:], ds[:])


class DictStore:
    """In-memory writable store with `upload` like `pd_xray.storage`; counts objects written."""

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}

    def open(self, path: str) -> io.BytesIO:
        if path not in self.files:
            raise FileNotFoundError(path)
        return io.BytesIO(self.files[path])

    def stat(self, path: str) -> Any:
        raise NotImplementedError

    def list(self, path: str) -> list[Any]:
        raise NotImplementedError

    def upload(self, path: str, size: int, modified: float) -> Any:
        store = self

        class Upload:
            offset = 0

            def __init__(self) -> None:
                self.data = b""

            def write(self, data: bytes) -> None:
                self.data += data

            def commit(self) -> None:
                assert len(self.data) == size
                store.files[path] = self.data

            def close(self) -> None:
                pass

        return Upload()


def test_through_a_storage_and_missing_steps(tmp_path: Path) -> None:
    store = DictStore()
    write_all("recon/v.zarr", store, steps=(1,))
    chunks = [k for k in store.files if k.startswith("recon/v.zarr/0/")]
    assert len(chunks) == 2 + 5 * 4 * 4  # .zarray, .zattrs + time step 1 only, every chunk written once
    with open_omezarr("recon/v.zarr", storage=store) as ds:
        assert ds.time_steps_done == [1]
        assert not ds[0].any()  # never written: fill value
        np.testing.assert_allclose(ds.values(ds[1, 30]), volume(1)[30], atol=(HIGH - LOW) / 65535)


def test_errors(tmp_path: Path) -> None:
    path = tmp_path / "v.zarr"
    with OmeZarrWriter(path, SHAPE, 1.1, (LOW, HIGH), chunk=16, levels=1) as writer:
        writer.write(0, volume(0)[:10])
        with pytest.raises(PdXrayError, match="Finish time step 0"):
            writer.write(1, volume(1)[:10])
        with pytest.raises(PdXrayError, match="10 of 70 rows"):
            writer.finish(0)
        with pytest.raises(PdXrayError, match="would make 80"):
            writer.write(0, volume(0))
        writer.write(0, np.full((60, *SHAPE[2:]), 5.0))  # above the range: clipped and counted
        writer.finish(0)
        assert writer.clipped == 60 * SHAPE[2] * SHAPE[3]
    with pytest.raises(PdXrayError, match="already holds"):
        OmeZarrWriter(path, SHAPE, 1.1, (LOW, HIGH))
    with pytest.raises(PdXrayError, match="No OME-Zarr"):
        open_omezarr(tmp_path / "nothing")


def test_resume_keeps_finished_steps(tmp_path: Path) -> None:
    path = tmp_path / "v.zarr"
    with OmeZarrWriter(path, SHAPE, 1.1, (LOW, HIGH), chunk=16, levels=1) as writer:
        writer.write(0, volume(0))
        writer.finish(0, {"centre": 1.5})
        writer.write(1, volume(1)[:30])  # interrupted
    with OmeZarrWriter(path, SHAPE, 1.1, (LOW, HIGH), chunk=16, levels=1, resume=True) as writer:
        assert writer.done == [0] and writer.steps == {"0": {"centre": 1.5}}
        writer.write(1, volume(1))
        writer.finish(1)
    with open_omezarr(path) as ds:
        assert ds.time_steps_done == [0, 1] and ds.steps["0"] == {"centre": 1.5}
        np.testing.assert_allclose(ds.values(ds[0, 5]), volume(0)[5], atol=(HIGH - LOW) / 65535)
    with pytest.raises(PdXrayError, match="can't be resumed"):
        OmeZarrWriter(path, SHAPE, 1.1, (LOW, HIGH + 1), chunk=16, levels=1, resume=True)


def test_chunk_cache(tmp_path: Path) -> None:
    """Decoded chunks go to the cache given: a second read needs no file (here: deleted)."""
    import shutil

    class Cache:
        def __init__(self) -> None:
            self.items: dict[Any, Any] = {}

        def get_or_compute(self, key: Any, compute: Any) -> Any:
            if key not in self.items:
                self.items[key] = compute()
            return self.items[key]

    write_all(tmp_path / "v.zarr")
    cache = Cache()
    with open_omezarr(tmp_path / "v.zarr", cache=cache) as ds:
        first = ds[1, 20:40, :, 5]
        assert len(cache.items) == 2 * 4  # z chunks 1-2, y chunks 0-3, x chunk 0
        assert all(not block.flags.writeable for block in cache.items.values())
        shutil.rmtree(tmp_path / "v.zarr" / "0" / "1")
        np.testing.assert_array_equal(ds[1, 20:40, :, 5], first)
