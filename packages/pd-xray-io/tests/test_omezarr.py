"""OME-Zarr volumes: quantised round trip, resolution levels, lazy indexing, writes through a storage."""

import io
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("numcodecs")

from pd_xray.core import PdXrayError
from pd_xray.io.omezarr import LabelClass, OmeZarrWriter, open_labels, open_omezarr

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


def _read_in_child(volume: Any, queue: Any) -> None:
    queue.put(volume[1, 5:10, 0:5, 7].copy())  # one chunk: an idle thread of the parent's pool would be "used"


@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
def test_reads_in_a_forked_child(tmp_path: Path) -> None:
    """A volume opened before a fork (e.g. a PyTorch DataLoader worker) reads in the child instead of hanging."""
    import multiprocessing

    write_all(tmp_path / "v.zarr")
    stored = open_omezarr(tmp_path / "v.zarr")
    expected = stored[:][1, 5:10, 0:5, 7]  # whole volume: all reading threads now exist (and idle) in this process
    context = multiprocessing.get_context("fork")
    queue = context.Queue()
    child = context.Process(target=_read_in_child, args=(stored, queue))
    child.start()
    child.join(30)
    hung = child.is_alive()
    child.kill()
    assert not hung, "the forked child hung"
    np.testing.assert_array_equal(queue.get(timeout=5), expected)
    stored.close()


CLASSES = [LabelClass(1, "Al", (0, 120, 255, 160)), LabelClass(2, "IMC", (255, 80, 0, 160), locked=True)]


def mask(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 3, SHAPE[2:], dtype=np.uint8)


@pytest.mark.parametrize("through_storage", [False, True])
def test_labels_round_trip(tmp_path: Path, through_storage: bool) -> None:
    storage = DictStore() if through_storage else None
    path = "v.zarr" if through_storage else str(tmp_path / "v.zarr")
    write_all(path, storage)
    with pytest.raises(FileNotFoundError, match="no label set"):
        open_labels(path, storage=storage)
    labels = open_labels(path, storage=storage, create=True)
    assert labels.shape == SHAPE and labels.classes == [] and labels.labelled == []
    with pytest.raises(PdXrayError, match="no class"):
        labels.write_slice(1, 3, mask(0))  # classes first
    labels.set_classes(CLASSES)
    labels.write_slice(1, 3, mask(0))
    labels.write_slice(0, 69, mask(1))
    labels.write_slice(1, 3, mask(2))  # replaces
    again = open_labels(path, storage=storage)  # what another process sees
    assert again.classes == CLASSES and again.labelled == [(0, 69), (1, 3)]
    np.testing.assert_array_equal(again.read_slice(1, 3), mask(2))
    assert again.read_slice(1, 4) is None
    with pytest.raises(PdXrayError, match="remove_class"):
        again.set_classes(CLASSES[:1])  # index 2 may be in saved slices
    again.clear_slice(1, 3)
    assert open_labels(path, storage=storage).labelled == [(0, 69)]
    with pytest.raises(PdXrayError, match="outside"):
        again.read_slice(2, 0)
    with pytest.raises(PdXrayError, match="uint8"):
        again.write_slice(0, 0, mask(0).astype(np.uint16))
    with open_omezarr(path, storage=storage) as volume:  # the volume is unchanged and still opens
        assert volume.time_steps_done == [0, 1]


def test_labels_follow_ome_zarr(tmp_path: Path) -> None:
    zarr = pytest.importorskip("zarr")
    write_all(tmp_path / "v.zarr")
    labels = open_labels(tmp_path / "v.zarr", "manual", create=True)
    labels.set_classes(CLASSES)
    labels.write_slice(1, 3, mask(0))
    open_labels(tmp_path / "v.zarr", "auto", create=True)
    group = zarr.open_group(str(tmp_path / "v.zarr"), mode="r")
    assert group["labels"].attrs["labels"] == ["auto", "manual"]
    manual = group["labels/manual"]
    assert manual.attrs["image-label"]["colors"][1] == {"label-value": 2, "rgba": [255, 80, 0, 160]}
    assert manual.attrs["multiscales"][0]["datasets"][0]["path"] == "0"
    array = manual["0"]
    assert array.shape == SHAPE and array.chunks == (1, 1, *SHAPE[2:])
    np.testing.assert_array_equal(array[1, 3], mask(0))
    assert not array[1, 4].any()
    with pytest.raises(PdXrayError, match="names use"):
        open_labels(tmp_path / "v.zarr", "../x", create=True)


def test_remove_class(tmp_path: Path) -> None:
    write_all(tmp_path / "v.zarr")
    labels = open_labels(tmp_path / "v.zarr", create=True)
    labels.set_classes([*CLASSES, LabelClass(3, "pore", (0, 0, 0, 255))])
    only_two = np.where(mask(0) == 2, 2, 0).astype(np.uint8)
    labels.write_slice(0, 1, mask(0))
    labels.write_slice(0, 2, only_two)
    labels.write_slice(1, 0, np.full(SHAPE[2:], 3, np.uint8))  # no class 2: unchanged
    assert labels.remove_class(2, replace_with=1) == 2  # merge IMC into Al
    again = open_labels(tmp_path / "v.zarr")
    assert [c.index for c in again.classes] == [1, 3]
    np.testing.assert_array_equal(again.read_slice(0, 1), np.where(mask(0) == 2, 1, mask(0)))
    assert again.labelled == [(0, 1), (0, 2), (1, 0)]
    assert again.remove_class(1) == 2  # to "not labelled": slices (0, 1) and (0, 2) are empty now, so unlisted
    assert again.labelled == [(1, 0)] and again.read_slice(0, 1) is None
    with pytest.raises(PdXrayError, match="no class"):
        again.remove_class(1)
    with pytest.raises(PdXrayError, match="not 3"):
        again.remove_class(3, replace_with=3)
