"""SFTPStorage against an in-process asyncssh SFTP server (password "secret", chrooted to a temp folder)."""

import asyncio
import subprocess
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

asyncssh = pytest.importorskip("asyncssh")

from pd_xray.storage import AuthenticationError, HostKeyError, SFTPStorage, StorageConnectionError  # noqa: E402

PASSWORD = "secret"


class _Server(asyncssh.SSHServer):  # type: ignore[misc]
    def begin_auth(self, username: str) -> bool:
        return True

    def password_auth_supported(self) -> bool:
        return True

    def validate_password(self, username: str, password: str) -> bool:
        return password == PASSWORD


class _Sftp:
    """A running SFTP server: `port`, `fingerprint` of its host key, `root` folder it serves, and `stop()`."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()
        key = asyncssh.generate_private_key("ssh-ed25519")
        self.fingerprint = key.get_fingerprint()

        def sftp_factory(channel: Any) -> Any:
            return asyncssh.SFTPServer(channel, chroot=str(root))

        async def start() -> Any:
            return await asyncssh.listen(
                "127.0.0.1", 0, server_host_keys=[key], server_factory=_Server, sftp_factory=sftp_factory
            )

        self.server = asyncio.run_coroutine_threadsafe(start(), self.loop).result()
        self.port = self.server.sockets[0].getsockname()[1]

    def stop(self) -> None:
        async def close() -> None:  # on the server's own loop: closing from another thread races with it
            self.server.close()
            await self.server.wait_closed()

        asyncio.run_coroutine_threadsafe(close(), self.loop).result()
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join()


@pytest.fixture
def server(tmp_path: Path) -> Iterator[_Sftp]:
    (tmp_path / "scans" / "0042").mkdir(parents=True)
    (tmp_path / "scans" / "0042" / "a.bin").write_bytes(bytes(range(256)) * 4096)  # 1 MiB
    (tmp_path / "notes.txt").write_text("hi")
    (tmp_path / "to_scans").symlink_to("scans")
    running = _Sftp(tmp_path)
    yield running
    running.stop()


def _storage(server: _Sftp, **kwargs: Any) -> SFTPStorage:
    options: dict[str, Any] = {"port": server.port, "password": PASSWORD, "host_key": server.fingerprint}
    return SFTPStorage("127.0.0.1", "user", **(options | kwargs))


def test_list_stat_open(server: _Sftp) -> None:
    with _storage(server) as storage:
        storage.check()
        assert {(e.name, e.is_dir, e.size) for e in storage.list()} == {
            ("scans", True, None),
            ("notes.txt", False, 2),
            ("to_scans", True, None),  # symlinks are followed
        }
        [entry] = storage.list("scans/0042")
        assert (entry.path, entry.size) == ("scans/0042/a.bin", 1 << 20)
        assert storage.stat("/scans/0042/a.bin") == entry
        with storage.open("scans/0042/a.bin") as f:
            f.seek(1000)
            assert f.read(4) == bytes([232, 233, 234, 235])
            f.seek(-2, 2)
            assert f.read() == bytes([254, 255])
            f.seek(0)
            assert f.read() == bytes(range(256)) * 4096
        with pytest.raises(FileNotFoundError):
            storage.stat("missing")
        with pytest.raises(NotADirectoryError):
            storage.list("notes.txt")
        with pytest.raises(IsADirectoryError):
            storage.open("scans")


def test_root(server: _Sftp) -> None:
    with _storage(server, root="/scans") as storage:
        assert [e.path for e in storage.list()] == ["0042"]
        assert storage.stat("0042/a.bin").size == 1 << 20
    with (
        _storage(server, root="/volume1/scans") as storage,  # Synology: shares are at "/"
        pytest.raises(FileNotFoundError, match=r"'/volume1/scans' doesn't exist.*Folders at '/': .*scans"),
    ):
        storage.check()


def test_errors(server: _Sftp) -> None:
    with pytest.raises(AuthenticationError, match="refused the login"):
        _storage(server, password="wrong").check()
    with pytest.raises(HostKeyError) as caught:
        _storage(server, host_key=None).check()  # not in known_hosts
    assert caught.value.fingerprint == server.fingerprint
    assert PASSWORD not in str(caught.value)
    with pytest.raises(HostKeyError, match="doesn't match"):
        _storage(server, host_key="SHA256:wrong").check()
    with pytest.raises(StorageConnectionError):
        SFTPStorage("127.0.0.1", "user", port=1, password=PASSWORD).check()


def test_reconnects(server: _Sftp) -> None:
    with _storage(server) as storage:
        storage.check()
        storage._run(storage._reset())  # as if the server dropped the connection
        assert storage.stat("notes.txt").size == 2


def test_copy_folder(server: _Sftp, tmp_path_factory: pytest.TempPathFactory) -> None:
    from pd_xray.storage import LocalStorage, copy

    destination = tmp_path_factory.mktemp("dst")
    with _storage(server) as storage:
        result = copy(storage, "scans", LocalStorage(destination), "scans", verify=True)
        assert (result.copied, result.checksummed) == (1, 1)
        assert (destination / "scans" / "0042" / "a.bin").read_bytes() == bytes(range(256)) * 4096


def test_upload_cancel_resume(
    server: _Sftp, tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from pd_xray.core import CancelToken, OperationCancelledError, Progress
    from pd_xray.storage import LocalStorage, StorageError, copy, transfer

    monkeypatch.setattr(transfer, "CHUNK_BYTES", 256 << 10)
    local_root = tmp_path_factory.mktemp("local")
    (local_root / "scan").mkdir()
    data = os.urandom(3 << 20)
    (local_root / "scan" / "a.bin").write_bytes(data)
    os.utime(local_root / "scan" / "a.bin", (1_700_000_000, 1_700_000_000))
    local, stop = LocalStorage(local_root), CancelToken()

    def cancel_after_some(update: Progress) -> None:
        if update.current >= 1 << 20:
            stop.cancel()

    uploaded = server.root / "up" / "scan"
    with _storage(server) as storage:
        with pytest.raises(OperationCancelledError):
            copy(local, "scan", storage, "up/scan", progress=cancel_after_some, cancel=stop)
        [part] = uploaded.glob(".a.bin.*.pd-xray-part")
        kept = part.stat().st_size
        assert 1 << 20 <= kept < len(data) and not (uploaded / "a.bin").exists()
        (uploaded / ".a.bin.5-1.pd-xray-part").write_bytes(b"stale")

        result = copy(local, "scan", storage, "up/scan", verify=True)
        assert (result.copied, result.checksummed, result.bytes_copied) == (1, 1, len(data) - kept)
        assert (uploaded / "a.bin").read_bytes() == data
        assert int((uploaded / "a.bin").stat().st_mtime) == 1_700_000_000
        assert sorted(p.name for p in uploaded.iterdir()) == ["a.bin"]
        assert copy(local, "scan", storage, "up/scan").skipped == 1

        assert copy(storage, "up", storage, "copied").copied == 1  # NAS -> NAS
        assert (server.root / "copied" / "scan" / "a.bin").read_bytes() == data
        with pytest.raises(StorageError, match="into itself"):
            copy(storage, "up", storage, "up/inner")


def test_datasets_open_lazily_over_sftp(server: _Sftp) -> None:
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("tifffile")
    import numpy as np

    from pd_xray.io import ArrayDataset, convert, open_dataset

    data = np.arange(40 * 300 * 200, dtype=np.uint16).reshape(40, 300, 200)  # 4.8 MB
    with h5py.File(server.root / "scans" / "s.h5", "w") as f:
        f.create_dataset("images", data=data, chunks=(1, 300, 200))
    convert(ArrayDataset(data, ("angle", "y", "x")), server.root / "scans" / "s.tif")
    with _storage(server) as storage:
        reads: list[int] = []
        read_range = storage.read_range
        storage.read_range = lambda path, offset, size: reads.append(size) or read_range(path, offset, size)  # type: ignore[method-assign]
        for name in ("scans/s.h5", "scans/s.tif"):
            reads.clear()
            with open_dataset(name, storage=storage) as ds:
                np.testing.assert_array_equal(ds[30], data[30])
                np.testing.assert_array_equal(ds[1:3, 10], data[1:3, 10])
            assert sum(reads) < data.nbytes / 3, name  # 3 frames, metadata, 256 KB blocks: not the whole file


def test_beamline_tomogram_over_sftp(server: _Sftp, beamline_tomogram: Any) -> None:
    """The Synology case: a per-tomogram file of virtual datasets opens with its sources read over SFTP."""
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("pd_xray.tomo")
    import numpy as np

    from pd_xray.tomo import open_tomo_scan

    path = beamline_tomogram(server.root)
    with h5py.File(server.root / path, "r") as local:  # HDF5's own reading: sources found on disk
        data, theta = local["exchange/data"][()], local["exchange/theta"][()]
    with _storage(server) as storage, open_tomo_scan(path, storage=storage) as scan:
        np.testing.assert_array_equal(scan.projections[:], data)
        np.testing.assert_array_equal(scan.projections[:, 4], data[:, 4])  # a sinogram row
        assert scan.darks is not None and scan.flats is not None
        assert scan.darks.shape[0] == 2 and int(scan.flats[2, 0, 0]) == 3000
        assert scan.angles is not None and scan.angles.tolist() == theta.tolist()


def test_omezarr_volume_over_sftp(server: _Sftp) -> None:
    """The Synology case: write a quantised OME-Zarr volume slab by slab over SFTP, read it back lazily."""
    pytest.importorskip("numcodecs")
    import numpy as np

    from pd_xray.io.omezarr import OmeZarrWriter, open_omezarr

    data = np.random.default_rng(0).normal(0, 1, (40, 48, 56)).astype(np.float32)
    with _storage(server) as storage:
        with OmeZarrWriter("recon/v.zarr", (1, *data.shape), 1.1, (-6, 6), storage=storage, chunk=16, levels=1) as w:
            for z0 in range(0, 40, 16):
                w.write(0, data[z0 : z0 + 16])
            w.finish(0)
        with open_omezarr("recon/v.zarr", storage=storage) as volume:
            np.testing.assert_allclose(volume.values(volume[0, :, 20]), data[:, 20], atol=12 / 65535)
    assert not list((server.root / "recon" / "v.zarr").rglob("*.pd-xray-part"))  # no partial files left


def test_free_space(server: _Sftp) -> None:
    import shutil

    with _storage(server) as storage:
        free = storage.free_space("not/yet/made")  # nearest existing parent
    assert free is None or abs(free - shutil.disk_usage(server.root).free) < 1e9


def _read_in_child(storage: SFTPStorage, queue: Any) -> None:
    queue.put(storage.read_range("scans/0042/a.bin", 1000, 4))


@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
def test_reads_in_a_forked_child(server: _Sftp) -> None:
    """A storage connected before a fork (e.g. a DataLoader worker) reads in the child; the parent keeps working."""
    import multiprocessing

    with _storage(server) as storage:
        assert storage.read_range("scans/0042/a.bin", 0, 2) == bytes([0, 1])  # connected, loop thread running
        context = multiprocessing.get_context("fork")
        queue = context.Queue()
        child = context.Process(target=_read_in_child, args=(storage, queue))
        child.start()
        child.join(30)
        hung = child.is_alive()
        child.kill()
        assert not hung, "the forked child hung"
        assert queue.get(timeout=5) == bytes([232, 233, 234, 235])
        assert storage.read_range("scans/0042/a.bin", 2, 2) == bytes([2, 3])


def test_import_is_quiet() -> None:
    # cryptography >= 51 deprecates DSA, which asyncssh names at import; users should not see that warning.
    code = "from pd_xray.storage.sftp import _asyncssh; _asyncssh()"
    result = subprocess.run([sys.executable, "-W", "error", "-c", code], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
