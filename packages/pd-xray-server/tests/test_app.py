import io
import json
import threading
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from pd_xray.core import CancelToken, OperationCancelledError, ProgressCallback, track
from pd_xray.server import Settings, create_app
from pd_xray.server import app as app_module
from pd_xray.server.cache import LRUCache
from pd_xray.server.colormaps import COLORMAPS

DATA = (np.arange(3 * 600 * 700) % 50_000).astype(np.uint16).reshape(3, 600, 700)
FINISHED = ("done", "failed", "cancelled")


@pytest.fixture
def root(tmp_path: Path) -> Path:
    with h5py.File(tmp_path / "scan.h5", "w") as f:
        f["images"] = DATA
        f["dark"] = DATA[0]
    (tmp_path / "sub").mkdir()
    (tmp_path / "notes.txt").write_text("x")
    return tmp_path


@pytest.fixture
def client(root: Path) -> Any:
    with TestClient(create_app(Settings(roots=(root,), tile_size=256))) as client:
        yield client


def test_browse_and_path_checks(client: TestClient, root: Path, tmp_path_factory: pytest.TempPathFactory) -> None:
    listing = client.get("/api/files", params={"path": str(root)}).json()
    assert [(e["name"], e["openable"]) for e in listing["entries"]] == [
        ("sub", False),
        ("notes.txt", False),
        ("scan.h5", True),
    ]
    assert listing["parent"] is None
    assert client.get("/api/files", params={"path": str(root / "sub")}).json()["parent"] == str(root)
    assert client.get("/api/files", params={"path": str(root / "sub" / ".." / "..")}).status_code == 403
    outside = tmp_path_factory.mktemp("outside")
    (root / "link").symlink_to(outside)
    assert client.get("/api/files", params={"path": str(root / "link")}).status_code == 403
    assert client.get("/api/files", params={"path": "relative/path"}).status_code == 403


def test_open_and_tiles(client: TestClient, root: Path) -> None:
    inspected = client.get("/api/inspect", params={"path": str(root / "scan.h5")}).json()
    assert {d["name"] for d in inspected["datasets"]} == {"images", "dark"}
    response = client.post("/api/datasets", json={"path": str(root / "scan.h5")})
    assert response.status_code == 400 and "choose one" in response.json()["detail"]

    info = client.post("/api/datasets", json={"path": str(root / "scan.h5"), "dataset": "images"}).json()
    assert info["frame_shape"] == [3] and (info["height"], info["width"], info["levels"]) == (600, 700, 3)
    base = f"/api/datasets/{info['id']}/frames"

    tile = client.get(f"{base}/1/tiles/0/1_0.png", params={"vmin": 20_000, "vmax": 20_255})
    assert tile.status_code == 200 and tile.headers["content-type"] == "image/png"
    pixels = np.asarray(Image.open(io.BytesIO(tile.content)))
    expected = np.clip(DATA[1, :256, 256:512].astype(int) - 20_000, 0, 255)
    assert 0 < (expected == 0).sum() < expected.size  # tile spans the contrast window
    np.testing.assert_array_equal(pixels, expected)

    top = np.asarray(Image.open(io.BytesIO(client.get(f"{base}/2/tiles/2/0_0.jpeg").content)))
    assert top.shape == (150, 175)  # ceil(600 / 4), ceil(700 / 4): whole frame in one tile
    stats = client.get(f"{base}/2/stats").json()
    assert (stats["min"], stats["max"]) == (DATA[2].min(), DATA[2].max())

    assert client.get(f"{base}/3/stats").status_code == 400
    assert client.get(f"{base}/0,0/stats").status_code == 400
    assert client.get(f"{base}/0/tiles/0/3_0.png").status_code == 404
    assert client.get(f"{base}/0/tiles/3/0_0.png").status_code == 404
    assert client.delete(f"/api/datasets/{info['id']}").status_code == 204
    assert client.get(f"{base}/0/stats").status_code == 404


def test_frame_image_download(client: TestClient, root: Path) -> None:
    """Save the slice: PNG is the whole rendered frame (contrast applied), TIFF the raw data values."""
    import tifffile

    info = client.post("/api/datasets", json={"path": str(root / "scan.h5"), "dataset": "images"}).json()
    base = f"/api/datasets/{info['id']}/frames"

    png = client.get(f"{base}/1/image.png", params={"vmin": 20_000, "vmax": 20_255})
    assert png.status_code == 200 and png.headers["content-type"] == "image/png"
    assert png.headers["content-disposition"] == 'attachment; filename="scan_1.png"'
    pixels = np.asarray(Image.open(io.BytesIO(png.content)))
    assert pixels.shape == (600, 700)  # the whole frame, not one tile
    np.testing.assert_array_equal(pixels, np.clip(DATA[1].astype(int) - 20_000, 0, 255))

    tiff = client.get(f"{base}/1/image.tiff")
    assert tiff.status_code == 200 and tiff.headers["content-type"] == "image/tiff"
    assert tiff.headers["content-disposition"] == 'attachment; filename="scan_1.tif"'
    raw = tifffile.imread(io.BytesIO(tiff.content))
    assert raw.dtype == np.uint16  # raw values kept, no contrast
    np.testing.assert_array_equal(raw, DATA[1])

    assert client.get(f"{base}/1/image.gif").status_code == 422  # only png or tiff
    assert client.get(f"{base}/9/image.png").status_code == 400  # frame out of range


def test_value_range_job_reports_progress(client: TestClient, root: Path) -> None:
    info = client.post("/api/datasets", json={"path": str(root / "scan.h5"), "dataset": "images"}).json()
    with client.websocket_connect("/api/events") as ws:
        job = client.post("/api/jobs/value-range", json={"dataset_id": info["id"]}).json()
        states = []
        while not states or states[-1]["state"] not in FINISHED:
            states.append(ws.receive_json()["job"])
    assert states[-1]["state"] == "done" and states[-1]["id"] == job["id"]
    assert states[-1]["result"] == {"min": 0, "max": 49_999}
    assert states[-1]["current"] == states[-1]["total"] == 3


def test_job_cancels_without_blocking_requests(client: TestClient) -> None:
    started = threading.Event()

    def slow(progress: ProgressCallback, cancel: CancelToken) -> None:
        for i in track(range(1000), progress=progress, cancel=cancel):
            if i == 2:
                started.set()
            time.sleep(0.01)

    jobs = client.app.state.jobs  # type: ignore[attr-defined]
    with client.websocket_connect("/api/events") as ws:
        job = jobs.submit("slow", slow)
        assert started.wait(5)
        t = time.perf_counter()
        assert client.get("/api/info").status_code == 200
        assert time.perf_counter() - t < 1
        assert client.post(f"/api/jobs/{job['id']}/cancel").status_code == 200
        last = ws.receive_json()["job"]
        while last["state"] not in FINISHED:
            last = ws.receive_json()["job"]
    assert last["state"] == "cancelled" and 0 < last["current"] < 1000
    assert client.post("/api/jobs/nope/cancel").status_code == 404


def test_cache_computes_once_under_concurrency() -> None:
    cache = LRUCache(10_000)
    calls = []

    def compute() -> bytes:
        calls.append(1)
        time.sleep(0.05)
        return b"tile"

    threads = [threading.Thread(target=cache.get_or_compute, args=("k", compute)) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(calls) == 1


def test_colour_maps_and_sequences(client: TestClient, root: Path) -> None:
    assert "viridis" in client.get("/api/info").json()["colormaps"]
    info = client.post("/api/datasets", json={"path": str(root / "scan.h5"), "dataset": "dark"}).json()
    base = f"/api/datasets/{info['id']}/frames/-/tiles/0/0_0.png"
    grey = np.asarray(Image.open(io.BytesIO(client.get(base, params={"vmin": 0, "vmax": 255}).content)))
    rgb = np.asarray(
        Image.open(io.BytesIO(client.get(base, params={"vmin": 0, "vmax": 255, "cmap": "viridis"}).content))
    )
    assert grey.ndim == 2 and rgb.shape == grey.shape + (3,)
    np.testing.assert_array_equal(rgb, COLORMAPS["viridis"][grey])
    assert client.get(base, params={"cmap": "rainbow"}).status_code == 400

    for i in (1, 2, 10):
        Image.fromarray(DATA[0, :8, :8]).save(root / "sub" / f"scan_{i}.tif")
    Image.fromarray(DATA[0, :8, :8]).save(root / "sub" / "other.tif")
    listing = client.get("/api/files", params={"path": str(root / "sub")}).json()
    assert listing["sequences"] == [{"pattern": "scan_*.tif", "count": 3, "first": "scan_1.tif"}]
    opened = client.post("/api/datasets", json={"path": str(root / "sub"), "pattern": "scan_*.tif"}).json()
    assert opened["frame_shape"] == [3]


def test_serves_built_frontend(root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_module, "STATIC_DIR", tmp_path / "missing")  # frontend not built
    with TestClient(create_app(Settings(roots=(root,)))) as client:
        assert client.get("/", follow_redirects=False).headers["location"] == "/docs"
    static = tmp_path / "static"
    (static / "assets").mkdir(parents=True)
    (static / "index.html").write_text("<html>pd_xray</html>")
    (static / "assets" / "app.js").write_text("console.log(1)")
    monkeypatch.setattr(app_module, "STATIC_DIR", static)
    with TestClient(create_app(Settings(roots=(root,)))) as client:
        assert client.get("/").text == "<html>pd_xray</html>"
        assert client.get("/assets/app.js").status_code == 200
        assert client.get("/api/info").status_code == 200  # API routes still win
        assert client.get("/tomography").text == "<html>pd_xray</html>"  # UI pages, e.g. after a reload
        assert client.get("/assets/missing.js").status_code == 404
        assert client.get("/api/missing").status_code == 404


def test_preview_with_folder_and_file_references(client: TestClient, root: Path) -> None:
    ops = {op["name"]: op for op in client.get("/api/operations").json()}
    assert ops["flat_field"]["params"][0]["kind"] == "reference" and ops["median"]["params"][0]["minimum"] == 1
    image = np.full((6, 8), 50, np.uint16)
    (root / "dark").mkdir()
    for i, value in enumerate((9, 11)):  # mean 10
        Image.fromarray(np.full((6, 8), value, np.uint16)).save(root / "dark" / f"d{i}.tif")
    for name, value in (("f0.tif", 25), ("f1.tif", 35)):  # mean 30
        Image.fromarray(np.full((6, 8), value, np.uint16)).save(root / "sub" / name)
    Image.fromarray(image).save(root / "sub" / "image.tif")
    info = client.post("/api/datasets", json={"path": str(root / "sub" / "image.tif")}).json()
    steps = [
        {"op": "flat_field", "params": {"dark": str(root / "dark"), "flat": ["f0.tif", "f1.tif"]}},  # relative
        {"op": "crop", "params": {"width": 5}},
    ]
    url = f"/api/datasets/{info['id']}/frames/-/preview"
    result = client.post(url, json={"steps": steps, "client": "tab"}).json()
    assert (result["height"], result["width"]) == (6, 5)  # crop changes the size
    assert result["stats"]["min"] == result["stats"]["max"] == 2.0  # (50 - 10) / (30 - 10)
    assert [t["op"] for t in result["timings"]] == ["flat_field", "crop"]
    tile = client.get(
        f"/api/datasets/{info['id']}/frames/-/tiles/0/0_0.png",
        params={"pipeline": result["pipeline"], "vmin": 0, "vmax": 2},
    )
    assert np.asarray(Image.open(io.BytesIO(tile.content))).shape == (6, 5)
    stats = client.get(f"/api/datasets/{info['id']}/frames/-/stats", params={"pipeline": result["pipeline"]}).json()
    assert stats["max"] == 2.0

    bad = client.post(url, json={"steps": [{"op": "median", "params": {"size": 0}}], "client": "tab"})
    assert bad.status_code == 400 and "Step 1 (median)" in bad.json()["detail"]
    outside = client.post(url, json={"steps": [{"op": "flat_field", "params": {"dark": "/"}}], "client": "tab"})
    assert outside.status_code == 403
    expired = client.get(f"/api/datasets/{info['id']}/frames/-/stats", params={"pipeline": "nope"})
    assert expired.status_code == 404


def test_newer_preview_from_the_same_tab_cancels_the_older(client: TestClient, root: Path) -> None:
    store = client.app.state.store  # type: ignore[attr-defined]
    info = client.post("/api/datasets", json={"path": str(root / "scan.h5"), "dataset": "images"}).json()
    entry = store.get(info["id"])
    stop = CancelToken()
    stop.cancel()
    with pytest.raises(OperationCancelledError):
        store.preview(entry, (0,), [{"op": "invert"}], stop)
    # Over HTTP: the endpoint maps cancellation to 409.
    started, release = threading.Event(), threading.Event()
    original = store.preview

    def slow_preview(*args: Any) -> Any:
        started.set()
        release.wait(5)
        args[3].raise_if_cancelled()
        return original(*args)

    store.preview = slow_preview
    url = f"/api/datasets/{info['id']}/frames/0/preview"
    body = {"steps": [{"op": "invert"}], "client": "tab"}
    first: list[int] = []
    thread = threading.Thread(target=lambda: first.append(client.post(url, json=body).status_code))
    thread.start()
    assert started.wait(5)
    store.preview = original
    second = client.post(url, json=body)  # cancels the first one's token
    release.set()
    thread.join()
    assert first == [409] and second.status_code == 200


def test_histogram_and_display_tone_match_the_tone_step(client: TestClient, root: Path) -> None:
    info = client.post("/api/datasets", json={"path": str(root / "scan.h5"), "dataset": "images"}).json()
    base = f"/api/datasets/{info['id']}/frames/1"
    hist = client.get(f"{base}/histogram", params={"bins": 10}).json()
    assert (hist["low"], hist["high"]) == (DATA[1].min(), DATA[1].max()) and sum(hist["counts"]) == DATA[1].size
    window = client.get(f"{base}/histogram", params={"bins": 4, "low": 0, "high": 4}).json()
    counts = [int((DATA[1] == v).sum()) for v in range(5)]
    assert window["counts"] == [*counts[:3], counts[3] + counts[4]]  # bins of width 1; the last includes 4
    assert client.get(f"{base}/histogram", params={"bins": 1}).status_code == 400

    tone = {"exposure": 0.5, "contrast": 40, "shadows": 30, "curve": [[0, 0], [0.5, 0.4], [1, 1]]}
    params = {"vmin": 10_000, "vmax": 40_000}
    shown = client.get(f"{base}/tiles/0/0_0.png", params={**params, "tone": json.dumps(tone)})
    pixels = np.asarray(Image.open(io.BytesIO(shown.content))).astype(int)
    step = {"op": "tone", "params": {"black": 10_000, "white": 40_000, **tone}}
    preview = client.post(f"{base}/preview", json={"steps": [step], "client": "tab"}).json()
    stepped = client.get(f"{base}/tiles/0/0_0.png", params={**params, "pipeline": preview["pipeline"]})
    np.testing.assert_allclose(np.asarray(Image.open(io.BytesIO(stepped.content))), pixels, atol=1)  # same mapping
    plain = np.asarray(Image.open(io.BytesIO(client.get(f"{base}/tiles/0/0_0.png", params=params).content)))
    assert np.abs(plain.astype(int) - pixels).max() > 20  # the tone did change the tile
    default = client.get(f"{base}/tiles/0/0_0.png", params={**params, "tone": json.dumps({"contrast": 0})})
    assert default.content == client.get(f"{base}/tiles/0/0_0.png", params=params).content
    bad = client.get(f"{base}/tiles/0/0_0.png", params={**params, "tone": '{"gamma": 2}'})
    assert bad.status_code == 400 and "keys from" in bad.json()["detail"]

    curves = client.get("/api/tone-curve", params={"tone": json.dumps({"exposure": 1}), "points": 5}).json()
    np.testing.assert_allclose(curves["curve"], [0, 0.25, 0.5, 0.75, 1])  # the curve alone is the identity
    np.testing.assert_allclose(curves["response"], [0, 0.5, 1, 1, 1])


def test_connections_per_browser(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    moto = pytest.importorskip("moto")
    import boto3

    from pd_xray.server import connections as connections_module
    from pd_xray.storage import HostKeyError

    app = create_app(Settings(roots=(root,)))
    s3 = {"bucket": "lab", "region": "us-east-1", "endpoint_url": ""}
    keys = {"access_key": "testing", "secret_key": "testing"}
    with moto.mock_aws(), TestClient(app) as browser, TestClient(app) as other:
        client = boto3.client("s3", region_name="us-east-1", aws_access_key_id="x", aws_secret_access_key="x")
        client.create_bucket(Bucket="lab")
        client.put_object(Bucket="lab", Key="scans/b10.tif", Body=b"12")
        client.put_object(Bucket="lab", Key="scans/b9.tif", Body=b"1")
        client.put_object(Bucket="lab", Key="scans/sub/x", Body=b"")

        added = browser.post("/api/connections", json={"kind": "s3", "settings": s3, "credentials": keys}).json()
        assert added["url"] == added["name"] == "s3://lab/" and "credentials" not in added
        assert added["settings"] == {"bucket": "lab", "region": "us-east-1"}  # empty fields dropped
        listing = browser.get(f"/api/connections/{added['id']}/files", params={"path": "/scans/"}).json()
        assert [(e["name"], e["kind"], e["size"]) for e in listing["entries"]] == [
            ("sub", "dir", None),
            ("b9.tif", "file", 1),
            ("b10.tif", "file", 2),
        ]
        assert (listing["path"], listing["parent"], listing["connection"]) == ("scans", "", added["id"])

        assert [c["id"] for c in browser.get("/api/connections").json()] == [added["id"]]
        assert other.get("/api/connections").json() == []  # another browser sees nothing
        assert other.get(f"/api/connections/{added['id']}/files").status_code == 404
        missing = browser.get(f"/api/connections/{added['id']}/files", params={"path": "nope"})
        assert missing.status_code == 404
        browser.delete(f"/api/connections/{added['id']}")
        assert browser.get("/api/connections").json() == []

        bad = browser.post("/api/connections", json={"kind": "s3", "settings": s3, "credentials": {}})
        assert bad.status_code == 400 and "access key" in bad.json()["detail"]
        bad = browser.post("/api/connections", json={"kind": "s3", "settings": {"x": 1}, "credentials": keys})
        assert bad.status_code == 400 and "Unknown s3 fields: x" in bad.json()["detail"]
        bad = browser.post("/api/connections", json={"kind": "sftp", "settings": {"host": "h"}, "credentials": {}})
        assert bad.status_code == 400 and "password or a private key" in bad.json()["detail"]

        def untrusted(*args: Any) -> None:
            raise HostKeyError("Unknown host key", "SHA256:abc")

        monkeypatch.setattr(connections_module, "open_storage", untrusted)
        sftp = {"host": "nas", "username": "me"}
        response = browser.post(
            "/api/connections", json={"kind": "sftp", "settings": sftp, "credentials": {"password": "p"}}
        )
        assert response.status_code == 400 and response.json()["fingerprint"] == "SHA256:abc"


def test_copy_job(root: Path) -> None:
    moto = pytest.importorskip("moto")
    import boto3

    keys = {"access_key": "testing", "secret_key": "testing"}
    with moto.mock_aws(), TestClient(create_app(Settings(roots=(root,)))) as client:
        s3 = boto3.client("s3", region_name="us-east-1", aws_access_key_id="x", aws_secret_access_key="x")
        s3.create_bucket(Bucket="lab")
        s3.put_object(Bucket="lab", Key="scans/a.bin", Body=b"a" * 1000)
        s3.put_object(Bucket="lab", Key="scans/sub/b.bin", Body=b"b")
        body = {"kind": "s3", "settings": {"bucket": "lab", "region": "us-east-1"}, "credentials": keys}
        connection = client.post("/api/connections", json=body).json()["id"]
        bucket = {"connection": connection, "path": "scans"}

        def copy(source: dict[str, Any], destination: dict[str, Any], **options: Any) -> dict[str, Any]:
            job = client.post("/api/jobs/copy", json={"source": source, "destination": destination, **options})
            assert job.status_code == 200, job.json()
            assert job.json()["unit"] == "bytes"
            for _ in range(200):
                snapshot = client.get(f"/api/jobs/{job.json()['id']}").json()
                if snapshot["state"] in FINISHED:
                    return snapshot  # type: ignore[no-any-return]
                time.sleep(0.02)
            raise AssertionError("job didn't finish")

        sub = {"path": str(root / "sub")}
        done = copy(bucket, sub)  # download
        assert done["state"] == "done" and done["result"]["copied"] == 2 and done["result"]["checksummed"] == 2
        assert done["result"]["destination"] == str(root / "sub" / "scans")
        assert (root / "sub" / "scans" / "a.bin").read_bytes() == b"a" * 1000
        assert (root / "sub" / "scans" / "sub" / "b.bin").read_bytes() == b"b"
        assert copy(bucket, sub)["result"]["skipped"] == 2
        (root / "sub" / "scans" / "a.bin").write_bytes(b"x")
        failed = copy(bucket, sub)
        assert failed["state"] == "failed" and "overwrite" in failed["error"]
        assert copy(bucket, sub, overwrite=True)["result"]["copied"] == 1

        (root / "sub" / "new.bin").write_bytes(b"new")
        done = copy({"path": str(root / "sub" / "new.bin")}, bucket)  # upload
        assert done["state"] == "done" and done["result"]["copied"] == 1
        assert s3.get_object(Bucket="lab", Key="scans/new.bin")["Body"].read() == b"new"
        assert copy({"path": str(root / "sub" / "scans")}, {"connection": connection, "path": ""})["result"] == {
            "copied": 0,  # the downloaded files carry the objects' dates, so they are the same
            "skipped": 2,
            "bytes_copied": 0,
            "checksummed": 0,
            "destination": "s3://lab/: /scans",
        }

        request = {"source": bucket, "destination": {"path": "/tmp"}}
        assert client.post("/api/jobs/copy", json=request).status_code == 403
        request = {"source": bucket, "destination": {"connection": connection, "path": "scans/a.bin"}}
        response = client.post("/api/jobs/copy", json=request)
        assert response.status_code == 400 and "Not a folder" in response.json()["detail"]


def run_and_wait(client: TestClient, body: dict[str, Any], cancel_at: int | None = None) -> dict[str, Any]:
    with client.websocket_connect("/api/events") as ws:
        response = client.post("/api/jobs/run", json=body)
        assert response.status_code == 200, response.text
        job = response.json()
        while job["state"] not in FINISHED:
            update = ws.receive_json()["job"]
            job = update if update["id"] == job["id"] else job  # the socket also replays earlier jobs
            if cancel_at is not None and job["current"] >= cancel_at:
                client.post(f"/api/jobs/{job['id']}/cancel")
    return job


def test_pipeline_files_and_run_job(client: TestClient, root: Path) -> None:
    from pd_xray.io import convert, map_frames, open_dataset, reference_frames
    from pd_xray.processing import Pipeline, average_frames

    Image.fromarray(np.full((600, 700), 1000, np.uint16)).save(root / "sub" / "dark.tif")
    info = client.post("/api/datasets", json={"path": str(root / "scan.h5"), "dataset": "images"}).json()
    steps = [
        {"op": "flat_field", "params": {"dark": str(root / "sub" / "dark.tif"), "flat": None}},
        {"op": "crop", "params": {"top": 10, "height": 500}},
        {"op": "median", "params": {"size": 3}, "enabled": False},
    ]

    # Save and load: references inside the dataset's folder are stored relative (D10).
    saved = client.post("/api/pipelines", json={"path": str(root / "p.yaml"), "steps": steps, "dataset_id": info["id"]})
    assert saved.status_code == 200
    assert "dark: sub/dark.tif" in (root / "p.yaml").read_text()
    again = client.post("/api/pipelines", json={"path": str(root / "p.yaml"), "steps": steps})
    assert again.status_code == 409
    loaded = client.get("/api/pipelines", params={"path": str(root / "p.yaml")}).json()
    assert loaded["steps"][0]["params"]["dark"] == "sub/dark.tif" and loaded["steps"][2]["enabled"] is False
    assert client.post("/api/pipelines", json={"path": str(root / "p.txt"), "steps": steps}).status_code == 400

    # Run with the loaded (relative) steps; the job writes the output and its pipeline file.
    body = {"dataset_id": info["id"], "steps": loaded["steps"], "destination": str(root / "out" / "x.tif")}
    assert client.post("/api/jobs/run", json=body).status_code == 400  # no such folder
    body["destination"] = str(root / "sub" / "out.tif")
    job = run_and_wait(client, body)
    assert job["state"] == "done", job["error"]
    assert job["result"]["frames"] == 3 and job["current"] == job["total"] == 3
    expected = DATA[:, 10:510].astype(np.float32) - 1000  # no flat: frame - dark
    with open_dataset(root / "sub" / "out.tif") as out:
        assert out.dtype == np.float32
        np.testing.assert_allclose(out[...], expected, rtol=1e-6)
        assert out.metadata["pd_xray_run"]["source"] == str(root / "scan.h5")

    # The pipeline file next to the output reproduces it from plain Python.
    pipeline = Pipeline.load(root / "sub" / "out.tif.pipeline.yaml")
    with open_dataset(root / "scan.h5", dataset="images") as ds:
        resolved = pipeline.resolve(lambda ref: average_frames(reference_frames(ref, base=root)))
        convert(map_frames(ds, resolved, workers=2), root / "again.tif")
    with open_dataset(root / "again.tif") as a, open_dataset(root / "sub" / "out.tif") as b:
        np.testing.assert_array_equal(a[...], b[...])

    # Existing output: refused unless overwrite. Integer output scales from the value range.
    assert client.post("/api/jobs/run", json=body).status_code == 409
    scaled = {**body, "dtype": "uint8", "value_range": [0, 10_000], "frames": [1, None, None], "overwrite": True}
    job = run_and_wait(client, scaled)
    assert job["state"] == "done", job["error"]
    with open_dataset(root / "sub" / "out.tif") as out:
        assert (out.dtype, out.shape) == (np.uint8, (2, 500, 700))
        scaled_values = expected[1:].astype(np.float64) / (10_000 / 255)  # as convert computes it
        np.testing.assert_array_equal(out[...], np.rint(np.clip(scaled_values, 0, 255)))
    bad = client.post("/api/jobs/run", json={**body, "destination": str(root / "o.png"), "dtype": "float32"})
    assert bad.status_code == 400 and "can't store" in bad.json()["detail"]

    # A cancelled run leaves no output (D8).
    slow = [{"op": "median", "params": {"size": 25}}]
    many = np.zeros((40, 600, 700), np.uint16)
    with h5py.File(root / "many.h5", "w") as f:
        f["images"] = many
    info = client.post("/api/datasets", json={"path": str(root / "many.h5")}).json()
    job = run_and_wait(client, {"dataset_id": info["id"], "steps": slow, "destination": str(root / "c.h5")}, 2)
    assert job["state"] == "cancelled"
    assert not [p.name for p in root.iterdir() if p.name.startswith(("c.h5", ".c.h5"))]


def test_remote_datasets_on_a_connection(
    client: TestClient, root: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    import yaml

    from pd_xray.io import convert, map_frames, open_dataset, open_sequence, reference_frames
    from pd_xray.processing import Pipeline, average_frames
    from pd_xray.server.connections import BROWSER_COOKIE, Connection
    from pd_xray.storage import LocalStorage

    remote = tmp_path_factory.mktemp("nas")  # outside the allowed folders: only reachable through the connection
    (remote / "scan" / "dar").mkdir(parents=True)
    with h5py.File(remote / "scan" / "a.h5", "w") as f:
        f["images"] = DATA
    for i in range(3):
        Image.fromarray(DATA[i]).save(remote / "scan" / f"img_{i}.tif")
    Image.fromarray(np.full((600, 700), 7, np.uint16)).save(remote / "scan" / "dar" / "d.tif")
    client.get("/api/info")
    storage = LocalStorage(remote)
    nas = Connection("c1", "sftp", "NAS", {}, storage)
    client.app.state.connections._connections[client.cookies[BROWSER_COOKIE]] = {"c1": nas}  # type: ignore[attr-defined]

    listing = client.get("/api/connections/c1/files", params={"path": "scan"}).json()
    assert [e["name"] for e in listing["entries"] if e["openable"]] == ["a.h5", "img_0.tif", "img_1.tif", "img_2.tif"]
    assert listing["sequences"][0]["pattern"] == "img_*.tif"
    inspected = client.get("/api/inspect", params={"path": "scan/a.h5", "connection": "c1"}).json()
    assert [d["name"] for d in inspected["datasets"]] == ["images"]
    (remote / "scan" / "log.txt").write_text("hello")
    assert client.get("/api/text", params={"path": "scan/log.txt", "connection": "c1"}).json()["text"] == "hello"
    tree = client.get("/api/hdf5/tree", params={"path": "scan/a.h5", "connection": "c1"}).json()
    assert [n["name"] for n in tree["nodes"]] == ["/", "/images"]
    assert client.get("/api/inspect", params={"path": "scan/a.h5"}).status_code == 403  # not a server path

    info = client.post("/api/datasets", json={"path": "scan/a.h5", "connection": "c1"}).json()
    assert info["path"] == "/scan/a.h5" and info["options"] == {"connection": "c1"}
    assert info["location"] == f"{storage.url}/scan/a.h5"
    stats = client.get(f"/api/datasets/{info['id']}/frames/2/stats").json()
    assert stats["max"] == DATA[2].max()
    seq = client.post("/api/datasets", json={"path": "scan", "pattern": "img_*.tif", "connection": "c1"}).json()
    assert seq["shape"] == [3, 600, 700]

    # References on the same connection, picked as absolute paths ("/…"), saved relative to the dataset's folder.
    steps = [{"op": "flat_field", "params": {"dark": "/scan/dar", "flat": None}}]
    url = f"/api/datasets/{seq['id']}/frames/1/preview"
    assert client.post(url, json={"steps": steps, "client": "t"}).json()["stats"]["min"] == DATA[1].min() - 7
    saved = client.post("/api/pipelines", json={"path": str(root / "p.yaml"), "steps": steps, "dataset_id": seq["id"]})
    assert saved.status_code == 200 and "dark: dar" in (root / "p.yaml").read_text()
    loaded = client.get("/api/pipelines", params={"path": str(root / "p.yaml")}).json()["steps"]
    body = {"dataset_id": seq["id"], "steps": loaded, "destination": str(root / "out.tif")}
    job = run_and_wait(client, body)
    assert job["state"] == "done", job["error"]
    record = (root / "out.tif.pipeline.yaml").read_text()
    assert f"storage: {storage.url}" in record and "source: /scan" in record and "connection" not in record

    # Reproduce from Python with storage=.
    run = yaml.safe_load(record)["run"]
    with open_sequence(run["source"], run["pattern"], storage=storage) as ds:
        resolved = Pipeline.load(root / "out.tif.pipeline.yaml").resolve(
            lambda ref: average_frames(reference_frames(ref, run["source"], storage))
        )
        convert(map_frames(ds, resolved), root / "again.tif")
    with open_dataset(root / "out.tif") as a, open_dataset(root / "again.tif") as b:
        np.testing.assert_array_equal(a[...], b[...])

    # Disconnecting closes the datasets read through it.
    assert client.delete("/api/connections/c1").status_code == 204
    assert client.get(f"/api/datasets/{info['id']}").status_code == 404
    gone = client.post("/api/datasets", json={"path": "scan/a.h5", "connection": "c1"})
    assert gone.status_code == 404 and "connection" in gone.json()["detail"]


def test_tomography_series(client: TestClient, root: Path) -> None:
    keys = np.array([2, 1, 0, 0, 0])  # dark, flat, 3 projections
    for t in range(2):
        with h5py.File(root / f"t{t}.h5", "w") as f:
            f["entry/instrument/detector/data"] = (
                np.arange(5, dtype=np.uint16)[:, None, None] + 10 * t + np.zeros((1, 6, 8), np.uint16)
            )
            f["entry/instrument/detector/image_key"] = keys
            f["entry/sample/rotation_angle"] = np.array([0.0, 0.0, 0.0, 60.0, 120.0])
    with h5py.File(root / "other.h5", "w") as f:
        f["proj"] = np.ones((3, 6, 8), np.uint16)
    detected = client.get("/api/tomo/layout", params={"path": str(root / "t0.h5")}).json()["layout"]
    assert detected["kind"] == "nxtomo"
    assert client.get("/api/tomo/layout", params={"path": str(root / "other.h5")}).json() == {"layout": None}

    info = client.post("/api/tomo", json={"files": [str(root / "t0.h5"), str(root / "t1.h5")]}).json()
    assert info["axes"] == ["time", "angle", "y", "x"] and info["frame_shape"] == [2, 3]
    stats = client.get(f"/api/datasets/{info['id']}/frames/1,2/stats").json()
    assert stats["min"] == stats["max"] == 14
    scan = client.get(f"/api/datasets/{info['id']}/tomo/1").json()
    assert (scan["projections"], scan["darks"], scan["flats"]) == (3, 1, 1)
    assert scan["angles"] == [0.0, 60.0, 120.0] and scan["name"] == "t1.h5"

    with h5py.File(root / "angles.h5", "w") as f:
        f["rot/theta"] = np.array([1.0, 2.0, 3.0])
    layout = {**detected, "angles": "rot/theta", "angles_file": str(root / "angles.h5")}
    info = client.post("/api/tomo", json={"files": [str(root / "t0.h5"), str(root / "t1.h5")], "layout": layout}).json()
    assert client.get(f"/api/datasets/{info['id']}/tomo/1").json()["angles"] == [1.0, 2.0, 3.0]
    assert info["options"]["tomo"]["layout"]["angles_file"] == str(root / "angles.h5")
    outside = {**layout, "angles_file": "/etc/hosts"}
    assert client.post("/api/tomo", json={"files": [str(root / "t0.h5")], "layout": outside}).status_code == 403

    custom = {"files": [str(root / "other.h5")], "layout": {"data": "proj"}}
    assert client.post("/api/tomo", json=custom).json()["frame_shape"] == [1, 3]
    response = client.post("/api/tomo", json={"files": [str(root / "other.h5")]})
    assert response.status_code == 400 and "no known tomography layout" in response.json()["detail"]
    assert client.post("/api/tomo", json={"files": [str(root / "nope.h5")]}).status_code == 404
    with h5py.File(root / "nan.h5", "w") as f:
        f["v"] = np.array([np.nan, 1.0])
    tree = client.get("/api/hdf5/tree", params={"path": str(root / "t0.h5")}).json()
    nodes = {n["name"]: n for n in tree["nodes"]}
    assert nodes["/entry/instrument/detector/data"]["shape"] == [5, 6, 8]
    assert nodes["/entry/instrument/detector/image_key"]["value"] == [2, 1, 0, 0, 0]
    nan = client.get("/api/hdf5/tree", params={"path": str(root / "nan.h5")}).json()
    assert nan["nodes"][1]["value"] == [None, 1.0]


def test_text_files(client: TestClient, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (root / "notes.md").write_text("# Scan\nµ = 1", encoding="utf-8")
    (root / "big.txt").write_bytes(b"a" * (5 * 1024**2 + 10))
    (root / "bin.json").write_bytes(b"{\0}")
    (root / "image.tif").write_bytes(b"II*\0")
    (root / "run.log").write_text("started")
    (root / "angles.csv").write_text("angle,time\n0.0,0.1\n")
    for name, expected in (("run.log", "started"), ("angles.csv", "angle,time\n0.0,0.1\n")):
        assert client.get("/api/text", params={"path": str(root / name)}).json()["text"] == expected
    text = client.get("/api/text", params={"path": str(root / "notes.md")}).json()
    assert (text["text"], text["truncated"]) == ("# Scan\nµ = 1", False)
    big = client.get("/api/text", params={"path": str(root / "big.txt")}).json()
    assert big["truncated"] and len(big["text"]) == 5 * 1024**2
    assert "binary" in client.get("/api/text", params={"path": str(root / "bin.json")}).json()["detail"]
    assert client.get("/api/text", params={"path": str(root / "image.tif")}).status_code == 400
    assert client.get("/api/text", params={"path": str(root / "none.txt")}).status_code == 404


def test_tomograms_across_files(client: TestClient, root: Path) -> None:
    for i in range(3):  # projection k of file i holds 10 i + k; 15 projections in all
        with h5py.File(root / f"exp_prj{i}.h5", "w") as f:
            f["exchange/data"] = np.arange(5, dtype=np.uint16)[:, None, None] + 10 * i + np.zeros((1, 2, 3), np.uint16)
    files = [str(root / f"exp_prj{i}.h5") for i in range(3)]
    count = client.post("/api/tomo/count", json={"files": files}).json()
    assert (count["counts"], count["frame_shape"], count["layout"]["kind"]) == ([5, 5, 5], [2, 3], "data_exchange")
    body = {"files": files, "projections_per_tomogram": 4, "tomograms": [2, 1], "counts": count["counts"]}
    info = client.post("/api/tomo", json=body).json()
    assert info["frame_shape"] == [2, 4] and info["options"]["tomo"]["n_tomograms"] == 3
    stats = client.get(f"/api/datasets/{info['id']}/frames/1,1/stats").json()  # tomogram 1, projection 1: index 5
    assert stats["min"] == 10
    scan = client.get(f"/api/datasets/{info['id']}/tomo/1").json()
    assert scan["tomogram"] == 1 and [(p["file"], p["start"], p["stop"]) for p in scan["parts"]] == [
        ("exp_prj0.h5", 4, 5),
        ("exp_prj1.h5", 0, 3),
    ]
    wrong = client.post("/api/tomo", json={**body, "n_tomograms": 4})
    assert wrong.status_code == 400 and "need 16 projections" in wrong.json()["detail"]


def wait_for_job(client: TestClient, job: dict[str, Any]) -> dict[str, Any]:
    for _ in range(500):
        job = client.get(f"/api/jobs/{job['id']}").json()
        if job["state"] in ("done", "failed", "cancelled"):
            return job
        time.sleep(0.01)
    raise AssertionError("job did not finish")


def test_tomography_flat_dark_correction(client: TestClient, root: Path) -> None:
    with h5py.File(root / "prj0.h5", "w") as f:  # projections 0 … 3 hold 65, 120, 175, 230
        f["exchange/data"] = (10 + 55 * np.arange(1, 5, dtype=np.uint16))[:, None, None] + np.zeros(
            (1, 2, 3), np.uint16
        )
    with h5py.File(root / "dark.h5", "w") as f:
        f["scan/frames"] = np.full((3, 2, 3), 10, np.uint16)
    for name, value in (("flat_before.h5", 100), ("flat_after.h5", 120)):  # averaged: 110
        with h5py.File(root / name, "w") as f:
            f["scan/frames"] = np.full((2, 2, 3), value, np.uint16)
    raw = client.post("/api/tomo", json={"files": [str(root / "prj0.h5")], "projections_per_tomogram": 4}).json()
    body = {
        "darks": {"files": [str(root / "dark.h5")], "dataset": "scan/frames"},
        "flats": {"files": [str(root / "flat_before.h5"), str(root / "flat_after.h5")], "dataset": "scan/frames"},
    }
    job = wait_for_job(client, client.post(f"/api/datasets/{raw['id']}/tomo/correction", json=body).json())
    corrected = job["result"]
    assert job["state"] == "done" and corrected["dtype"] == "float32"
    assert corrected["options"]["tomo_correction"]["source"] == raw["id"]
    stats = client.get(f"/api/datasets/{corrected['id']}/frames/0,1/stats").json()  # (120 - 10) / (110 - 10)
    assert stats["min"] == pytest.approx(1.1)
    job = client.post(f"/api/datasets/{raw['id']}/tomo/correction", json={**body, "output": "absorption"}).json()
    absorption = wait_for_job(client, job)["result"]
    stats = client.get(f"/api/datasets/{absorption['id']}/frames/0,0/stats").json()  # -ln(55 / 100)
    assert stats["min"] == pytest.approx(-np.log(0.55), rel=1e-5)
    with h5py.File(root / "small.h5", "w") as f:
        f["scan/frames"] = np.zeros((2, 4, 4), np.uint16)
    bad = {"flats": {"files": [str(root / "small.h5")], "dataset": "scan/frames"}}
    failed = wait_for_job(client, client.post(f"/api/datasets/{raw['id']}/tomo/correction", json=bad).json())
    assert failed["state"] == "failed" and "projections' size (2, 3)" in failed["error"]


def test_tomography_sinograms(client: TestClient, root: Path) -> None:
    for i in range(2):  # projection k of file i holds 10 i + k in row 0 and 100 + 10 i + k in row 1
        data = np.arange(3, dtype=np.uint16)[:, None, None] + 10 * i + np.array([0, 100], np.uint16)[None, :, None]
        with h5py.File(root / f"s_prj{i}.h5", "w") as f:
            f["exchange/data"] = data + np.zeros((1, 2, 4), np.uint16)
    with h5py.File(root / "flat.h5", "w") as f:
        f["frames"] = np.full((2, 2, 4), 200, np.uint16)
    files = [str(root / f"s_prj{i}.h5") for i in range(2)]
    raw = client.post("/api/tomo", json={"files": files, "projections_per_tomogram": 4}).json()  # 1 tomogram
    sino = client.post(f"/api/datasets/{raw['id']}/tomo/sinograms").json()
    assert sino["axes"] == ["time", "row", "y", "x"] and sino["frame_shape"] == [1, 2]
    assert (sino["height"], sino["width"], sino["dtype"]) == (4, 4, "uint16")  # image: 4 angles x 4 columns
    assert sino["options"]["tomo_sinograms"]["source"] == raw["id"]
    stats = client.get(f"/api/datasets/{sino['id']}/frames/0,1/stats").json()  # row 1: 100, 101, 102, 110
    assert (stats["min"], stats["max"]) == (100, 110)
    assert client.get(f"/api/datasets/{sino['id']}/frames/0,1/tiles/0/0_0.png").status_code == 200
    body = {"flats": {"files": [str(root / "flat.h5")], "dataset": "frames"}}
    corrected = wait_for_job(client, client.post(f"/api/datasets/{raw['id']}/tomo/correction", json=body).json())
    sino_c = client.post(f"/api/datasets/{corrected['result']['id']}/tomo/sinograms").json()
    assert sino_c["dtype"] == "float32"
    stats = client.get(f"/api/datasets/{sino_c['id']}/frames/0,1/stats").json()
    assert (stats["min"], stats["max"]) == (pytest.approx(0.5), pytest.approx(0.55))
    assert client.post(f"/api/datasets/{sino['id']}/tomo/sinograms").status_code == 400  # not a tomography scan


def test_volume_planes_and_cutaway(client: TestClient, root: Path) -> None:
    """Two reconstructed stores open as one series; planes read stored levels; 3D view; closing frees the series."""
    from pd_xray.io.omezarr import OmeZarrWriter

    z, y, x = np.meshgrid(np.arange(40), np.arange(600), np.arange(520), indexing="ij")
    ramp = (z * 1000 + y + x / 1000).astype(np.float32) / 100_000  # value tells the voxel: z, y, x
    for name, tomograms in (("a.zarr", [0, 2]), ("b.zarr", [1])):
        shape = (len(tomograms), *ramp.shape)
        with OmeZarrWriter(root / name, shape, 1.1, (0.0, 0.5), levels=2, attributes={"tomograms": tomograms}) as w:
            for t, number in enumerate(tomograms):
                w.write(t, ramp + number * 0.01)
                w.finish(t, {"centre_offset_px": 1.5})

    info = client.post("/api/volumes", json={"paths": [str(root / "b.zarr"), str(root / "a.zarr")]}).json()
    assert info["tomograms"] == [0, 1, 2] and info["shape"] == [3, 40, 600, 520] and info["levels"] == 3
    assert info["steps"][1]["store"].endswith("b.zarr") and info["steps"][1]["centre_offset_px"] == 1.5
    planes = info["planes"]
    assert [planes[p]["frame_shape"] for p in ("xy", "xz", "yz")] == [[3, 40], [3, 600], [3, 520]]
    assert [(planes[p]["height"], planes[p]["width"]) for p in ("xy", "xz", "yz")] == [
        (600, 520),
        (40, 520),
        (40, 600),
    ]
    assert planes["xz"]["metadata"]["image_axes"] == ["z", "x"]

    def tile(plane: str, frame: str, level: int, column: int, row: int) -> np.ndarray:
        url = f"/api/datasets/{planes[plane]['id']}/frames/{frame}/tiles/{level}/{column}_{row}.png"
        return np.asarray(Image.open(io.BytesIO(client.get(url, params={"vmin": 0, "vmax": 0.5}).content)))

    step = 0.5 / 65535
    expected = (ramp[:, 300, 256:512] + 0.02) / 0.5 * 255  # xz plane at y = 300 of tomogram 2, columns of tile 1
    np.testing.assert_allclose(tile("xz", "2,300", 0, 1, 0), np.round(expected), atol=1)
    xy = tile("xy", "1,10", 1, 0, 0)  # level 1: stored level, z 10 -> 5 (mean of z 10, 11)
    assert xy.shape == (256, 256)
    level1 = ramp[10:12, :512, :512].reshape(2, 256, 2, 256, 2).mean(axis=(0, 2, 4)) + 0.01
    np.testing.assert_allclose(xy, np.round(level1 / 0.5 * 255), atol=1 + step)
    stats = client.get(f"/api/datasets/{planes['yz']['id']}/frames/0,7/stats").json()
    assert 0 < stats["min"] < stats["max"] < 0.5

    cut = client.get(f"/api/volumes/{info['id']}/cutaway.png", params={"time": 2, "vmin": 0, "vmax": 0.5, "size": 200})
    image = np.asarray(Image.open(io.BytesIO(cut.content)))
    assert cut.status_code == 200 and image.shape == (200, 200, 3) and (image < 255).any() and (image == 255).any()
    bad = client.get(f"/api/volumes/{info['id']}/cutaway.png", params={"time": 3, "vmin": 0, "vmax": 0.5})
    assert bad.status_code == 400 and "out of range" in bad.json()["detail"]

    assert client.delete(f"/api/volumes/{info['id']}").status_code == 204
    assert client.get(f"/api/volumes/{info['id']}").status_code == 404
    assert client.get(f"/api/datasets/{planes['xy']['id']}").status_code == 404
    clash = client.post("/api/volumes", json={"paths": [str(root / "a.zarr"), str(root / "a.zarr")]})
    assert clash.status_code == 400 and "Tomogram 0 is in" in clash.json()["detail"]


def test_volume_labels(client: TestClient, root: Path) -> None:
    """Classes and slice masks saved into the stores (gzip both ways), reopened; magic wand region."""
    import gzip

    from pd_xray.io.omezarr import OmeZarrWriter, open_labels

    image = np.zeros((6, 30, 40), np.float32)
    image[:, 5:15, 10:30] = 0.3  # a bright block in every slice
    for name, tomograms in (("a.zarr", [0, 2]), ("b.zarr", [1])):
        with OmeZarrWriter(root / name, (len(tomograms), *image.shape), 1.1, (0.0, 0.5), levels=1, chunk=16,
                           attributes={"tomograms": tomograms}) as w:  # fmt: skip
            for t in range(len(tomograms)):
                w.write(t, image)
                w.finish(t)
    volume = client.post("/api/volumes", json={"paths": [str(root / "a.zarr"), str(root / "b.zarr")]}).json()
    base = f"/api/volumes/{volume['id']}/labels/manual"
    assert client.get(base).json() == {"name": "manual", "classes": [], "labelled": []}
    assert client.get(f"{base}/1/2").status_code == 204
    classes = [{"index": 1, "name": "Al", "colour": [0, 0, 255, 128], "locked": False},
               {"index": 2, "name": "IMC", "colour": [255, 0, 0, 128], "locked": True}]  # fmt: skip
    assert client.put(f"{base}/classes", json={"classes": classes}).json()["classes"] == classes

    region = client.get(f"/api/volumes/{volume['id']}/region",
                        params={"time": 1, "z": 2, "row": 8, "column": 12, "tolerance": 0.01})  # fmt: skip
    mask = np.frombuffer(region.content, np.uint8).reshape(30, 40) * 2  # the block, as IMC
    assert mask.sum() == 2 * 10 * 20 and mask[5:15, 10:30].all()

    saved = client.put(
        f"{base}/1/2", content=gzip.compress(mask.tobytes()), headers={"Content-Type": "application/gzip"}
    )
    assert saved.json()["labelled"] == [[1, 2]]
    np.testing.assert_array_equal(open_labels(root / "b.zarr").read_slice(0, 2), mask)  # tomogram 1 is in b.zarr
    back = client.get(f"{base}/1/2")
    assert back.headers["content-encoding"] == "gzip"
    np.testing.assert_array_equal(np.frombuffer(back.content, np.uint8).reshape(30, 40), mask)

    import tifffile  # save the mask as an image: raw class indices, PNG (8-bit grey) or TIFF (uint8)

    gz = {"content": gzip.compress(mask.tobytes()), "headers": {"Content-Type": "application/gzip"}}
    mask_png = client.post(f"/api/volumes/{volume['id']}/mask-image.png", **gz)
    assert mask_png.status_code == 200 and mask_png.headers["content-type"] == "image/png"
    np.testing.assert_array_equal(np.asarray(Image.open(io.BytesIO(mask_png.content))), mask)
    mask_tiff = client.post(f"/api/volumes/{volume['id']}/mask-image.tiff", **gz)
    assert mask_tiff.headers["content-type"] == "image/tiff"
    np.testing.assert_array_equal(tifffile.imread(io.BytesIO(mask_tiff.content)), mask)

    wrong = client.put(f"{base}/1/3", content=gzip.compress(mask.tobytes()[:-1]))
    assert wrong.status_code == 400 and "30 x 40" in wrong.json()["detail"]
    assert client.put(f"{base}/1/3", content=b"not gzip").status_code == 400
    unknown = client.put(f"{base}/1/3", content=gzip.compress((mask + 1).tobytes()))
    assert unknown.status_code == 400 and "no class" in unknown.json()["detail"]
    assert client.put(f"{base}/classes", json={"classes": classes[:1]}).status_code == 400  # IMC is in use
    client.put(f"{base}/classes", json={"classes": [*classes, {"index": 3, "name": "x", "colour": [1, 2, 3, 255]}]})
    removed = client.delete(f"{base}/classes/3").json()
    assert removed["changed"] == 0 and [c["index"] for c in removed["classes"]] == [1, 2]
    assert client.delete(f"{base}/classes/2", params={"replace_with": 9}).status_code == 400

    vid = volume["id"]
    thresholds = client.post(f"/api/volumes/{vid}/thresholds", json={"time": 1, "z": 2, "bands": 2}).json()[
        "thresholds"
    ]
    assert len(thresholds) == 1 and 0 < thresholds[0] < 0.3
    bands = client.post(f"/api/volumes/{vid}/bands", json={"time": 1, "z": 2, "thresholds": thresholds, "sigma": 1})
    bands_array = np.frombuffer(bands.content, np.uint8).reshape(30, 40)
    assert bands_array[10, 20] == 1 and bands_array[25, 5] == 0
    speck = mask.copy()
    speck[25, 35] = 1
    cleaned = client.post(f"/api/volumes/{vid}/clean", params={"operation": "remove_small", "size": 4},
                          content=gzip.compress(speck.tobytes()))  # fmt: skip
    np.testing.assert_array_equal(np.frombuffer(cleaned.content, np.uint8).reshape(30, 40), mask)
    bad = client.post(f"/api/volumes/{vid}/clean", params={"operation": "blur", "size": 4}, content=b"")
    assert bad.status_code == 422

    client.delete(f"/api/volumes/{volume['id']}")  # a new session sees what was saved
    again = client.post("/api/volumes", json={"paths": [str(root / "a.zarr"), str(root / "b.zarr")]}).json()
    base = f"/api/volumes/{again['id']}/labels/manual"
    assert client.get(base).json()["labelled"] == [[1, 2]]
    assert client.delete(f"{base}/1/2").json()["labelled"] == []
    assert client.get(f"{base}/1/2").status_code == 204


def test_volume_segment(client: TestClient, root: Path) -> None:
    """Train a classifier from scribbles and label the whole slice (gzip both ways)."""
    import gzip

    from pd_xray.io.omezarr import OmeZarrWriter

    image = np.zeros((6, 30, 40), np.float32)
    image[:, 5:15, 10:30] = 0.3  # a bright block in every slice
    with OmeZarrWriter(root / "s.zarr", (1, *image.shape), 1.1, (0.0, 0.5), levels=1, chunk=16,
                       attributes={"tomograms": [0]}) as w:  # fmt: skip
        w.write(0, image)
        w.finish(0)
    vid = client.post("/api/volumes", json={"paths": [str(root / "s.zarr")]}).json()["id"]

    scribbles = np.zeros((30, 40), np.uint8)
    scribbles[0:4, 0:4] = 1  # a few background pixels
    scribbles[8:12, 18:22] = 2  # a few block pixels
    out = client.post(
        f"/api/volumes/{vid}/segment",
        params={"time": 0, "z": 2},
        content=gzip.compress(scribbles.tobytes()),
        headers={"Content-Type": "application/gzip"},
    )
    assert out.status_code == 200 and out.headers["content-encoding"] == "gzip"
    prediction = np.frombuffer(out.content, np.uint8).reshape(30, 40)
    assert set(np.unique(prediction)) <= {1, 2}
    assert (prediction[5:15, 10:30] == 2).mean() > 0.9  # the block is the second class
    assert (prediction[20:30, 0:10] == 1).all()  # background is the first

    one_class = np.zeros((30, 40), np.uint8)
    one_class[0:4, 0:4] = 1
    bad = client.post(f"/api/volumes/{vid}/segment", params={"time": 0, "z": 2},
                      content=gzip.compress(one_class.tobytes()))  # fmt: skip
    assert bad.status_code == 400 and "two classes" in bad.json()["detail"]
