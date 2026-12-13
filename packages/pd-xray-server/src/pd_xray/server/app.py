"""FastAPI application: file browsing, datasets, frame tiles, background jobs and a WebSocket for job events.

Endpoints that touch files or pixels are plain `def` functions, which FastAPI runs in a thread pool, so slow reads never
block the event loop. Long work runs as jobs (see `jobs.py`).
"""

import asyncio
import contextlib
import json
import logging
import re
import threading
import zlib
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import asdict, replace
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from numpy.typing import NDArray
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from starlette.types import Scope

from pd_xray.core import CancelToken, OperationCancelledError, PdXrayError, Progress, ProgressCallback
from pd_xray.io import compute_value_range, read_text, supported_extensions
from pd_xray.io.omezarr import LabelClass
from pd_xray.processing import (
    OPERATIONS,
    CleanOperation,
    Pipeline,
    clean_labels,
    intensity_bands,
    otsu_thresholds,
    segment_from_labels,
    similar_region,
    tone_map,
)
from pd_xray.server import isolated
from pd_xray.server.colormaps import COLORMAPS
from pd_xray.server.connections import BROWSER_COOKIE, ConnectionStore, list_remote, new_browser_id
from pd_xray.server.datasets import DatasetStore, NotFoundError, jsonable
from pd_xray.server.isolated import run_isolated
from pd_xray.server.jobs import JobManager
from pd_xray.server.paths import AccessDeniedError, list_directory, resolve_path
from pd_xray.server.render import (
    DOWNLOAD_MEDIA,
    MEDIA_TYPES,
    DownloadFormat,
    ImageFormat,
    encode,
    encode_tiff,
    parse_tone,
)
from pd_xray.server.runs import PIPELINE_EXTENSIONS, check_run, run_pipeline, save_pipeline
from pd_xray.server.settings import Settings
from pd_xray.storage import HostKeyError, LocalStorage, Storage, copy, join_path, normalise_path
from pd_xray.tomo import OUTPUTS, Output, TomoLayout, TomoSeries
from pd_xray.tomo.labels import SeriesLabels

logger = logging.getLogger(__name__)

_HDF5_EXTENSIONS = (".h5", ".hdf5", ".hdf", ".nxs")
_TEXT_EXTENSIONS = (".txt", ".log", ".csv", ".json", ".md", ".markdown")  # shown on the File contents page
_TEXT_LIMIT = 5 * 1024**2  # bytes of a text file sent to the UI
STATIC_DIR = Path(__file__).parent / "static"
"""Built frontend (`npm run build` in `frontend/` writes here)."""


class FrontendFiles(StaticFiles):
    """The built UI. Unknown page paths (no file extension, outside /api, e.g. /tomography) get index.html, so the
    UI's router shows that page, also after a reload or from a bookmark. Missing assets and API paths stay 404."""

    async def get_response(self, path: str, scope: Scope) -> Response:
        try:
            return await super().get_response(path, scope)
        except HTTPException as error:
            page = error.status_code == 404 and path.split("/")[0] != "api" and "." not in PurePosixPath(path).name
            if not page:
                raise
            return await super().get_response("index.html", scope)


class OpenRequest(BaseModel):
    """Body of POST /api/datasets. `dataset` is for HDF5 files, `pattern` for folders (file sequences). With
    `connection`, `path` is on that connection (from its root) and is read lazily from there."""

    path: str
    connection: str | None = None
    dataset: str | None = None
    pattern: str | None = None
    axes: list[str] | None = None


class VolumeOpenRequest(BaseModel):
    """Body of POST /api/volumes: reconstructed stores (.zarr folders), shown as one series ordered by tomogram
    number. With `connection`, the paths are on that connection (from its root)."""

    paths: list[str]
    connection: str | None = None


class LabelClassModel(BaseModel):
    """One segmentation class (see `pd_xray.io.omezarr.LabelClass`); `colour` is (red, green, blue, alpha)."""

    index: int
    name: str
    colour: list[int]
    locked: bool = False


class LabelClassesRequest(BaseModel):
    """Body of PUT …/labels/{name}/classes: every class of the label set, in order."""

    classes: list[LabelClassModel]


def _labels_info(labels: SeriesLabels) -> dict[str, Any]:
    return {
        "name": labels.name,
        "classes": [{**asdict(c), "colour": list(c.colour)} for c in labels.classes],
        "labelled": [list(s) for s in labels.labelled],
    }


class SliceRequest(BaseModel):
    """An xy slice of an open volume (series time step, z) and the blur used for pre-annotation (pixels)."""

    time: int
    z: int
    sigma: float = 0.0


class ThresholdsRequest(SliceRequest):
    """Body of POST …/thresholds: Otsu thresholds for `bands` intensity bands."""

    bands: int = 2


class BandsRequest(SliceRequest):
    """Body of POST …/bands: each pixel's band for these increasing thresholds."""

    thresholds: list[float]


def _gunzip_mask(body: bytes, height: int, width: int) -> NDArray[np.uint8]:
    """A (height, width) uint8 mask from gzip-compressed row-major bytes (never decompresses more than one mask)."""
    try:
        unzip = zlib.decompressobj(16 + zlib.MAX_WBITS)
        raw = unzip.decompress(body, height * width + 1)
    except zlib.error:
        raise PdXrayError("The mask isn't valid gzip data.") from None
    if len(raw) != height * width or unzip.unconsumed_tail or not unzip.eof:
        raise PdXrayError(f"The mask must be {height} x {width} bytes, gzip-compressed.")
    return np.frombuffer(raw, np.uint8).reshape(height, width)


def _download_headers(name: str, frame: str, fmt: DownloadFormat) -> dict[str, str]:
    """Content-Disposition for a "save the slice" download, so a direct link saves a sensibly named file."""
    stem = re.sub(r"[^\w.-]+", "_", f"{Path(name).stem}_{frame}").strip("_") or "slice"
    return {"Content-Disposition": f'attachment; filename="{stem}.{"tif" if fmt == "tiff" else fmt}"'}


def _gzip_response(data: NDArray[np.uint8]) -> Response:
    """Raw uint8 bytes, gzip-compressed on the way (masks shrink to a few KB; the browser decompresses)."""
    compressor = zlib.compressobj(1, zlib.DEFLATED, 16 + zlib.MAX_WBITS)
    body = compressor.compress(np.ascontiguousarray(data).tobytes()) + compressor.flush()
    headers = {"Content-Encoding": "gzip", "Cache-Control": "no-store"}
    return Response(body, media_type="application/octet-stream", headers=headers)


class TomoLayoutModel(BaseModel):
    """Where a tomography scan's parts are inside its HDF5 files (see `pd_xray.tomo.TomoLayout`)."""

    data: str
    image_key: str | None = None
    darks: str | None = None
    flats: str | None = None
    angles: str | None = None
    kind: str = "custom"
    angles_file: str | None = None  # angles read from this file (same place as `files`), e.g. one for all time steps


class TomoFilesRequest(BaseModel):
    """Body of POST /api/tomo/count: HDF5 files in sequence order. `layout` None: detected in the first file."""

    files: list[str]
    connection: str | None = None
    layout: TomoLayoutModel | None = None


class TomoOpenRequest(TomoFilesRequest):
    """Body of POST /api/tomo: the files' projections, in order, form one sequence cut into tomograms of
    `projections_per_tomogram` (see `pd_xray.tomo.open_tomo_series`; None: one file per tomogram). `tomograms`:
    the ones to open (None: all). `counts`: projections per file from /api/tomo/count (None: counted now)."""

    projections_per_tomogram: int | None = None
    n_tomograms: int | None = None
    tomograms: list[int] | None = None
    counts: list[int] | None = None


class TomoReferenceModel(BaseModel):
    """Dark or flat frames: every frame of `dataset` (3D) in each file (on the scans' connection, if any)."""

    files: list[str]
    dataset: str


class TomoCorrectionRequest(BaseModel):
    """Body of POST …/tomo/correction: averaged darks (optional) and flats, and the output (transmission or
    absorption, see `pd_xray.tomo.flat_field_correct`)."""

    darks: TomoReferenceModel | None = None
    flats: TomoReferenceModel
    output: str = "transmission"


class PreviewRequest(BaseModel):
    """Body of POST …/preview. `steps` as in a pipeline file; `client` identifies one browser tab, so a new preview
    from the same tab cancels its previous one."""

    steps: list[dict[str, Any]]
    client: str


class ConnectionRequest(BaseModel):
    """Body of POST /api/connections. `settings` (host, bucket, …) are returned by GET; `credentials` never are."""

    kind: str
    name: str = ""
    settings: dict[str, Any]
    credentials: dict[str, str]


class Location(BaseModel):
    """A file or folder on a connection, or on the server (`connection` None: an absolute path inside the roots)."""

    connection: str | None = None
    path: str


class CopyRequest(BaseModel):
    """Body of POST /api/jobs/copy: copy the file or folder `source` into the folder `destination`, keeping its name."""

    source: Location
    destination: Location
    overwrite: bool = False
    verify: bool = False


class SavePipelineRequest(BaseModel):
    """Body of POST /api/pipelines. With `dataset_id`, references inside the dataset's folder are saved relative."""

    path: str
    steps: list[dict[str, Any]]
    dataset_id: str | None = None
    overwrite: bool = False


class RunRequest(BaseModel):
    """Body of POST /api/jobs/run. `frames` is (start, stop, step) along the first axis, as a Python slice."""

    dataset_id: str
    steps: list[dict[str, Any]]
    destination: str
    dtype: str = "float32"
    value_range: tuple[float, float] | None = None
    frames: tuple[int | None, int | None, int | None] | None = None
    overwrite: bool = False


class ValueRangeRequest(BaseModel):
    """Body of POST /api/jobs/value-range."""

    dataset_id: str


def create_app(settings: Settings) -> FastAPI:
    """Build the app. All state (open datasets, cache, jobs) lives in the returned app, not in globals."""
    store = DatasetStore(settings.cache_bytes, settings.tile_size, settings.roots)
    isolated.preload()
    jobs = JobManager(settings.job_workers)
    connections = ConnectionStore()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        yield
        jobs.shutdown()
        store.close_all()
        connections.close_all()

    app = FastAPI(title="pd_xray", lifespan=lifespan)
    app.state.settings, app.state.store, app.state.jobs = settings, store, jobs
    app.state.connections = connections

    @app.middleware("http")
    async def browser_id(request: Request, call_next: Any) -> Response:
        """Gives each browser a random id cookie, which keeps its connections apart from other browsers'."""
        browser = request.cookies.get(BROWSER_COOKIE)
        new = not browser
        request.state.browser = new_browser_id() if new else browser
        response: Response = await call_next(request)
        if new:
            response.set_cookie(
                BROWSER_COOKIE, request.state.browser, max_age=365 * 86400, httponly=True, samesite="strict"
            )
        return response

    def error(status: int) -> Any:
        async def handler(request: Request, exc: Exception) -> JSONResponse:
            return JSONResponse({"detail": str(exc), "error": type(exc).__name__}, status_code=status)

        return handler

    app.add_exception_handler(PdXrayError, error(400))
    app.add_exception_handler(PermissionError, error(403))
    app.add_exception_handler(IsADirectoryError, error(400))

    @app.exception_handler(HostKeyError)
    async def host_key_error(request: Request, exc: HostKeyError) -> JSONResponse:
        detail = {"detail": str(exc), "error": "HostKeyError", "fingerprint": exc.fingerprint}
        return JSONResponse(detail, status_code=400)

    app.add_exception_handler(AccessDeniedError, error(403))
    app.add_exception_handler(NotFoundError, error(404))
    app.add_exception_handler(FileNotFoundError, error(404))
    app.add_exception_handler(NotADirectoryError, error(400))
    app.add_exception_handler(OperationCancelledError, error(409))
    app.add_exception_handler(FileExistsError, error(409))
    previews: dict[str, CancelToken] = {}  # running preview per browser tab
    previews_lock = threading.Lock()

    @app.get("/api/info")
    def info() -> dict[str, Any]:
        """Server configuration the UI needs."""
        return {
            "roots": [str(root) for root in settings.roots],
            "tile_size": settings.tile_size,
            "formats": list(MEDIA_TYPES),
            "colormaps": list(COLORMAPS),
            "extensions": supported_extensions(),
        }

    @app.get("/api/files")
    def files(path: str | None = None, show_hidden: bool = False) -> dict[str, Any]:
        """Folder listing. Without `path`, lists the root folders."""
        if path is None:
            entries = [{"name": str(root), "path": str(root), "kind": "dir", "size": None} for root in settings.roots]
            return {"path": None, "parent": None, "entries": entries}
        return list_directory(resolve_path(path, settings.roots), settings.roots, show_hidden)

    @app.get("/api/connections")
    def list_connections(request: Request) -> list[dict[str, Any]]:
        """This browser's remote connections."""
        return [c.info() for c in connections.list(request.state.browser)]

    @app.post("/api/connections")
    def add_connection(request: Request, body: ConnectionRequest) -> dict[str, Any]:
        """Test and open a connection (`kind` "sftp" or "s3"). Fails with the reason; an unknown SSH host key gives
        error "HostKeyError" with its `fingerprint`, to be sent back as settings.host_key once the user trusts it."""
        connection = connections.add(request.state.browser, body.kind, body.name, body.settings, body.credentials)
        logger.info("Browser connected to %s", connection.storage.url)
        return connection.info()

    @app.delete("/api/connections/{connection_id}", status_code=204)
    def remove_connection(request: Request, connection_id: str) -> None:
        """Disconnect. Datasets opened from it are closed."""
        connections.get(request.state.browser, connection_id)  # 404 for another browser's connection
        for entry in store.list():
            if entry.options.get("connection") == connection_id:
                store.close(entry.id)
        connections.remove(request.state.browser, connection_id)

    @app.get("/api/connections/{connection_id}/files")
    def remote_files(request: Request, connection_id: str, path: str = "", show_hidden: bool = False) -> dict[str, Any]:
        """Folder listing on a connection. `path` is relative to the connection's root ("" for the root)."""
        connection = connections.get(request.state.browser, connection_id)
        return list_remote(connection, normalise_path(path), show_hidden)

    def file_at(request: Request, path: str, connection: str | None) -> tuple[Path, Storage | None]:
        """A file on the server (within the roots) or, with `connection`, on that connection (path from its root)."""
        storage = None if connection is None else connections.get(request.state.browser, connection).storage
        if storage is None:
            resolved = resolve_path(path, settings.roots)
            if not resolved.is_file():
                raise FileNotFoundError(f"No such file: {resolved}")
        else:
            resolved = Path("/" + normalise_path(path))
            if storage.stat(str(resolved)).is_dir:
                raise IsADirectoryError(f"Is a folder: {resolved}")
        return resolved, storage

    def probe_hdf5(path: Path, storage: Storage | None, axes: Any, dataset: str | None) -> None:
        """Open an HDF5 file and read its first frame in a separate process first: a crash there is an error."""
        if path.suffix.lower() in _HDF5_EXTENSIONS and (storage is not None or path.is_file()):
            options = {} if dataset is None else {"dataset": dataset}
            run_isolated(isolated.probe_dataset, path, storage, axes, options)

    def probe_tomo(storage: Storage | None) -> Callable[[Path, TomoLayout | None], None]:
        return lambda file, layout: run_isolated(isolated.probe_tomo, file, storage, layout)

    @app.get("/api/inspect")
    def inspect(request: Request, path: str, connection: str | None = None) -> dict[str, Any]:
        """What a file contains before opening it. HDF5: every dataset, with `is_image` marking candidates. With
        `connection`, `path` is on that connection."""
        resolved, storage = file_at(request, path, connection)
        if resolved.suffix.lower() not in _HDF5_EXTENSIONS:
            return {"path": str(resolved), "format": resolved.suffix.lower().lstrip("."), "datasets": []}
        datasets = run_isolated(isolated.hdf5_datasets, resolved, storage)
        return {"path": str(resolved), "format": "hdf5", "datasets": datasets}

    @app.post("/api/datasets")
    def open_dataset(http: Request, request: OpenRequest) -> dict[str, Any]:
        """Open a file, or a folder as a sequence of single-frame files, on the server or on a connection."""
        if request.connection is None:
            path = resolve_path(request.path, settings.roots)
            probe_hdf5(path, None, request.axes, request.dataset)
            return store.info(store.open(path, request.dataset, request.pattern, request.axes))
        storage = connections.get(http.state.browser, request.connection).storage
        path = Path("/" + normalise_path(request.path))
        probe_hdf5(path, storage, request.axes, request.dataset)
        entry = store.open(path, request.dataset, request.pattern, request.axes, storage, request.connection)
        return store.info(entry)

    @app.get("/api/tomo/layout")
    def tomo_layout(request: Request, path: str, connection: str | None = None) -> dict[str, Any]:
        """The tomography layout detected in an HDF5 file (NXtomo, Data Exchange), or null: then the user picks the
        datasets (from /api/inspect)."""
        resolved, storage = file_at(request, path, connection)
        layout = run_isolated(isolated.tomo_layout, resolved, storage)
        return {"layout": None if layout is None else asdict(layout)}

    @app.get("/api/hdf5/tree")
    def hdf5_contents(request: Request, path: str, connection: str | None = None) -> dict[str, Any]:
        """Everything in an HDF5 file (groups, datasets, links, attributes, small values), for File contents."""
        resolved, storage = file_at(request, path, connection)
        if resolved.suffix.lower() not in _HDF5_EXTENSIONS:
            raise PdXrayError(f"Not an HDF5 file: {resolved.name}")
        return {"path": str(resolved), "nodes": run_isolated(isolated.hdf5_contents, resolved, storage)}

    @app.get("/api/text")
    def text_contents(request: Request, path: str, connection: str | None = None) -> dict[str, Any]:
        """A text file (txt, log, CSV, JSON, Markdown) as UTF-8 text, at most 5 MB of it, for the File contents page."""
        resolved, storage = file_at(request, path, connection)
        if resolved.suffix.lower() not in _TEXT_EXTENSIONS:
            raise PdXrayError(f"Not a supported text file ({', '.join(_TEXT_EXTENSIONS)}): {resolved.name}")
        content = read_text(resolved, storage, _TEXT_LIMIT)
        return {"path": str(resolved), "text": content.text, "truncated": content.truncated, "limit": _TEXT_LIMIT}

    def tomo_files(http: Request, request: TomoFilesRequest) -> tuple[list[Path], TomoLayout | None, Storage | None]:
        """The request's files (checked) and layout (its angles file checked and resolved), and their storage."""
        if not request.files:
            raise PdXrayError("Choose at least one file.")
        layout = None if request.layout is None else TomoLayout(**request.layout.model_dump())
        if layout is not None and layout.angles_file is not None:
            if layout.angles is None:
                raise PdXrayError("Choose the angles dataset in the angles file.")
            angles_file, _ = file_at(http, layout.angles_file, request.connection)
            layout = replace(layout, angles_file=str(angles_file))
        if request.connection is None:
            files = [resolve_path(f, settings.roots) for f in request.files]
            missing = [f.name for f in files if not f.is_file()]
            if missing:
                raise FileNotFoundError(f"Not found: {', '.join(missing[:5])}")
            return files, layout, None
        storage = connections.get(http.state.browser, request.connection).storage
        return [Path("/" + normalise_path(f)) for f in request.files], layout, storage

    def count_projections(files: list[Path], layout: TomoLayout | None, storage: Storage | None) -> Any:
        label = files[0].name if len(files) == 1 else f"{len(files)} files ({files[0].name} …)"
        return run_isolated(isolated.tomo_counts, files[0], storage, files, layout, label=label)

    @app.post("/api/tomo/count")
    def tomo_count(http: Request, request: TomoFilesRequest) -> dict[str, Any]:
        """Projections in each file (structure only, in a separate process), the layout used, and the frame shape."""
        files, layout, storage = tomo_files(http, request)
        found, counts, frame, dtype = count_projections(files, layout, storage)
        return {"layout": asdict(found), "counts": counts, "frame_shape": frame, "dtype": dtype}

    @app.post("/api/tomo")
    def open_tomo(http: Request, request: TomoOpenRequest) -> dict[str, Any]:
        """Open tomograms from the files' projection sequence as one (time, angle, y, x) dataset, read lazily."""
        files, layout, storage = tomo_files(http, request)
        counts = request.counts
        if counts is None:
            layout, counts, _, _ = count_projections(files, layout, storage)
        structure = {
            "projections_per_tomogram": request.projections_per_tomogram,
            "n_tomograms": request.n_tomograms,
            "tomograms": request.tomograms,
            "counts": counts,
        }
        entry = store.open_tomo(files, layout, storage, request.connection, probe_tomo(storage), structure)
        return store.info(entry)

    @app.post("/api/datasets/{dataset_id}/tomo/correction")
    def tomo_correction(http: Request, dataset_id: str, request: TomoCorrectionRequest) -> dict[str, Any]:
        """Job: average the dark and flat frames (each file in a separate process; cached), then open a corrected view
        of the tomography dataset. The job's result is the new dataset (as GET /api/datasets/{id} returns it)."""
        entry = store.get(dataset_id)
        series = entry.dataset
        if not isinstance(series, TomoSeries):
            raise PdXrayError(f"'{entry.path.name}' was not opened as a tomography scan.")
        if request.output not in OUTPUTS:
            raise PdXrayError(f"Unknown output '{request.output}'; use one of {', '.join(OUTPUTS)}.")
        output: Output = request.output
        connection = entry.options.get("connection")
        parts = [("darks", request.darks), ("flats", request.flats)]
        files = {kind: [file_at(http, f, connection)[0] for f in ref.files] if ref else [] for kind, ref in parts}
        if not files["flats"]:
            raise PdXrayError("Choose at least one flat file.")
        frame = tuple(series.shape[2:])
        total = len(files["darks"]) + len(files["flats"])

        def work(progress: ProgressCallback, cancel: CancelToken) -> dict[str, Any]:
            done = 0

            def average(kind: str, reference: TomoReferenceModel) -> NDArray[Any]:
                def load() -> NDArray[Any]:
                    nonlocal done
                    summed: NDArray[np.float64] | None = None
                    count = 0
                    for file in files[kind]:
                        if cancel.cancelled:
                            raise OperationCancelledError("Cancelled.")
                        progress(Progress(done, total, f"Averaging {kind}: {file.name}"))
                        part, n = run_isolated(isolated.frame_sum, file, entry.storage, reference.dataset, frame)
                        summed, count, done = (part if summed is None else summed + part), count + n, done + 1
                    if summed is None or count == 0:
                        raise PdXrayError(f"The {kind} files hold no frames.")
                    mean = np.asarray(summed / count, np.float32)
                    mean.flags.writeable = False
                    return mean

                key = ("tomo_reference", connection, tuple(str(f) for f in files[kind]), reference.dataset, frame)
                result: NDArray[Any] = store.cache.get_or_compute(key, load)
                return result

            dark = average("darks", request.darks) if request.darks else None
            flat = average("flats", request.flats)
            progress(Progress(total, total, "Opening the corrected view"))
            settings = {
                "darks": None if request.darks is None else request.darks.model_dump(),
                "flats": request.flats.model_dump(),
                "output": output,
            }
            return store.info(store.tomo_corrected(entry, dark, flat, output, settings))

        return jobs.submit(f"Flat/dark correction of {entry.path.name}", work)

    @app.post("/api/datasets/{dataset_id}/tomo/sinograms")
    def tomo_sinograms(dataset_id: str) -> dict[str, Any]:
        """Open the sinograms of a tomography dataset (raw or corrected view) as a new dataset, frame axes (time, row):
        frame (t, r) is row r of every projection of tomogram t, image (angle, x). Read when a frame is shown."""
        return store.info(store.tomo_sinograms(store.get(dataset_id)))

    @app.get("/api/datasets/{dataset_id}/tomo/{time_step}")
    def tomo_scan(dataset_id: str, time_step: int) -> dict[str, Any]:
        """One time step's scan: projection/dark/flat counts, angles, single values (energy, …), warnings."""
        return store.tomo_scan(store.get(dataset_id), time_step)

    @app.post("/api/volumes")
    def open_volume(http: Request, request: VolumeOpenRequest) -> dict[str, Any]:
        """Open reconstructed stores as one time series (finished tomograms only, ordered by tomogram number), with
        its xy, xz and yz planes as datasets: frame axes (time, slice), tiles read from the stored levels."""
        if not request.paths:
            raise PdXrayError("Choose at least one volume store (.zarr folder).")
        if request.connection is None:
            storage = None
            paths = [resolve_path(p, settings.roots) for p in request.paths]
        else:
            storage = connections.get(http.state.browser, request.connection).storage
            paths = [Path("/" + normalise_path(p)) for p in request.paths]
        return store.volume_info(store.open_volume(paths, storage, request.connection))

    @app.get("/api/volumes/{volume_id}")
    def get_volume(volume_id: str) -> dict[str, Any]:
        return store.volume_info(volume_id)

    @app.delete("/api/volumes/{volume_id}", status_code=204)
    def close_volume(volume_id: str) -> None:
        store.close_volume(volume_id)

    @app.get("/api/volumes/{volume_id}/cutaway.{fmt}")
    def volume_cutaway(
        volume_id: str,
        fmt: ImageFormat,
        time: int,
        vmin: float,
        vmax: float,
        elevation: float = 25.0,
        azimuth: float = -60.0,
        size: int = 600,
    ) -> Response:
        """3D view of time step `time`: the sample cylinder with a wedge cut away, shaded, grey `vmin`..`vmax`
        (from a small stored level; takes seconds the first time)."""
        content = store.cutaway(volume_id, time, vmin, vmax, elevation, azimuth, size, fmt)
        return Response(content, media_type=MEDIA_TYPES[fmt], headers={"Cache-Control": "private, max-age=3600"})

    @app.get("/api/volumes/{volume_id}/labels/{name}")
    def get_labels(volume_id: str, name: str) -> dict[str, Any]:
        """Label set `name` of an open volume: classes and saved (time step, z) slices (empty if none yet)."""
        return _labels_info(store.labels(volume_id, name))

    @app.put("/api/volumes/{volume_id}/labels/{name}/classes")
    def set_label_classes(volume_id: str, name: str, request: LabelClassesRequest) -> dict[str, Any]:
        """Replace the classes (written to every store of the volume)."""
        labels = store.labels(volume_id, name)
        if any(len(c.colour) != 4 for c in request.classes):
            raise PdXrayError("Class colours are [red, green, blue, alpha].")
        classes = [LabelClass(c.index, c.name, (c.colour[0], c.colour[1], c.colour[2], c.colour[3]), c.locked)
                   for c in request.classes]  # fmt: skip
        labels.set_classes(classes)
        return _labels_info(labels)

    @app.delete("/api/volumes/{volume_id}/labels/{name}/classes/{index}")
    def remove_label_class(volume_id: str, name: str, index: int, replace_with: int = 0) -> dict[str, Any]:
        """Remove a class in every store: its pixels in saved slices become `replace_with` (0: not labelled, or
        another class). `changed`: saved slices rewritten."""
        labels = store.labels(volume_id, name)
        changed = labels.remove_class(index, replace_with)
        return {**_labels_info(labels), "changed": changed}

    @app.get("/api/volumes/{volume_id}/labels/{name}/{time}/{z}")
    def read_label_slice(volume_id: str, name: str, time: int, z: int) -> Response:
        """The saved mask of xy slice `z` of time step `time`: (y, x) uint8 bytes, row by row (gzip). 204: not
        labelled."""
        mask = store.labels(volume_id, name).read_slice(time, z)
        return Response(status_code=204) if mask is None else _gzip_response(mask)

    @app.put("/api/volumes/{volume_id}/labels/{name}/{time}/{z}")
    async def write_label_slice(volume_id: str, name: str, time: int, z: int, http: Request) -> dict[str, Any]:
        """Save the mask of a slice: body = (y, x) uint8 bytes row by row, gzip-compressed."""
        labels = store.labels(volume_id, name)
        height, width = labels.series.shape[2:]
        body = await http.body()

        def save() -> dict[str, Any]:
            labels.write_slice(time, z, _gunzip_mask(body, height, width))
            return _labels_info(labels)

        return await run_in_threadpool(save)

    @app.delete("/api/volumes/{volume_id}/labels/{name}/{time}/{z}")
    def clear_label_slice(volume_id: str, name: str, time: int, z: int) -> dict[str, Any]:
        """Forget a saved slice (it reads as not labelled again)."""
        labels = store.labels(volume_id, name)
        labels.clear_slice(time, z)
        return _labels_info(labels)

    @app.get("/api/volumes/{volume_id}/region")
    def volume_region(volume_id: str, time: int, z: int, row: int, column: int, tolerance: float) -> Response:
        """Connected pixels of xy slice `z` whose values are within `tolerance` (1/pixel) of pixel (row, column),
        for the magic wand and flood fill: (y, x) uint8 0/1 bytes (gzip)."""
        series, _ = store.volume(volume_id)
        if not 0 <= z < series.shape[1]:
            raise PdXrayError(f"Slice {z} is outside 0 to {series.shape[1] - 1}.")
        region = similar_region(series.read(time, 0, z), row, column, tolerance)
        return _gzip_response(region.view(np.uint8))

    def slice_values(volume_id: str, time: int, z: int) -> NDArray[np.float32]:
        series, _ = store.volume(volume_id)
        if not 0 <= z < series.shape[1]:
            raise PdXrayError(f"Slice {z} is outside 0 to {series.shape[1] - 1}.")
        return series.read(time, 0, z)

    @app.post("/api/volumes/{volume_id}/thresholds")
    def volume_thresholds(volume_id: str, request: ThresholdsRequest) -> dict[str, list[float]]:
        """Otsu thresholds (1/pixel) splitting an xy slice (blurred by `sigma` pixels) into `bands` bands."""
        values = slice_values(volume_id, request.time, request.z)
        return {"thresholds": otsu_thresholds(values, request.bands, request.sigma)}

    @app.post("/api/volumes/{volume_id}/bands")
    def volume_bands(volume_id: str, request: BandsRequest) -> Response:
        """Band of each pixel of an xy slice (0: up to the first threshold, …; 255: no value): (y, x) uint8 (gzip)."""
        values = slice_values(volume_id, request.time, request.z)
        return _gzip_response(intensity_bands(values, request.thresholds, request.sigma))

    @app.post("/api/volumes/{volume_id}/segment")
    async def volume_segment(volume_id: str, time: int, z: int, http: Request) -> Response:
        """Train a classifier on the labelled pixels of the posted scribble mask (body: (y, x) uint8 gzip) and label
        the whole xy slice from its features (random forest; see `pd_xray.processing.segment_from_labels`). Returns the
        predicted (y, x) uint8 mask (gzip)."""
        series, _ = store.volume(volume_id)
        if not 0 <= z < series.shape[1]:
            raise PdXrayError(f"Slice {z} is outside 0 to {series.shape[1] - 1}.")
        height, width = series.shape[2:]
        body = await http.body()

        def segment() -> Response:
            scribbles = _gunzip_mask(body, height, width)
            return _gzip_response(segment_from_labels(series.read(time, 0, z), scribbles))

        return await run_in_threadpool(segment)

    @app.post("/api/volumes/{volume_id}/clean")
    async def volume_clean(
        volume_id: str, operation: CleanOperation, size: int, http: Request, value: int | None = None
    ) -> Response:
        """Tidy a slice mask (body: (y, x) uint8 gzip; see `pd_xray.processing.clean_labels`); returns the result."""
        series, _ = store.volume(volume_id)
        height, width = series.shape[2:]
        body = await http.body()

        def clean() -> Response:
            return _gzip_response(clean_labels(_gunzip_mask(body, height, width), operation, size, value))

        return await run_in_threadpool(clean)

    @app.post("/api/volumes/{volume_id}/mask-image.{fmt}")
    async def volume_mask_image(volume_id: str, fmt: DownloadFormat, http: Request) -> Response:
        """Encode the posted slice mask (body: (y, x) uint8 gzip) as one downloadable file: the raw class indices
        (0 = not labelled), `png` as an 8-bit grey image, `tiff` keeping the uint8 values. For "save the mask"."""
        series, _ = store.volume(volume_id)
        height, width = series.shape[2:]
        body = await http.body()

        def render() -> Response:
            mask = _gunzip_mask(body, height, width)
            content = encode_tiff(mask) if fmt == "tiff" else encode(mask, "png")
            return Response(content, media_type=DOWNLOAD_MEDIA[fmt], headers=_download_headers("mask", "", fmt))

        return await run_in_threadpool(render)

    @app.get("/api/datasets")
    def list_datasets() -> list[dict[str, Any]]:
        return [store.info(entry) for entry in store.list()]

    @app.get("/api/datasets/{dataset_id}")
    def get_dataset(dataset_id: str) -> dict[str, Any]:
        return store.info(store.get(dataset_id))

    @app.delete("/api/datasets/{dataset_id}", status_code=204)
    def close_dataset(dataset_id: str) -> None:
        store.close(dataset_id)

    @app.get("/api/datasets/{dataset_id}/frames/{frame}/stats")
    def frame_stats(dataset_id: str, frame: str, pipeline: str | None = None) -> dict[str, float]:
        """min/max of the frame and automatic contrast limits low/high. `frame` is e.g. "12", "3,40", or "-".

        `pipeline` (from …/preview) gives the statistics of the processed frame.
        """
        entry = store.get(dataset_id)
        return store.stats(entry, store.parse_frame(entry, frame), pipeline)

    @app.get("/api/datasets/{dataset_id}/frames/{frame}/histogram")
    def frame_histogram(
        dataset_id: str,
        frame: str,
        bins: int = 256,
        low: float | None = None,
        high: float | None = None,
        pipeline: str | None = None,
    ) -> dict[str, Any]:
        """Pixel counts of the full frame in `bins` equal bins over `low`..`high` (default: the frame's min..max).

        `pipeline` (from …/preview) gives the histogram of the processed frame.
        """
        entry = store.get(dataset_id)
        return store.histogram(entry, store.parse_frame(entry, frame), bins, low, high, pipeline)

    @app.get("/api/tone-curve")
    def tone_curve(tone: str | None = None, points: int = 256) -> dict[str, list[float]]:
        """`tone` settings (JSON, as on tiles) sampled at `points` inputs evenly over 0..1, for drawing.

        Returns {"curve": the tone curve alone, "response": every adjustment together}.
        """
        if not 2 <= points <= 4096:
            raise PdXrayError(f"Points must be 2 to 4096, got {points}.")
        settings = json.loads(parse_tone(tone) or "{}")
        x = np.linspace(0, 1, points, dtype=np.float32)
        return {
            "curve": tone_map(x, curve=settings.get("curve")).tolist(),
            "response": tone_map(x, **settings).tolist(),
        }

    @app.get("/api/operations")
    def operations() -> list[dict[str, Any]]:
        """The processing operations and their parameters, for building the processing panel."""
        return [
            {
                "name": op.name,
                "title": op.title,
                "description": op.description,
                "params": [jsonable(vars(param)) for param in op.params],
            }
            for op in OPERATIONS.values()
        ]

    @app.post("/api/datasets/{dataset_id}/frames/{frame}/preview")
    def preview(dataset_id: str, frame: str, request: PreviewRequest) -> dict[str, Any]:
        """Process one frame with the given steps (full resolution, exact) and describe the result for tile requests.

        Slow steps can take seconds. A newer preview from the same `client` cancels this one between steps (409).
        """
        entry = store.get(dataset_id)
        index = store.parse_frame(entry, frame)
        token = CancelToken()
        with previews_lock:
            previous = previews.get(request.client)
            previews[request.client] = token
        if previous is not None:
            previous.cancel()
        try:
            return store.preview(entry, index, request.steps, token)
        finally:
            with previews_lock:
                if previews.get(request.client) is token:
                    del previews[request.client]

    @app.get("/api/datasets/{dataset_id}/frames/{frame}/tiles/{level}/{column}_{row}.{fmt}")
    def tile(
        dataset_id: str,
        frame: str,
        level: int,
        column: int,
        row: int,
        fmt: ImageFormat,
        vmin: float | None = None,
        vmax: float | None = None,
        cmap: str = "grey",
        pipeline: str | None = None,
        tone: str | None = None,
    ) -> Response:
        """8-bit tile of a frame. Contrast is `vmin`..`vmax` (default: the frame's automatic limits), colour map `cmap`.

        Level 0 is full resolution; level n is shrunk by 2**n (block mean). See /api/datasets/{id} for `levels`.
        `pipeline` (from …/preview) shows the processed frame; its size and levels come from the preview. `tone` is
        JSON of display tone adjustments (exposure, contrast, highlights, shadows, whites, blacks, curve), applied
        between vmin and vmax.
        """
        entry = store.get(dataset_id)
        index = store.parse_frame(entry, frame)
        content = store.tile(entry, index, level, column, row, fmt, vmin, vmax, cmap, pipeline, parse_tone(tone))
        # Ids are new on every open, so a tile URL never changes meaning while the dataset is open.
        return Response(content, media_type=MEDIA_TYPES[fmt], headers={"Cache-Control": "private, max-age=3600"})

    @app.get("/api/datasets/{dataset_id}/frames/{frame}/image.{fmt}")
    def frame_image(
        dataset_id: str,
        frame: str,
        fmt: DownloadFormat,
        vmin: float | None = None,
        vmax: float | None = None,
        cmap: str = "grey",
        pipeline: str | None = None,
        tone: str | None = None,
    ) -> Response:
        """The whole frame as one downloadable file ("save the slice"). `png` is the rendered 8-bit view (contrast
        `vmin`..`vmax`, colour map `cmap`, display `tone`), exactly as on screen; `tiff` keeps the raw data values at
        full resolution (native dtype, or float32 for a processed view). `pipeline` (from …/preview) exports the
        processed frame."""
        entry = store.get(dataset_id)
        index = store.parse_frame(entry, frame)
        content = store.frame_image(entry, index, fmt, vmin, vmax, cmap, pipeline, parse_tone(tone))
        return Response(content, media_type=DOWNLOAD_MEDIA[fmt], headers=_download_headers(entry.path.name, frame, fmt))

    @app.get("/api/pipelines")
    def load_pipeline(path: str) -> dict[str, Any]:
        """Steps of a pipeline file (.yaml/.yml), as saved: references may be relative to the dataset's folder."""
        resolved = resolve_path(path, settings.roots)
        if resolved.suffix.lower() not in PIPELINE_EXTENSIONS:
            raise PdXrayError(f"Pipeline files end in .yaml or .yml, got '{resolved.name}'.")
        if not resolved.is_file():
            raise FileNotFoundError(f"No such file: {resolved}")
        return {"path": str(resolved), "steps": Pipeline.load(resolved).to_dict()["steps"]}

    @app.post("/api/pipelines")
    def save_pipeline_file(request: SavePipelineRequest) -> dict[str, Any]:
        """Save steps as a pipeline file. Existing files are kept (409) unless `overwrite`."""
        resolved = resolve_path(request.path, settings.roots)
        if not resolved.parent.is_dir():
            raise NotADirectoryError(f"Not a folder: {resolved.parent}")
        base = store.get(request.dataset_id).folder if request.dataset_id else None
        return {"path": str(save_pipeline(resolved, request.steps, base, request.overwrite))}

    @app.post("/api/jobs/run")
    def run_job(request: RunRequest) -> dict[str, Any]:
        """Job: apply a pipeline to a whole dataset (or `frames`) and write it to `destination`, a file in the allowed
        folders (format from its extension), plus `<destination>.pipeline.yaml`. See `runs.py`."""
        entry = store.get(request.dataset_id)
        Pipeline.from_dict({"pd_xray_pipeline": 1, "steps": request.steps})  # invalid steps fail now, not in the job
        destination = resolve_path(request.destination, settings.roots)
        if not destination.parent.is_dir():
            raise NotADirectoryError(f"Not a folder: {destination.parent}")
        check_run(entry, destination, request.dtype, request.overwrite)
        frames = None if request.frames is None else slice(*request.frames)
        if frames is not None and frames.step == 0:
            raise PdXrayError("The frame step can't be 0.")
        value_range = request.value_range

        def work(progress: ProgressCallback, cancel: CancelToken) -> dict[str, Any]:
            return run_pipeline(
                store, entry, request.steps, destination, request.dtype, value_range, frames, progress, cancel
            )

        return jobs.submit(f"Process {entry.path.name} into {destination.name}", work)

    @app.get("/api/jobs")
    def list_jobs() -> list[dict[str, Any]]:
        return jobs.list()

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        return jobs.get(job_id)

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> dict[str, Any]:
        return jobs.cancel(job_id)

    @app.post("/api/jobs/value-range")
    def value_range_job(request: ValueRangeRequest) -> dict[str, Any]:
        """Job: min and max over every frame of a dataset (for whole-dataset display contrast). Reads all data."""
        entry = store.get(request.dataset_id)

        def work(progress: ProgressCallback, cancel: CancelToken) -> dict[str, float]:
            low, high = compute_value_range(entry.dataset, progress=progress, cancel=cancel)
            return {"min": low, "max": high}

        return jobs.submit(f"Value range of {entry.path.name}", work)

    def locate(browser: str, location: Location) -> tuple[Storage, str, str, str]:
        """(storage, path in it, name, label for messages) of a location. Local paths are inside the roots."""
        if location.connection is None:
            path = resolve_path(location.path, settings.roots)
            root = next(r for r in settings.roots if path.is_relative_to(r))
            return LocalStorage(root), normalise_path(path.relative_to(root).as_posix()), path.name, str(path)
        connection = connections.get(browser, location.connection)
        remote = normalise_path(location.path)
        name = remote.rsplit("/", 1)[-1] or re.sub(r"[^\w.-]+", "_", connection.name).strip("_")  # root: its name
        return connection.storage, remote, name, f"{connection.name}: /{remote}"

    @app.post("/api/jobs/copy")
    def copy_job(request: Request, body: CopyRequest) -> dict[str, Any]:
        """Job: copy a file or folder into a folder, between any two places: server folders and connections (see
        `pd_xray.storage.copy`). Identical files are skipped and interrupted copies resume; differing files fail the
        job unless `overwrite`. Remote-to-remote copies stream through the server."""
        source, source_path, name, _ = locate(request.state.browser, body.source)
        destination, folder, _, label = locate(request.state.browser, body.destination)
        if not destination.stat(folder).is_dir:
            raise NotADirectoryError(f"Not a folder: {label}")
        target = join_path(folder, name)

        def work(progress: ProgressCallback, cancel: CancelToken) -> dict[str, Any]:
            result = copy(
                source,
                source_path,
                destination,
                target,
                overwrite=body.overwrite,
                verify=body.verify,
                progress=progress,
                cancel=cancel,
            )
            return {**vars(result), "destination": f"{label.rstrip('/')}/{name}"}

        return jobs.submit(f"Copy {name} to {label}", work, unit="bytes")

    @app.websocket("/api/events")
    async def events(websocket: WebSocket) -> None:
        """Pushes `{"type": "job", "job": snapshot}` for every job on connect, then on each update.

        Updates that arrive faster than they can be sent are merged, so only the latest snapshot per job is sent.
        """
        await websocket.accept()
        loop = asyncio.get_running_loop()
        pending: dict[str, dict[str, Any]] = {}
        wake = asyncio.Event()

        def add(snapshot: dict[str, Any]) -> None:
            pending[snapshot["id"]] = snapshot
            wake.set()

        def listener(snapshot: dict[str, Any]) -> None:  # called from worker threads
            with contextlib.suppress(RuntimeError):  # loop closed during shutdown
                loop.call_soon_threadsafe(add, snapshot)

        unsubscribe = jobs.subscribe(listener)
        for snapshot in jobs.list():
            add(snapshot)

        async def send() -> None:
            while True:
                await wake.wait()
                wake.clear()
                batch = list(pending.values())
                pending.clear()
                for snapshot in batch:
                    await websocket.send_json({"type": "job", "job": snapshot})

        sender = asyncio.create_task(send())
        try:
            while True:  # client messages are ignored; this loop ends when the client disconnects
                await websocket.receive_text()
        except WebSocketDisconnect:
            pass
        finally:
            unsubscribe()
            sender.cancel()

    if (STATIC_DIR / "index.html").is_file():
        app.mount("/", FrontendFiles(directory=STATIC_DIR, html=True), name="frontend")  # last: API routes match first
    else:

        @app.get("/", include_in_schema=False)
        def index() -> RedirectResponse:
            logger.warning("Frontend not built (no %s); showing the API docs instead.", STATIC_DIR / "index.html")
            return RedirectResponse("/docs")

    return app
