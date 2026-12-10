# WORK_PLAN.md

One step at a time, in order. A step is done when it meets "Done" and the user has reviewed it.
`[ ]` todo · `[~]` in progress · `[x]` done. Resolve a step's open decisions before starting it.

**Current:** 2026-12-09 (2nd): 5.13a built (fork-safe reading for ML), awaiting review; 5.13c-1 labelling page and 5.13c-2 auto-label built,
awaiting review (5.13b one store per scan after). Before: session closed 2026-12-09. 5.11 volume viewer (Volumes page: xy/xz/yz + time + 3D cut-away, several
stores as one series) accepted by the user ("all good"); its open points stay listed. 5.7c series pipeline ran on a
real series (two stores, user OK); its open points still to review. Awaiting user OK: 5.7c decisions (`[pipeline]`
extra, `Storage.free_space`, writer `resume`/`finish(info)`) and D14. Next step: the user chooses (5.8, 5.12, …). 5.7b OME-Zarr on Synology tested by the user (OK). 5.7a built 2026-12-05. Before: 5.7 reconstruction quality: library preprocessing (`Corrections`) + mirror centre + first full corrected volume built 2026-12-04, central-disc artefact diagnosed, awaiting user review; 5.5 + 5.6 single-tomogram reconstruction (CIL) checked by the user on real data; 5.4 sinogram view built, awaiting review. 5.3a (package split, `pd-xray-tomo`) done (user OK), tomography guide written; 5.3 (flat/dark correction) accepted; 5.2e (tomograms across files) reviewed, 5.2d (File contents page), 5.2c (angles from another file), 5.2b (survive HDF5 crashes) and 5.2a (HDF5 contents page) built, awaiting review; 5.2 (open tomography scans) awaits the real files. Before that, 1.9: v0.2.0 (adds 4.0 VTK → HDF5) being released; v0.1.0 out. README/docs rewritten for users.
Left: colleague install, Jetson. 2.4b (S3) waits for bucket access; real S3 check of 2.3 too.
Phase 2 (2.1–2.3) ran before 1.8; 2.4 runs before 1.9.
Open items: Starlette TestClient warns `httpx` → `httpx2` (harmless); threshold's default value 0 keeps everything.
User docs: `README.md` (web app + packages), `docs/*.md`, `packages/*/README.md`: update with features. The manual
test guide was removed (v0.1.0); real-data checks before a release: `docs/development.md`.

## Phase 0: Foundations

### [x] 0.1 Skeleton and environments
- `packages/*` with `pyproject.toml` (hatchling, src layout, namespace), README and `tests/`.
- `environment.yml`, `environment-dev.yml`. Root `ruff.toml`, `mypy.ini`, `pytest.ini` (separate files to avoid the
  legacy `pyproject.toml`). Update `.gitignore`.
- Done: fresh env installs. All five `pd_xray.*` import. ruff/mypy/pytest pass.

### [x] 0.2 Sample data
- User provides local samples in `data/`: multi-page TIFF, PNG/JPG, large HDF5. Note their paths here.
- Synthetic generator deferred until large-file benchmarks need it.
- Samples:
  - `data/pr_110_proj_0040.h5` (104 MB, simulated projections). Datasets `projections` and `projections_E` (artificial
    contrast). Each is `(500, 512, 512)` float32 `(angle, Y, X)`, chunks `(1, 512, 512)`, gzip-4, so reading one
    frame takes about 4 ms. String attributes: `angular_range_deg`, `n_angles`, `units`, `voxel_size_um`, ….
  - `data/MG36212_1_0091_narrowfov_000000.h5` (99 GB). Dataset `narrowfov`, uint16, 2304×4096, chunks `(1, 2304, 4096)`,
    blosc (stored uncompressed). **Broken extent:** the shape claims about 8.9e18 frames, but there are 5598 chunks
    written up to frame 5615. 18 frames are missing (in a period-910 pattern) and read as fill value 0. Listing takes
    27 ms, and a frame read takes 10–24 ms.
  - `data/24_I20231030_1/0042/0042__NNNNNN_img.tif`: a sequence of 13 single-frame TIFFs (darks/flats now in `dar/`,
    `flat/` subfolders), uint16 with 12-bit values, 2101×5120, uncompressed. Orientation tag = 3 (180°). About 7 ms per
    file.
  - `data/0042_img_multipage.tif`: the 16 `*_img.tif` frames as one multi-page TIFF (made with `convert`).
  - `data/labelled_data/imagesTr/*.tif`: single 2D TIFFs (8 MB), plus label TIFFs. Legacy segmentation data.

## Phase 1: Local files in the web UI

Scope: local/NFS files. TIFF (multi-page), PNG, JPG, HDF5. Axes `(Y, X)`, `(T, Y, X)`.

### [x] 1.1 core
- Exceptions, `ProgressCallback`, thread-safe `CancelToken`, named axes.
- The frame axis isn't always time (the sample is `(angle, y, x)`), so the slider works on any non-spatial axis.
- Done: API reviewed. Small tests.

### [x] 1.2 io: Dataset + HDF5
- `Dataset` base (`shape`, `dtype`, `axes`, `metadata`, `warnings`, lazy `__getitem__`, context manager),
  `ArrayDataset`, `split_key`. `open_dataset()` picks the reader by extension (lazy import).
- h5py reader (extra `[hdf5]`): `inspect_hdf5()` lists datasets, the user picks one. Axes come from dimension labels
  or are user-given (`frame` if unknown). A broken extent on an unlimited axis is trimmed to the written chunks, with
  missing frames in `metadata["missing_frames"]` and `warnings`.
- Done: 99 GB file inspects in 27 ms, opens in 7 ms, reads a frame in 10–24 ms.

### [x] 1.3 io: TIFF, PNG/JPG, sequences, writers, convert
- tifffile reader (extra `[tiff]`): first series, memmapped if contiguous, otherwise page-wise. Orientation tag is
  recorded (`tiff_orientation`), not applied.
- `open_sequence(dir, pattern)` or a list of files: single-frame TIFF/PNG/JPG as one dataset, in natural order (e.g.
  `*_img.tif` and `*_dar.tif` separately).
- Pillow reader (extra `[png]`) for PNG/JPG.
- Writers (`write_frames`, pull frames from an iterable): multi-page (Big)TIFF, HDF5 (per-frame chunks, dimension labels, attrs), PNG/JPG (one file
  per frame, JSON metadata).
- `convert()`: exact when the format allows. Otherwise linear scaling with one global range, recorded in
  `metadata["value_scaling"]`. Progress and cancel supported.
- Done: sequence→multi-page TIFF exact, memmapped (6 ms/frame). uint16→PNG exact. float32→PNG within half a step.
  Py3.10 tested.

### [x] 1.4 processing
- Deps: scipy, scikit-image, PyYAML (env pins 1.15.2 / 0.25.2 / 6.0.3; last py3.10 lines).
- `OPERATIONS` registry: `Operation` (name, title, description, typed `Param`s, frame function). Frames are float32
  (pipelines cast on input); ops return new float32 frames.
- Ops: flat_field, invert, gaussian, median, normalise, clip, threshold, crop, rotate (90° steps), flip, rolling_ball
  (ImageJ-style shrink for radius > 10). `average_frames` (mean/median) builds dark/flat references.
- `Pipeline` of `Step`s, YAML file `pd_xray_pipeline: 1`. Reference params (dark/flat) are strings in the file,
  `resolve(load)` swaps in arrays. `apply_pipeline(pipeline, frames, …)` yields frames lazily; the caller writes them
  with `io.write_frames` (processing doesn't import io).
- Measured (machine at full load): median 3 ≈ 3 s, gaussian ≈ 0.7 s, rolling ball r=10 ≈ 15 s, r=50 ≈ 2.6 s per
  2304×4096 frame. Speed-ups (threads over frames in 1.8, GPU in Phase 3) later.
- Done: numerical test per op. Pipeline file round-trips. Real-data pipeline matches a manual computation.

### [x] 1.5 server
- FastAPI + `pd-xray serve` (host, port, allowed roots, open browser).
- APIs: browse files (within allowed roots), open/inspect datasets, frame tiles (cached), jobs (progress events,
  cancel) (D4, D5, D7).
- Done: endpoints work, and a job reports progress and cancels without blocking other requests.
- Built: `/api/files` (roots only, symlink/`..` escapes refused), `/api/inspect`, `/api/datasets` (file, HDF5 dataset,
  folder + pattern), `…/frames/{i}/stats`, `…/frames/{i}/tiles/{level}/{col}_{row}.{png|jpeg}?vmin&vmax`, jobs
  (`value-range` job, cancel), WebSocket `/api/events`. One byte-bounded LRU cache (frames, levels, tiles), each entry
  computed once under concurrency. Level n = 2×2 mean of level n−1. Grey only; colour maps in 1.6.
- Measured on the 99 GB file (512 px tiles): cold frame, whole-frame tile 20–50 ms; level-1/0 tiles 3–8 ms after; new
  contrast 2 ms. Cancel stops within ~5 frames. Tiles stay < 0.1 s while two jobs run. Py3.10 tested.

### [x] 1.6 frontend: browser, viewer, status bar
- Framework (D6). Layout: file browser, viewer, side panel, status bar.
- Viewer: pan/zoom, frame slider with keys, display contrast/colour map.
- Status bar: loading, jobs with progress/ETA/cancel, errors.
- Done: TIFF and HDF5 scrub smoothly. About 200 ms per 2k×2k uint16 frame (revise after measuring).
- Built: frames load hidden and swap in when complete (screen never mixes frames). Latest-wins loading, next-frame
  prefetch while stepping. Auto-reopen after a server restart. Sequences auto-discovered in folder listings. Colour maps
  on tiles (`cmap`). Built UI served at `/`.
- Measured in headless Chrome, 99 GB file (2304×4096): open 0.19 s; arrow step 67 ms (prefetched; ~115 ms cold);
  holding a key ~10 frames/s; same during a job. 2101×5120 TIFF sequence 67 ms; 512² 23 frames/s.
- Later if needed: playback button, pixel value under the cursor, keeping zoom on reopen.

### [x] 1.7 processing panel
- Ops from the registry, auto-built controls. Add/remove/reorder/toggle steps.
- Live preview on the current frame. Original/processed toggle.
- Done: preview updates quickly and never blocks the slider.
- Built: `GET /api/operations`, `POST …/frames/{i}/preview` (exact, full resolution; a newer preview from the same tab
  cancels the older between steps), `pipeline=` on tiles/stats. Panel: add/remove/reorder/toggle, controls from the
  registry, per-step timings, Original/Processed toggle (P), separate contrast for processed. Reference picker: a folder
  or chosen files. `Pipeline.__call__(frame, progress, cancel)`; reference params may be a list of paths.
- Measured, 2101×5120 sequence: flat field (9 darks folder + 3 flat files) 0.25 s first, 0.05 s per frame; + median 3
  1.0 s, median 5 3.1 s. Slider answers in < 10 ms while processing; fast stepping processes only the last frame.

### [x] 1.7a tone and histogram (user request)
- Tone: exposure, contrast, whites, blacks, highlights, shadows (per pixel), tone curve. One shared function, used as
  a display setting (tiles only) and as a `tone` pipeline step (black..white → 0..1 → adjust → back to black..white).
- Histogram of the frame on screen (linear/log). Drag black/white handles = display Min/Max; the tone curve is drawn
  over it and editable there. "Add as step" turns the display tone into a pipeline step.
- Done: adjustments and curve edits update the view quickly; the step matches the display.
- Built: `tone_map()`, `TONE_PARAMS`, `tone` op and `curve` param kind (processing); `tone=` on tiles,
  `GET …/histogram`, `GET /api/tone-curve` (curves drawn from the same function). UI: histogram with Min/Max handles
  and curve editing, histogram Reset (straight curve + auto Min/Max), tone sliders + Reset, "Add as step", curve
  editor in the Tone step card.
- Measured: histogram 70–85 ms per full frame (5 ms cached); tone +5 ms per tile; tone step 0.15–0.35 s per 10 MP
  frame; slider or curve change to new tiles ~0.3–0.4 s. Display and step match exactly at full resolution.

### [x] 1.8 pipeline save and run
- Save/load the pipeline. Apply it to the dataset: pick output and format, run as a background job, cancel (D8).
- Output records provenance (source, pipeline, version, date).
- Done: a multi-GB dataset processes from the UI, and the saved pipeline reproduces the result from plain Python.
- Built: io `map_frames` (lazy `MappedDataset`; `iter_frames` reads in order and processes `workers` frames in a
  thread pool; `Dataset.iter_frames` is the hook), `reference_frames`/`reference_files`, `convert(dtype=)` (integer
  scaling runs in the mapped source's threads), `write_frames` stages into a hidden `.<name>.pd-xray-writing/` and
  moves into place on success (cancel/failure leaves nothing; existing file kept until then). `Pipeline.__call__`
  refuses unresolved references. Server: `GET/POST /api/pipelines` (references inside the dataset folder saved
  relative), `POST /api/jobs/run` (dtype, value range, frame slice, overwrite; checks before starting; 32 threads),
  `<output>.pipeline.yaml` + `pd_xray_run` metadata. UI: Load…/Save…/Run… under the steps, `FileDialog`
  (open/save in allowed folders), run options (format, values, range from the processed view, frames, size
  estimate), replace prompts, frames/s in the status bar.
- Measured (idle machine, 112 cores): 99 GB file, median 3 + crop, 1000 frames (19 GB in, 16.4 GB uint16 out)
  45–50 s from the UI; plain-Python rerun from the pipeline file identical. Threads 1/16/32: 0.9/12.8/17.4 frames/s
  (uint16 scaling was serial at ~8 frames/s before moving it into the threads). 0042 flat field with relative
  references: identical from Python. Tiles during a run 71 ms (54 idle). Py3.10 tested.

### [~] 1.9 packaging
- Frontend bundled into `pd-xray-server`. User README. Clean install on a second machine (and the Jetson).
- Done: a colleague installs and uses it from the README alone.
- Built: inner pins `~=0.1.0` (`test_versions.py` checks versions and pins), release = `pip wheel` of the five
  packages attached to a GitHub release; users `pip install --find-links …/releases/expanded_assets/vX.Y.Z`.
  `imagecodecs=2026.8.16` pinned in both env files. Docs: installation (from a release), development (releases).
- Measured: fresh conda env from a clean copy 34 s, smoke test OK; Python 3.10 venvs from the wheels (library-only,
  full app) `pip check` clean and working. v0.1.0 published by the user. Left: a colleague's machine, the Jetson.

## Phase 2: Remote storage and copying

Done before 1.8/1.9 (user request). Port legacy `src/pd_xray/data/backends/` after re-checking.

### [x] 2.1 Access: connect and browse
- storage: small backend interface (list, stat, exists, seekable range-read `open`). Local (also NFS), SFTP
  (Synology NAS, extra `[sftp]`), S3 (custom endpoint, extra `[s3]`). Connection settings separate from credentials.
- Clear errors: auth failed, host unreachable, bucket/path missing. Credentials never in logs or errors.
- Python credentials: SSH key/agent or password; AWS profile/env or keys.
- Server: add/test/remove connections, per browser, credentials in memory only; settings (no secrets) remembered.
  File browser shows connections as extra roots.
- UI: "Add connection" dialog (NAS / S3) with Test.
- Done: the user's real NAS and S3 bucket browse from Python and the UI.
- Built: `Storage` (`stat`, `list`, `open`, `exists`, `check`, `url`), `LocalStorage`, `SFTPStorage` (asyncssh on a
  private loop thread, reconnects once), `S3Storage` (boto3, path-style for custom endpoints). Unknown SSH host key:
  `HostKeyError.fingerprint`, trusted via `host_key=`. Server: browser-id cookie, `/api/connections` (POST tests
  first), `…/{id}/files`; server never uses its own SSH keys/agent/AWS credentials. UI: dialog with host-key trust
  prompt and saved settings (localStorage, no secrets); 🔌 connections at the browser's top level, remote files greyed.
- Measured (local OpenSSH, machine at full load): connect + list 0.17–0.34 s; S3 (moto server) connect + list 0.75 s;
  10 MB range reads ≈ raw asyncssh speed (150 MB/s loaded). Not yet tried on the real NAS/S3.

### [x] 2.2 Download: remote → local
- `copy(src, dst, progress, cancel)` for files and folders: streamed, bounded buffers, parallel parts, `.part` then
  rename, resume, integrity check (size; optional checksum). `pd-xray-storage copy` CLI.
- Server: copy job (status bar progress, cancel). UI: select files/folder → "Download to…" a server folder.
- Done: a multi-GB file downloads from NAS and S3, from Python and the UI. Cancel and resume work. Speed measured.
- Built: `Storage.read_range` (thread-safe) and `md5` (S3 single-part ETag); `open` shared in the base.
  `copy(source, path, destination, path, overwrite, verify, workers, progress, cancel)` → `CopyResult`; local
  destinations only (2.3 adds others). 4 files at once, 4 × 8 MB reads in flight per file. Hidden
  `.<name>.<size>-<mtime>.pd-xray-part` files, kept on cancel, resumed. `pd-xray-storage ls|copy` (cp-like folder
  target). Server: `POST /api/jobs/download`, jobs carry `unit` and `rate`. UI: ⤓ per remote row and for the folder
  shown, destination dialog (remembers the last folder), status bar shows bytes, MB/s and time left.
- Measured (local OpenSSH, idle machine): 3 GB at 355–370 MB/s via Python, CLI and UI (OpenSSH `sftp` 678 MB/s).
  More chunks or several SSH connections are not faster (Python-bound). Cancel → resume continued from 940 MB;
  result byte-identical. S3 speed not measured (moto's server caps at ~18 MB/s, boto3's own downloader too).

### [x] 2.3 Copy to any destination
- Same `copy` for every pair: local→NAS/S3, NAS↔S3. Remote→remote streams through the server, no temp file. S3
  multipart upload.
- UI: destination picker over all connections.
- Done: local→NAS, NAS→S3, S3→local work and pass the integrity check.
- Built: `Storage.upload(path, size, modified) -> Upload` (`offset`, `part_path`, `write`, `commit`, `discard`,
  `close`) and `Storage.remove`. Local/SFTP: hidden part file, then rename (SFTP posix-rename, fsync if supported).
  S3: one request up to 8 MB, else multipart (4 parts in flight, Content-MD5 each, part size grows above 80 GB); a
  hidden marker object holds the upload id for resume; removing a marker aborts its upload. `copy` lists each
  destination folder once (skip/conflict/stale parts), stats only same-size files; S3 sources are stat'ed for exact
  dates (`list_dates_exact`). Size checked after commit, `verify` re-reads the copy; bad copies removed. Copying a
  folder into itself is refused. CLI destinations can be remote (trailing `/` = into folder). Server:
  `POST /api/jobs/copy` (`source`/`destination` = {connection or null, path}) replaces `/api/jobs/download`. UI: ⧉ on
  every row and the path bar; `CopyDialog` browses allowed folders and connections, remembers the last destination.
- Measured (local OpenSSH + moto server, idle machine): 3 GB local→NAS 330–357 MB/s, NAS→local 400 MB/s; cancel at
  1 GB → resume sent the remaining 2.2 GB only (NAS and S3), byte-identical. 0042 folder (559 MB) local→NAS→S3→local
  identical with dates kept; NAS→S3 141 MB/s, NAS→NAS 166 MB/s. Moto upload 130–173 MB/s (moto-bound). Reviewed on the real NAS; real S3 later. UI upload,
  cancel, resume, into-itself error and download checked in headless Chrome. Py3.10 tested.

### [ ] 2.4 Open remote datasets lazily (user request, before 1.9)
View, process and run pipelines on files on a NAS or S3 without copying them first. Only the bytes read are fetched.

#### [x] 2.4a NAS (SFTP)
- io: `storage=` on `open_dataset`, `open_sequence`, `inspect_hdf5`, `reference_frames` (duck-typed: an object with
  `open`/`list`, so io doesn't import storage). HDF5, TIFF (multi-page, sequences), PNG/JPG from file objects.
- storage: remote files read through a bounded block cache (small metadata reads don't each cost a round trip;
  large chunk reads go straight through, in parallel parts). Readers thread-safe under concurrent tile requests.
- Server/UI: remote files and sequences open from the browser like local ones. Preview, tiles, histogram, runs work;
  run output goes to server folders, `source` recorded as the URL (no credentials). References on the same
  connection (picker browses it), relative to the dataset's folder when inside it. Clear error if the connection is
  gone (e.g. after a server restart).
- Done: the 99 GB HDF5 and the 0042 sequence on the NAS (local sshd stand-in; the user checks the real NAS) open,
  scrub and process; a run with remote darks/flats reproduces from Python with `storage=`. Frame times measured.
- Built: io `FileStore` protocol + `storage=` on `open_dataset`, `open_sequence`, `inspect_hdf5`, `reference_files`/
  `reference_frames` (and the readers); remote TIFF is page-wise (no memmap). storage `RangeReader` is now a
  thread-safe block cache (256 KB × 64 per open file; reads ≥ 1 MB go straight through) instead of a 1 MB
  `BufferedReader` (which re-read whole ranges on every jump back). Server: `OpenRequest.connection`,
  `/api/inspect?connection=`, remote paths start with "/" (from the connection root), `OpenDataset.folder`/`storage`,
  references on the same connection, run record `storage` (URL) + `source`; remote listings openable with
  sequences; disconnect closes its datasets. UI: remote files/sequences open, 🔌 in the Dataset panel, reference
  picker browses the connection (returns "/…" paths), Save/Run dialogs start at the allowed folders.
- Measured (local OpenSSH stand-in, machine fully loaded by another user): 99 GB file inspect 0.38 s, open 0.6 s,
  new frame 0.3–0.6 s via API, UI arrow steps 81–330 ms; SFTP reads ~70 MB/s under load (parallel parts didn't
  help then; re-check on an idle machine). Remote flat field + median run = Python with `storage=` = Python on the
  local files (identical). Py3.10 tested. Reviewed.

#### [ ] 2.4b S3
- The same over S3 (range GETs), tested with moto. The user checks the real bucket when access works.
- Done: as 2.4a, on S3.

## Phase 3: Hosted deployment
- Docker (conda). GPU ops via CuPy with CPU parity tests.
- Sessions, job queue limits, cache limits. Server config file and log files. Verify on the Jetson.

## Phase 4: More formats and operations

### [x] 4.0 VTK legacy → HDF5 (user request, library only)
- io `pd_xray.io.vtk`: `open_vtk` (lazy `(z, y, x)`, memmap; `storage=` reads z-slices), `open_vtk_series` (folder
  or files → `(time, z, y, x)`, same grid required). Binary STRUCTURED_POINTS, one scalar field; others refused.
  HDF5 via `convert`. `sequence.find_files` shared with `open_sequence`.
- Done: real files (`~/tomo_simulation/data/external_simulation`, 700³ and 3200×160×800 float32) → HDF5 identical to
  a raw memmap, ~1 GB/s; 7-step series → one 9.6 GB 4D file in 10 s. Py3.10 tested.
  Reviewed by the user; released in v0.2.0.
- EDF, VTI.
- Histogram, line profile, ROI measurements, frame arithmetic.

## Phase 5: Tomography (user request, 2026-11-18)

New raw tomography scans (HDF5) from local folders, the NAS or S3, used like the radiography UI. Later steps are
defined with the user, one at a time.

### [x] 5.1 Entrance page and Tomography page
- Pages (react-router): `/` entrance (cards), `/radiography` (the previous UI, unchanged), `/tomography`.
- `Shell` (nav bar, status bar, job events, server info) shared by all pages; pages get it via `useShell()`.
- Tomography: file browser + selected scan shown; main area and side panel are placeholders.
- Server: unknown page paths (no extension, outside `/api`) return `index.html` (`FrontendFiles`).
- Done: pages switch, reload and bookmark; Radiography works as before; a scan is selectable on Tomography.
- Built: `frontend/src/Shell.tsx`, `pages/{Home,Radiography,Tomography}Page.tsx` (`App.tsx` → `RadiographyPage`).
  Leaving Radiography closes its dataset (state is not kept across pages). Checked in headless Chrome: links, direct
  load of `/tomography`, back button, unknown path → `/`, `pr_110` opens on both pages. Reviewed.

### [~] 5.2 Open tomography scans
- One HDF5 file per time step; frames in a file are angles. The new raw files' layout isn't known yet (user: assume,
  fix on errors): detect NXtomo (`image_key`) and Data Exchange; otherwise the user picks the datasets. Never guess.
- io `pd_xray.io.tomo`: `TomoLayout`, `detect_tomo_layout`, `open_tomo_scan` (projections/darks/flats/angles, scalar
  metadata), `open_tomo_series` (chosen files → lazy (time, angle, y, x); each file opened when first read, few kept
  open). `storage=` as elsewhere.
- Server: detect layout, open a series as a normal dataset (tiles, histogram), scan info per time step.
- UI: tick files in a folder (or click one) → open; time + angle sliders; scan info panel (angles, darks/flats,
  scalars); contrast/histogram. Left panel resizable (both pages).
- Done: synthetic NXtomo/DX/custom files (tests) and a large synthetic series open lazily and scrub; works over SFTP.
- Built: io `pd_xray.io.tomo` (`hdf5.read_h5` shared with `HDF5Dataset`); `TomoSeries.scan(t)` context keeps a file
  open while used, LRU-closes others (`max_open=4`). Server: `GET /api/tomo/layout`, `POST /api/tomo` (files in time
  order, optional layout; registers a normal dataset), `GET /api/datasets/{id}/tomo/{t}`. UI: `FileBrowser`
  `onOpenFiles` (tick boxes, Shift ranges, All/None/Open; non-HDF5 disabled), `TomoLayoutDialog`, `TomographyPage`
  (viewer, time/angle sliders, `DisplayPanel` without tone/dataset range, scan panel, reopen after server restart).
  Browser width: drag handle, CSS `--browser-width`, localStorage.
- Measured on synthetic NXtomo (3 × 2.1 GB, 500 × 1024 × 2048 uint16, 10 darks, 20 flats), idle machine: Python open
  29 ms, frame 4–7 ms; SFTP stand-in open 47 ms, frame 17–33 ms (new time step included); UI open → scan info 0.1 s,
  next time step's info 32 ms. Py3.10 tested. Real new files not tried yet (user reports errors).

### [~] 5.2a HDF5 contents page (user request: understand the new raw files)
- Page `/hdf5`: click an HDF5 file → full tree (groups, datasets, links, all attributes, small values). No viewer.
- Built: io `hdf5.hdf5_tree` → `HDF5Node` list (values ≤ 1000 elements, first 20 of longer 1D, links not followed,
  per-entry errors, ≤ 50 000 entries). Server `GET /api/hdf5/tree` (`file_at` helper shared with inspect and tomo
  layout). UI `Hdf5Page` (filter, expand all, distinct values/range), `FileBrowser` `onPickFile`. 2.1 GB file listed
  in 36 ms in the UI. Tested local + connection (test store); not tried on the real files.

### [~] 5.2b Survive HDF5 crashes (user: some files segfault and kill the server)
- Server `isolated.run_isolated`: first touch of an HDF5 file runs in a child (forkserver, readers preloaded): contents,
  inspect, tomo layout, test open (`probe_dataset`: structure + first frame; `probe_tomo`: + first dark/flat). Tomo:
  io `TomoSeries(check=)` runs the probe once per file before first open. Connection files: the child reads through a
  pipe served by the parent's open file. Child death → `HDF5CrashError` (400); other child errors → "Could not read
  …". `faulthandler` on in `pd-xray serve` and children (stack in the terminal).
- Found while testing: HDF5 references in values/attributes broke the listing (deepcopy) → shown as text.
- Measured: fuzzed copies of a test file: 3/200 real HDF5 segfaults, all reported, server alive. Child overhead
  ~40–70 ms per call (first call after start 0.5 s). Not covered: frame reads after the test open (in-process).

### [~] 5.2c Angles from another file (user: one angles file for the whole experiment; pick file + dataset)
- io `TomoLayout.angles_file` (same storage as the scans; angles must be 1D numbers, else `TomoLayoutError`).
  Server: `angles_file` checked like any file (roots/connection) and stored resolved. Isolation child can now read
  several files on a connection (pipe requests carry the path). UI: scan panel "Angles from" + Another file… (click
  in browser) → `AnglesDialog` (1D numeric, ✓ matching length) → reopen; choice kept for later opens on the same
  connection; Clear (detected layouts: re-detect). Headless Chrome checked locally; not tried over SFTP or on real files.

### [~] 5.2d File contents page (user: HDF5 page → general file inspector; JSON, txt, Markdown for now)
- `/contents` (nav "File contents"; `/hdf5` redirects). Server `GET /api/text` (txt/log/csv/json/md/markdown, first 5 MB,
  UTF-8 with replacement, refuses binary). UI `ContentsPage` + `contents/` views: `Hdf5View` (former page),
  `JsonView` (tree, filter, Expand/Collapse, formatted text, parse errors), `TextView` (wrap, find lines).
  `FileBrowser` `pickable`. Checked in headless Chrome (all kinds, 1200-item array, 20k-line log, invalid JSON).

### [~] 5.2e Tomograms across files (user: files hold a projection stream; tomograms span files)
- Example: 75 tomograms × 960 projections over 12 files × 6000 (`…_prj0` … `…_prj11`). io `TomoSeries` rewritten:
  files' projections in order = one sequence; tomogram t = t·P … t·P + P - 1; keywords `projections_per_tomogram`,
  `n_tomograms`, `tomograms`, `counts`; `parts(i)`, `angles(i)` (angles file per tomogram or whole sequence, else
  files' own joined); `scan(file)` now by file. Server: `POST /api/tomo/count` (isolated child counts all files,
  checks frame shape), `POST /api/tomo` + structure, tomogram info per time step. UI: `TomoStructureDialog` (P, count,
  list `0, 5, 10-20`; `tomograms.ts` + tests), tomogram panel ("Read from" files/ranges). Checked in headless Chrome on
  12 synthetic files (values = sequence index, also across a file boundary). Darks/flats from separate files: 5.3.

### [~] 5.3 Flat/dark correction (darks/flats in their own files)
- Discussed first (user): standard practice = (P − D)/(F − D) per projection like radiography; tomography adds
  separate reference scans, drift over long scans (before/after interpolation, air-region, dynamic eigen flats), −ln
  for reconstruction, rings from flat errors. User: refs at random intervals (usually before/after), same exposure/ROI;
  raw view now; absorption default, phase contrast later; keep separate from radiography; easy version first.
- Built: processing `pd_xray.processing.tomography.flat_field_correct` (transmission / absorption; separate from
  `operations.flat_field`). Server: `POST /api/datasets/{id}/tomo/correction` job: each reference file summed in the
  isolated child (`isolated.frame_sum`), means cached; result = new dataset (`map_frames` view, options
  `tomo_correction`). UI: `TomoCorrection.tsx` (panel + dataset dialog), browser tick bar "Use as darks/flats",
  Raw/Corrected switch with own contrast; reapplied after reopen. Fixed: `addJob` no longer replaces a newer job
  snapshot (instant jobs looked stuck). Checked in headless Chrome: T and −ln T exact on synthetic data.
- Not yet: interpolation between flat sets, cancel within a file, exporting corrected data, phase retrieval.
### [~] 5.3a Package split: `pd-xray-tomo` (user: tomography code in its own package for notebooks/other projects)
- New package `pd-xray-tomo` → `pd_xray.tomo` (core, io[hdf5]; reconstruction later): `scans` (from `io.tomo`, +
  `count_projections` from the server), `references` (`sum_frames`, `average_references`, from the server),
  `correction` (from `processing.tomography`). Not released before, so no old import paths kept.
- io: `hdf5` helpers made public for sibling packages (`h5py_module`, `to_python`, `dataset_attrs`, `checked_extent`;
  module `__all__`); `read_text` (from the server's /api/text). Server keeps only the web layer (isolated wrappers).
- Env files, mypy.ini, CLAUDE.md layout/dependency rule, READMEs, docs (`docs/tomo.md`; io/processing point there).
  `test_versions` now counts any number of packages and accepts extras with digits (`[hdf5]`).
- Checked: 130 tests on 3.12 and on 3.10 (non-editable installs); wheel builds; notebook-style script = UI result.
- `docs/tomo.md` rewritten as a scripts/notebooks guide (workflow, inspecting files, layouts, tomograms, references,
  correction, saving, NAS); every code block run on synthetic data. `flat_field_correct` now takes stacks and
  sinograms (references match the last axes).

### [~] 5.4 Sinogram view (one row across all angles)
- Also for checking the centre of rotation and rings before reconstruction.
- Real data (user, 2026-12-03): one ~100 KB file per tomogram, `/exchange/data` (960, 2016, 2016) uint16 = HDF5
  virtual dataset → `./_device_data/GigaFRoST/<scan>_prj.h5:/02-tomcat-gf/data` (relative source paths).
  Risks: missing source → HDF5 returns fill values silently (must check sources exist); file-object (SFTP) opens
  can't resolve sources. File contents page shows `stored_bytes=0` and doesn't flag virtual datasets yet.
  Sources: (80, 2016, 2016) uint16, chunks (2, 2016, 2016), uncompressed, 12 files per tomogram, written in parallel.
  Measured locally: sinogram `d[:, 1008, :]` 0.11 s vs one frame 0.004 s (only needed bytes read, not 7.8 GB).
- Decided (user): row chosen by dragging a line on the projection; one sinogram on demand (not all rows to disk);
  follows the Raw/Corrected switch; centre line in 5.5. Reading = existing `TomoSeries[t, :, y, :]` (no new reader).
- Built (user: BUILD): io `missing_virtual_sources` (relative names resolved next to the VDS file, as HDF5 does;
  checked). tomo: `TomoScan` refuses a VDS with missing sources, or opened through a connection (sources can't be
  found); `sinogram(projections, row, *, time, dark, flat, output)` (references' row). Server: `SinogramView` (axes
  time, row, y, x with y = angle, metadata `image_axes`; core needs image axes y, x), `POST
  /api/datasets/{id}/tomo/sinograms` for raw or corrected views, read per frame through the normal tile routes (no
  job: 0.1 s). UI: Projections/Sinogram switch, draggable row line (`Viewer` `rowLine`), time/row sliders, shares
  the source view's contrast. Docs: tomo.md, web_app.md, io.md, tomo README.
- Checked: 136 Python tests; headless Chrome on a synthetic VDS (960 × 256 × 512 over 12 source files): drag 128 →
  151, sinusoids continuous across all sources. User tests in `examples/sinogram.ipynb`.
- Not yet: File contents page doesn't flag virtual datasets; centre line (5.5).

### [~] 5.5 + 5.6 Single-tomogram reconstruction pipeline (user: BUILD; notebooks to test, scripts for long runs)

#### 5.5 One slice with CIL (notebook)
- Single tomogram first (not a time series). Data: parallel-beam synchrotron, 960 projections of 2016 × 2016 uint16.
- Corrected sinogram (−ln T) → CIL parallel geometry → FBP (ASTRA GPU). Check the GPU runs (CUDA, see D13).
- Centre of rotation: CIL `CentreOfRotationCorrector` (`xcorrelation` = 0°/flipped 180°, `image_sharpness`);
  compare with the acquisition config files; user checks the slices by eye. Never assume the frame centre.

#### 5.6 Whole volume in slabs (library)
- Slab = detector rows y0..y1 across all angles → slices y0..y1 → HDF5. Per row ≈ 7.7 MB sinogram + 16.3 MB slice
  (float32), so ~100–150 rows per 4 GB; measure. Read speed depends on HDF5 chunking: measure on real files.
- Progress callback + cancel token; never the whole tomogram in memory.
- Built: tomo `reconstruction` (CIL imported lazily, `MissingDependencyError` with the conda command):
  `acquisition_geometry` (ASTRA label order), `find_centre` (CIL `image_sharpness` with ASTRA, or `xcorrelation`),
  `reconstruct_slice` (FBP, ASTRA), `reconstruct_tomogram` (slabs of rows → HDF5 `volume` (z, y, x) float32, chunked
  per slice, attrs; `.partial` renamed at the end, deleted on error/cancel; refuses to overwrite). Angle unit is
  required. Centre = offset px from the detector centre, + = higher columns (checked by eye: axis col =
  (w − 1)/2 + offset). Script `examples/pd-xray-tomo/reconstruct.py`. Docs: tomo.md §8, installation.md, README.
- Env: CIL 26.0.0 + ASTRA 2.5.0 + matplotlib-base 3.11.2 (CIL's processors import matplotlib but conda doesn't
  pull it) added to `environment-dev.yml` (channel ccpi after conda-forge) and installed in pd-xray-dev; only
  additions, no pin changed. ASTRA CUDA 13.5 runtime works on driver 580 (D13 risk resolved).
- Checked: 3 tests (centre value/sign within 0.3 px, slice values, slabs = single slices, cancel leaves nothing);
  synthetic VDS: sharpness 4.69 px for true 4.5. Sharpness fails on detectors < ~128 px.
- Fixed 2026-12-03 (real data: sharpness failed, "requested tolerance (0.08 px)"): at 2016 px CIL's sharpness score
  alternates between whole/half-pixel offsets (interpolation), larger than the real dip, so its search fails at
  every binning, even noise-free. `find_centre` default is now `xcorrelation` with tolerance = one angle step
  (0 … 179.81° works; 0.3 px off at 115 counts); sharpness gets `smoothing`, `initial_binning` (σ 3, bin 4, range
  100 worked). Test with a 2016 px noisy phantom.
- Fixed 2026-12-03: CIL xcorrelation isn't normalised; the ~1.1 air baseline pulled it to ~0 px (2.5 -> 0.06 in a
  test). `find_centre` subtracts the sinogram's 1st percentile first (test added). Earlier real-data centres: redo.
- Built 2026-12-03: notebook `examples/pd-xray-tomo/reconstruction.ipynb` (report, centre checks, slice, filters,
  RingRemover test, volume, JSON summary); run end to end on a synthetic VDS file (256 px, ring, 0.32 open beam).
- Real data note: in air, projections are ~0.32 of the flats (172 vs 407 counts, dark 58), stable over the scan and
  flats; same 1 ms exposure per user. Cause unknown (beamline). Adds ~1.1 to absorption; air normalisation = option.
- Not yet: user's check on real data in a notebook; reading speed of a whole real tomogram; time series.

### [~] 5.7 Reconstruction quality sweep (user: WRITE; clean, sharp slices for segmentation of microstructures)

Goal: segmentation-ready volumes (low noise, sharp phase boundaries, no rings/zingers/rim) for the Al-Cu-Fe-Si
intermetallic network. Test in `examples/pd-xray-tomo/reconstruction_sweep.ipynb`, then move the chosen steps into
the library and `reconstruction.ipynb` / `reconstruct.py`. `reconstruction.ipynb` = reconstruct only, no testing.

Data facts (067_Al5CuFeSi_01_RT_LQ, 2026-12-04 run): 960 proj 11.34–191.22° (step 0.189°), 2016², 12-bit
(max 4095); open beam ~115 counts above dark (0.326 of flats, +2.1 % drift); dark 0/1, flat 0, projection 0 bad;
82 hot + 15 dead pixels; phase-contrast edge fringes; centre −1.81 px (mirror −1.76). FBP ram-lak: CNR ~2–3.
Beam polychromatic (FE filter 4 mm), pixel 1.1 µm, sample–detector 100 mm, exposure 0.995 ms, LuAG:Ce 50 µm, 10x.
Later tomograms of a series change with time: no averaging over tomograms.

Stages (each on/off, swept one at a time against `CHOSEN`, measured on fixed masks):
- A raw: frame selection; defect map (hot/weak/saturated/flat outliers) + zingers (> k Poisson σ from 3x3 median),
  3x3 median replacement. Sweep k = 8, 5, 3.
- B transmission: flux normalisation by air columns per projection (removes offset, drift, rim).
- C Paganin (CIL `PaganinProcessor`, verified = textbook filter to 1e-7): sweep width √α/pixel 0–8 px (energy
  unknown, so width not δ/β; δ/β = 300 at 30 keV ≈ 9 px).
- D rings: CIL `RingRemover` (decNum/wname/sigma), 4 settings; difference images.
- E sinogram edge padding 0–512 px (FBP rim).
- F FBP filters + cutoff; SIRT 50/200; FISTA-TV α = 0.03–0.3 α₀ (α₀ = ½‖Ax_FBP − b‖²/TV(x_FBP)), x ≥ 0.
- G slice denoising: Gaussian (baseline curve), median, NLM (h × estimated σ), TV-Chambolle.
- Metrics: noise σ (eroded matrix mask), CNR (bright phase vs matrix), edge σ (erf fit of ~5000 averaged profiles
  across reference boundaries), ring % of contrast, s/slice; Otsu previews; CNR vs edge σ trade-off plot per stage.
- Saves figures + all metrics + settings as JSON (`SAVE_RESULTS`).

First results (2026-12-04, row 1008, zoom 353:857 x 756:1260; centre −1.51 px after cleaning):
| Pipeline | CNR | edge σ px | s/slice |
|---|---|---|---|
| baseline (reconstruction.ipynb: FBP ram-lak) | 1.4 | 0.98 | 0.05 |
| Paganin 2 px + rings + Shepp-Logan (CHOSEN) | 8.6 | 1.60 | 0.2 |
| Paganin 3 px + Hann | 11.1 | 1.90 | 0.2 |
| CHOSEN + NLM h = 2σ (2D) | 12.7 | 1.44 | 2.5 |
| Paganin 2 px + FISTA-TV 0.1 α₀ (CPU TV) | 20.2 | 1.24 | 57–66 |
| Paganin 1 px + FISTA-TV 0.1 α₀ | 13.0 | 0.92 | 60 |
- Paganin dominates (CNR ×5 at 2 px); best 2–3 px, wider only blurs. SIRT worse than TV. Ring defaults safe;
  decNum 6/db25/σ 3 removes signal. Defects/zingers/flux/padding: no change in the zoom (Paganin smooths spikes).
- User: the alumina tube + SiC crucible always fit the FOV horizontally (longer than the FOV vertically), so edge
  columns are air: the 0.33 ratio is a real flats/projections mismatch (left 0.325 vs right 0.335 at row 1008;
  0.307–0.335 over rows). User: Paganin 3 px sharpest, 5 px segments cleaner; FBP filters look alike; TV looks
  unnatural but segments well; CHOSEN still shows rings and a bright centre.
- Fixed: NLM/TV denoising strength from the matrix noise (skimage `estimate_sigma` underestimates correlated noise).

Second round (2026-12-04/05, user: BUILD):
- Centre: `"mirror"` method (default), −1.71…−1.77 px over the height: no tilt, −1.74 for the volume.
- Library `pd_xray.tomo.preprocessing` (`Corrections`, `prepare_block`, defects, zingers, flux, CIL Paganin,
  rings, padding); slabs equal one block (tested). 152 tests.
- Central disc = detector row bands (952–953, 1006–1009, 1062–1063, 1078; 5–8 %, projections only): found by
  `find_projection_defects`, filled by `fill_defects`. Ask the beamline about them.
- Full corrected volume, 660 s: settings in docs/tomo.md "Default reconstruction", script
  `examples/pd-xray-tomo/reconstruct_corrected.py`. Left: axis streak, weak horizontal texture.
- User: "Use CIL, never invent the wheel" → Paganin = CIL wrapper (CIL odd-size shift bug worked around).
  Home-made, kept for now: mirror centre, `find_projection_defects`, `fill_defects`, threaded median.
- Viewing: napari 0.10 + PyQt6 (dev env), `view_volumes.py`; over `ssh -X` too slow (user); VNC untested.
- User: no reduced-voxel copies as data (`bin_volume.py` = quick look only); keep full resolution, chunk well.
- Open: Paganin 3 vs 5 px; algotom stripes; HQ scan (2000 angles); segmentation (simple, then nnU-Net, own env).

### [~] 5.7a Read from Synology, read/write S3 (user: first step of the reconstruction work)
- `reconstruction.ipynb` = step-by-step reconstruction of a time series with the 5.7 sweep values; tasks below
  are added to it one by one.
- Had: storage SFTP/S3 read, S3 write, `copy`; `storage=` in io/tomo. Missing: the beamline's virtual datasets
  through a connection (refused; angles would read as 0; nested VDS segfaults HDF5).
- Built: io `pd_xray.io.virtual` (`VirtualDataset`, `resolve_virtual`, `VirtualSourceError`): sources opened from
  the same storage, nested + interleaved + unlimited mappings; used by `open_dataset`, `open_tomo_scan`, angles;
  `hdf5_tree` doesn't show VDS values over a connection. Writing to S3 = local HDF5 + `copy`.
- Tests: VDS reads = HDF5's local reads; TOMCAT-like nested tomogram over SFTP (sshd stand-in) and S3 (moto).
  Real 067 file through a storage = direct read (row, frame, angles, darks, flats). Real NAS/S3: user checks.
- New notebook `examples/pd-xray-tomo/reconstruction_series.ipynb` (user: code only, no markdown): NAS
  connection, list tomograms (`<folder>/<folder>.h5`), open one, frame/sinogram/dark/flat. Smoke-tested with
  `LocalStorage` on 067; real NAS: user fills HOST/USER/ROOT/EXPERIMENT.
- Notebook: first 5 projections (shared colour limits); darks/flats per frame (histograms, mean, std, saturated,
  histogram distance, pattern rms vs median frame); off = mean change > 2 % or pattern rms > 2× median. 067:
  darks 0, 1 and flat 0 off (as found in 5.7); projection 0 visibly darker. Real NAS: sinogram row took 20.6 s
  (960 small reads in sequence); parallel source reads later (user: exploration stage first).
- Notebook reconstruction, step by step (5.7 defaults; omits projection 0, darks 0–1, flat 0): references, defects
  + row bands, `Corrections`, block of rows → defects/zingers → T → flux → −ln / Paganin (= `prepare_block`
  exactly) → rings → centre (mirror, sweep) → plain vs corrected slice → `reconstruct_tomogram` (96-row test slab
  by default) → xy/xz/yz. Locally on 067: centre −1.68 px at row 1008.
- Padding test (copy: `reconstruction_series_padding.ipynb`, original untouched): pad T by 256 px at the start
  (edge / air T = 1) before Paganin, rings, FBP. RMS change vs current, of contrast: inner 0.06 / 0.09 %, rim
  0.10 / 0.28 %, outside the sample 1.0 / 1.4 % → negligible inside the sample (as 5.8 stage E found).
- User: keep padding before FBP only. Notebook steps 13–17: full volume (`{EXPERIMENT}_full.h5`, 2016³ float32,
  `voxel_size_um`/`element_size_um` = 1.1, `source`); one read pass (30 s locally) → full-res xz/yz + 4× binned
  copy; 2D xy/xz/yz in µm, outside `RADIUS_UM` (None: field of view) removed; 3D cut-away = own NumPy ray cast
  (first hit, face shading; matplotlib 3D mis-sorts polygons), 2 views, ~30 s.

### [~] 5.7b Volume storage on S3 (user: before 5.10; lazy reads for viewing, time series)
- Tests 2026-12-06 (067 volume): uint16 (scale/offset) error 2.7e-8 vs noise 2.8e-5; Blosc zstd5 shuffle best
  (11.8 GB/tomogram vs 33 GB float32; gzip 14.3). S3 model (25 ms + 100 MB/s per request): xy slice HDF5 15.7 s
  (h5py serial) vs Zarr 1.07 s (16 parallel), xz 4.0 vs 0.28 s; ½ level 0.28 / 0.07 s.
- Plan: OME-Zarr (Zarr v2 format), (t, z, y, x), chunks (1, 128³), uint16 + scale/offset, Blosc zstd5 shuffle,
  ½–⅛ levels, written slab by slab (128 rows) straight to S3; raw stays on Synology. ~13.5 GB/tomogram with levels.
- Dependency (to confirm): zarr 2.18.3 + numcodecs 0.13.1, the last for Python 3.10 / NumPy 1.26 (zarr 3: ≥ 3.11,
  3.1+: NumPy ≥ 2). numcodecs 0.13.1 has no aarch64 wheel on PyPI (Jetson: conda-forge or build).
- User: S3 needs more permissions → Synology (SFTP) for now, same layout; S3 later. napari removed (needs zarr 3).
- Built (option A, no zarr dependency): io `pd_xray.io.omezarr` (`OmeZarrWriter` slab by slab, levels on the fly,
  chunks written once in parallel through any `upload` storage or local disk; `open_omezarr` lazy parallel reads,
  `values()`); extra `[zarr]` = numcodecs >=0.13.1,<0.17; zarr 3.1.5 in dev env for tests only. Tests: round trip,
  levels, indexing vs NumPy, zarr-python reads it, SFTP stand-in. Local 067: 127 s, 13 GB, 4690 files, error ≤ ½
  step. Notebook steps 18–19: write to Synology, read back, compare (user runs; I don't touch Synology/S3).
- User 2026-12-06: write + read-back on Synology works.
- 2026-12-09: notebook steps 20–23 (S3): connect (keys via getpass or ~/.aws profile), write same store to S3,
  chunk count per level + MB/s, read back vs local (≤ ½ step), slice/chunk/tile timings, `open_volume_series`
  (= Volumes page path), web UI connection values. Ran on moto + synthetic volume; real bucket: user.

### [~] 5.7c Series reconstruction pipeline (user: notebook → package, config/YAML, dry run, overnight runs)
- Built: tomo `pipeline` (`SeriesConfig`, `plan_series` dry run, `reconstruct_series`), `previews`
  (`render_cutaway` NumPy port, `outside_cylinder`), `cli` (`pd-xray-tomo reconstruct CONFIG [--dry-run] [--log]`).
  Example: `examples/pd-xray-tomo/reconstruct_series.yaml` (067 values). Every data-changing value is required.
- Per tomogram n of a continuous scan: projections n·P…(n+1)·P−1, then `projections_used`; references and bad
  pixels once; row bands + mirror centre per tomogram (or fixed); slabs → `reconstruct_rows` → `OmeZarrWriter`;
  previews (3 xy, xz, yz float32 TIFF with NaN outside, one 3D RGB TIFF). Value range fixed per series (given,
  from the resumed store, or measured on the first tomogram). time_steps "start:step:stop" stop included, 0-based.
- Resume: `OmeZarrWriter(resume=True)` keeps finished steps; `finish(t, info)` stores per-step info ("steps").
- Existing store (2026-12-06): continued only with the same tomograms (`tomograms` attr = time_steps), shape and
  value range; otherwise the run and dry run stop before writing (bug fixed: same-count other time_steps used to be
  skipped as done and relabelled). Dry run "Existing:" line says kept / to do / REPLACED (overwrite), preview clashes;
  size counts only tomograms to do. More time steps → another zarr_path. Open: grow one store per scan instead?
- Dry run: shapes, angle span per tomogram (warns if not n·180°), output exists/resume, size vs free space
  (`Storage.free_space`, new: local disk usage, SFTP statvfs, else None), RAM, benchmark slab → time estimate.
- Decisions to confirm: tomo extra `[pipeline]` (io[tiff,zarr], storage[sftp,s3], pyyaml) + console script; only
  the CLI imports `pd_xray.storage` (library stays storage-agnostic). Write time estimated as = read speed.
- User 2026-12-06: `projections_per_tomogram` shown as 960 in the example; darks/flats from other files/folders
  (`dark_files`, `flat_files`, `dark_dataset`, `flat_dataset`; default: in the scan file). Built + tested.
- Open: slab edges change slices ≤ 3e-5 (0.2× noise) via Paganin's finite row margin (wider margin would fix);
  free space over Synology SFTP untested (may say "unknown"); write-time estimate assumes write = read speed;
  decisions above (extra `[pipeline]`, `Storage.free_space`, writer `resume`/`finish(info)`) await user OK.
- Viewing: done in 5.11 (Volumes page; per-step info shown per tomogram).
- Local 067 (local storage both ways): dry run 43 s, centre −1.68 px (= notebook), estimate 9 min/tomogram.
- 2026-12-09 user: testing done, reconstruct more series. Built `examples/pd-xray-tomo/explore_series.ipynb`
  (WRITE/BUILD): explore a scan, suggest every config value with its reason, write YAML (`CONFIG_OUT`), dry run.
  Uses the run's own steps, incl. privates `pipeline._open/_references/_corrections/_measure_range`,
  `cli._open_storage` (public API change would need user OK). Rules: P from mean angle step (or restarts);
  frame slices drop off frames at start/end; air = 1st-percentile smoothed T/air flux ≥ 0.95 and level ≥ 0.95;
  projections_used = positions off in ≥ half the survey; zinger_k = smallest k with Gaussian false rate ≤ 1e-6;
  Paganin = best CNR/edge width (start value kept if within 5 %); centre fixed if survey spread ≤ 0.5 px;
  value_range = union of 3 tomograms' measured ranges. Tested on 067 ×3 (VDS stand-in, local): suggestions =
  5.7 values (air 3:52/1960:2013 vs 5:50/2004:2013), dry run ready; ~5 min locally. Real NAS: user.

### [~] 5.8 Crop to the sample, full-resolution chunked output (user step 1)
- 2026-12-05 sweep stage E (user: CODE): CIL `Padder` (edge / linear_ramp), detector crop to the sample's
  columns (CIL `Slicer`), sample-only `ImageGeometry`. Row 1030, sample 1.8 mm at (1045, 990) px (by eye):
  padding changes nothing on the full detector (air at the edges); crop keeps 1755/2016 columns, differs from full
  by 1.9 % of contrast unpadded, 1.1–1.3 % padded; sample square = 69 % of voxels, identical values (2e-7).
- Reconstruct only the sample: user gives sample diameter (mm) + pixel size (µm) → smaller CIL `ImageGeometry`
  (sample is ~60 px off-axis: also its centre). Losing some edge is OK.
- Write full resolution in 3D chunks (e.g. 64³–128³, compressed?) so xz/yz and remote reads are fast; check Fiji.

### [ ] 5.9 Default reconstruction parameters (user step 2)
- The 5.7 settings become the defaults (library + `reconstruct.py` options, config file per scan). User studies
  them first (docs/tomo.md table).

### [ ] 5.10 Automated pipeline (user step 3)
- Synology → reconstruct → S3, with `pd_xray.storage`; job per tomogram, logs, resumable.

### [x] 5.11 Volume viewer in our frontend (user step 4)
- 2D first: xy, xz, yz slices with sliders, served from the chunked volumes.
- User 2026-12-06: own frontend (not third party); layout chosen by the user (one plane or all); several stores = one
  series by tomogram number; 3D = server-rendered cut-away; used on a workstation over a port forward.
- Built: io `OmeZarrVolume(cache=)` (`ChunkCache` protocol: decoded chunks in the server's LRU); tomo `volumes`
  (`VolumeSeries`/`open_volume_series`: finished steps only, sorted by tomogram, duplicate/shape errors, `info(t)`);
  server `VolumePlane` datasets (frame axes time, slice) whose levels/tiles read the stored levels directly (tiles:
  only their chunks), stats/histogram on the ⅛ level; `POST/GET/DELETE /api/volumes`, `GET …/cutaway.png`
  (`render_cutaway`, level ≤ 320 voxels, step 1.0; ~3–6 s, cached). Frontend: Volumes page, browser .zarr ticking,
  row line label (xy position on xz/yz, draggable).
- Checked: tests (io cache, series, API); headless Chrome on synthetic 3 × 512 × 1024² in two local stores: open,
  time, slices, layout ~0.3 s each, 3D render 2.8–3.4 s, no console errors. Not tried over SFTP or on real data.
- User OK 2026-12-09. Open: speed over the NAS (full-resolution tiles read 16 chunks each; cache size); no
  crosshair on xy for x/y; D14 public API addition (`cache`, `ChunkCache`) awaits explicit OK.

### [~] 5.13 Zarr store for ML and labelling (user 2026-12-09, after a Zarr review)
- Review (067, 256 rows): 128³ patch 7–9 ms (1–8 chunks); full xy slice 71 ms local but 256 chunks (~790 MB from
  the NAS; then cached). 3D patches/2D crops good for ML; random whole slices poor. Compression 0.74 (low ~8 bits are
  noise: σ ≈ 296 raw steps).
- 5.13a fork-safe reading [~]: a volume or storage opened before a fork (PyTorch DataLoader workers) hung in the child
  (thread pool / SFTP loop thread copied without threads; boto3 client shared). Fixed: io `OmeZarrVolume`, storage
  `SFTPStorage`, `S3Storage` start their own threads/loop/connection/client in a new process (pid check). Tests fail
  without the fix. Real store: 4 forked workers, 200 random 128³ patches, 2.1 ms/patch.
- 5.13b one store per scan [ ]: time axis = every tomogram of the scan (t = tomogram number), created at full
  length; runs fill any tomograms (1,3,5 then 2,4,6). Must not slow reading.
- 5.13c labels: port of ~/pd_labeller (PyQt, PNG+JSON masks) into the web UI, through pd_xray (Synology/S3).
  User 2026-12-09: inside the volume store (OME-Zarr `labels/<name>/0`, (t, z, y, x) uint8, chunks (1, 1, Y, X):
  one file per labelled xy slice); xy only; new Labelling page; 0 = not labelled, classes 1–255.
  Rounding: not now (keep in mind). Steps:
  - 5.13c-1 core [~]: io labels in the store, server API, page: classes (add, rename, colour, lock), brush, eraser,
    polygon, flood fill, magic wand, undo, show/hide, opacity, save/load, labelled-slice list.
    Built: io `LabelClass`, `OmeZarrLabels`, `open_labels` (missing set: FileNotFoundError); tomo `labels.SeriesLabels`
    (series t → store, created on first save) + `VolumeSeries.location`; processing `similar_region` (skimage
    flood); server `/api/volumes/{id}/labels/{name}[/classes|/{t}/{z}]`, `/region` (masks gzip both ways);
    frontend Labelling page, `LabelOverlay` (canvas over OpenSeadragon), `labels.ts` (tested), `IndexSlider` shared.
    Checked: tests; headless Chrome on real 067 (2016²): open 7.7 s, wand 0.4 s, save 0.24 s, reload shows the mask,
    zarr-python reads it. Class removal added 2026-12-09 (`remove_class`: pixels → 0 or merged into another class in every saved
    slice, then the class goes; UI × with choice). Not done: crop (old tool), page-switch guard (only tab close warns).
  - 5.13c-2 [~]: pre-annotation (Otsu, multi-Otsu, watershed) + cleanup (morphology), on the server (processing).
    Built: processing `otsu_thresholds`, `intensity_bands`, `clean_labels` (remove_small, fill_holes, erode, dilate,
    open, close, split = watershed lines; only to 0 or into 0, classes never swap); server `/thresholds`, `/bands`,
    `/clean`; frontend `AutoLabelPanel` (bands → classes, threshold sliders, preview, Apply/Discard, cleanup on
    preview or labels). Changes from the old tool: real values (not display-adjusted), N bands each → class or none
    (old: lowest band always none), watershed = split touching (old one equalled a threshold). Checked: tests; real
    067: find + preview 0.5 s, threshold move 0.5 s, cleanup 0.3 s. Limit: air/crucible fall in a phase's band.
  - 5.13c-3 [ ]: export (nnU-Net v2; 0 → ignore label).
- Open: rounding coarser than now (user: unsure about IMC detail); stale levels after overwrite (VolumeSeries probes
  levels); resume replaces attributes, no voxel check; overlap slab writes with reconstruction; spawn (not fork)
  workers can't pickle volumes/storages.

### [ ] 5.12 Time series (user step 5; main goal: temporal changes)
- Reconstruct every tomogram of a series with the same settings; time slider in the viewer; no averaging over time.

## Backlog
3D views, Zarr/remote-friendly layout, segmentation/dendrite analysis, auth, reconstruction on Jetson / in the UI.

## Open decisions

| # | Decision | Step | Leaning |
|---|----------|------|---------|
| D12 | Test targets: NAS host/folder, S3 provider (AWS/MinIO/Synology/…) and bucket | 2.1 | User provides |

## Decisions log

- 2026-12-06: Volumes stored as OME-Zarr (Zarr v2), uint16 + scale/offset, 128³ chunks, Blosc zstd, ½–⅛ levels;
  written by our own code on numcodecs (zarr-python 3 needs Python ≥ 3.11). Synology now, S3 when permitted.

- 2026-10-23: Same repo, new branch, `pd_xray` name. Legacy code is reference only.
- 2026-10-23: Five pip packages in the `pd_xray` namespace. Heavy dependencies are optional extras.
- 2026-10-23: Conda + pip. `uv` dropped.
- 2026-10-23: FastAPI backend. TypeScript frontend bundled into the server package.
- 2026-10-23: Phase 1 is local 2D/time-series data: TIFF, PNG, JPG, HDF5.
- 2026-10-23: HDF5 datasets are auto-discovered and the user picks one. The user can supply the structure.
- 2026-10-23: EDF/VTI kept (Phase 4). Zarr deferred.
- 2026-10-23: Synology NAS via NFS or SFTP.
- 2026-10-23: Hosted on the internal network, ≤ 5 users, Docker, GPU. Auth deferred.
- 2026-10-23: GPU is optional. CPU is the reference.
- 2026-10-23: British spelling, 120-char lines, ruff + mypy, focused tests.
- 2026-10-24: `numpy==1.26.4` to match the Jetson Orin AGX. Dependencies must support it and aarch64. Python ≤ 3.12.
- 2026-10-24: D1: Jetson uses system Python 3.10.12, so code supports 3.10–3.12. Dev envs use 3.12, and ruff/mypy target
  3.10.
- 2026-10-24: Synthetic data generator skipped for now. Develop against `data/pr_110_proj_0040.h5`.
- 2026-10-24: HDF5 before TIFF (1.2/1.3). Format deps are io extras: `[hdf5]` h5py 3.16.0 + hdf5plugin 7.1.0,
  `[tiff]` tifffile 2025.5.10 (last release supporting py3.10 and NumPy 1.x). Env files pin exact versions.
- 2026-10-24: Broken HDF5 extents are trimmed to the written chunks, and missing frames are reported (not hidden).
- 2026-10-24: File sequences moved into 1.3. Flat/dark correction moved into 1.4, with user-selected dark/flat files.
- 2026-10-24: TIFF orientation tag is recorded in metadata, not applied.
- 2026-10-24: Pillow 12.3.0 (`[png]`, last py3.10 release). Conversions keep values and histograms. Unavoidable
  scaling is linear with one global range, and the mapping is stored.
- 2026-10-24: Short, direct markdown. Simple code that reuses existing libraries.
- 2026-10-25: D3: first ops as listed in 1.4. scipy + scikit-image + PyYAML are required processing deps.
- 2026-10-25: D2: YAML pipeline files. Processing works on frame iterables; callers read/write with io.
- 2026-10-25: Pipelines work in float32. Output dtype/scaling is chosen at write time (1.8).
- 2026-10-25: D4: WebSocket for job progress. D5: server-rendered 8-bit tiles first, API open to raw 16-bit.
  D7: jobs run in a thread pool.
- 2026-10-25: Server deps: fastapi 0.142.2 (conda `fastapi-core`), uvicorn 0.54.0, websockets 16.1.1 (last py3.10
  line). httpx 0.28.1 for tests only.
- 2026-10-25: D6: React + OpenSeadragon, plain React + CSS (no UI kit or state library). Reliability first, then speed.
  Mature lines pinned: Node 24 LTS (conda-forge, dev env only), React 19.2, OpenSeadragon 6.1.1, Vite 7.3, TypeScript
  5.9.3, Vitest 4.1. Built assets ship in pd-xray-server, so users never need Node.
- 2026-10-25: Colour maps are built-in 256-entry tables in the server (grey, inverted grey, viridis, magma, inferno,
  cividis, ImageJ fire). No matplotlib.
- 2026-10-25: Frontend formatter: Prettier 3.9.9, defaults with width 120.
- 2026-10-25: References (dark/flat): a folder (all image files directly in it) or one or more files; every frame found
  is averaged (mean). Relative paths resolve against the dataset's folder.
- 2026-10-25: Preview is exact, at full resolution (user didn't choose; recommended option). Outdated previews are
  cancelled.
- 2026-10-25: D8: a cancelled run deletes its partial output.
- 2026-10-25: D10: saved pipelines store reference paths, so the YAML file reproduces the run. Paths inside the
  dataset folder are saved relative to it (the same file then works on other scans with the same layout), others
  absolute.
- 2026-10-25: 1.7a added before 1.8: tone adjustments both as display setting and pipeline step; step output in the
  black..white range; highlights/shadows per pixel (no local masks); histogram of the frame on screen, editable.
- 2026-10-25: Phase 2 (2.1 access, 2.2 download, 2.3 any-to-any copy) before 1.8/1.9. Remote dataset opening is 2.4.
- 2026-10-25: Credentials per browser, in server memory only (lost on restart). Connection settings without secrets
  are remembered.
- 2026-10-25: Libraries: fastest option. S3: boto3 (parallel multipart transfers). SFTP: decided by benchmark (D11).
- 2026-10-25: D11: asyncssh 2.24.0 for SFTP (local OpenSSH, 1 GB: 359 vs 288 MB/s whole file, 372 vs 131 MB/s 10 MB
  range reads vs paramiko). boto3 1.43.114 for S3. moto 5.2.4 for S3 tests (dev only); SFTP tests use asyncssh's server.
- 2026-10-25: Server connections need their own credentials (password/key, access keys); the server account's SSH
  keys, agent and AWS credentials are never used. Unknown host keys are shown to the user to trust (fingerprint).
- 2026-10-25: 2.2 checks: size always, plus S3's stored MD5 when it is a plain MD5; optional SHA-256 `verify`.
  Identical files (size + mtime) are skipped; different ones stop the copy unless overwrite. UI downloads go anywhere
  inside the allowed folders. Copies keep the source mtime. Part files are kept on cancel (resume), unlike D8.
- 2026-10-25: Built UI (`pd-xray-server/.../static/`) is committed (no longer ignored), so users need no Node; rebuild
  and commit it after frontend changes. README is short (quick start, web app); details in `docs/` (installation,
  web app, io, processing, storage, core, development). Verified from a clean copy with a new conda env.
- 2026-10-25: History scan: no credentials ever committed; one old notebook version (commit 99a1f5b, on main) shows a
  real S3 endpoint/bucket/prefix and a file list (repo is public); user decides on purging. Added data ignore rules
  and nbstripout 0.9.1 (dev env; `.gitattributes`, required filter, install once per clone).
- 2026-10-26: 2.3: S3 uploads store the source date as object metadata `mtime` (rclone-compatible), so repeated copies
  skip identical files. Cancelled S3 uploads keep their parts (marker object) for resuming. One "Copy to…" (⧉) for
  local and remote rows. Tested with local stand-ins (sshd, moto); user checks real NAS/S3 (D12).
- 2026-10-26: 1.8: runs write float32 by default, or uint16/uint8 scaled from a value range (default: the processed
  view's Min/Max; clipped; mapping in `value_scaling`). Pipelines save/load as YAML in the allowed folders; every run
  also writes `<output>.pipeline.yaml` (pipeline + provenance). `pd_xray.io.reference_frames` loads references for
  Python and the server alike. Outputs go to server folders only (copy to NAS/S3 with ⧉ afterwards).
- 2026-10-26: 1.8 reviewed. 2.4 (lazy remote datasets) moved before 1.9, split into 2.4a NAS and 2.4b S3 (S3 later:
  access issue). io takes `storage=` (duck-typed open/list; no storage import). Remote datasets' references live on
  the same connection (relative to the dataset's folder when inside it).
- 2026-10-27: v0.2.0 for 4.0: all five packages bumped (minor = new feature), per the same-version rule (D9).
- 2026-10-27: VTK legacy reader in io (4.0, user request): `open_vtk`/`open_vtk_series` only, not in `open_dataset`
  (web app doesn't list `.vtk`). Native-endian values. Series stacked to 4D (time, z, y, x). Only binary
  STRUCTURED_POINTS with one scalar field. NumPy only, no extra.
- 2026-11-18: 5.3a: sixth package `pd-xray-tomo` (`pd_xray.tomo`) for everything tomography-specific (user request);
  dependency direction core ← storage, io, processing ← tomo ← server. Same version/pinning rule (D9).
- 2026-11-18: 5.3: tomography flat/dark correction kept apart from radiography (own module, endpoint, panel). One
  averaged dark and flat (mean) from user-chosen files; corrected view is a separate dataset (raw untouched).
- 2026-11-18: 5.2e: tomograms are cut from the files' joined projection stream (P per tomogram, user-given; files in
  natural order). Selection typed as a list (`0, 5, 10-20`). Counting all files at open (in the isolated child)
  instead of assuming equal files. Darks/flats are in separate files (user) → with 5.3.
- 2026-11-18: 5.2d: Markdown shown as plain text (user: no markdown/sanitiser dependency); JSON as a collapsible
  tree. Text files capped at 5 MB in the UI. Only .txt/.log/.csv/.json/.md/.markdown for now (CSV as plain text).
- 2026-11-18: 5.2c: user's angles are in one separate HDF5 file for all time steps; user picks file + dataset (no
  name matching). Kept in the page for later opens on the same connection (visible, Clear).
- 2026-11-18: 5.2b: segfaults can't be caught in-process → first touch of each HDF5 file in a child process
  (multiprocessing forkserver, stdlib). Frame reads stay in-process (speed); the test open reads the first frame.
- 2026-11-18: 5.2a: user's real files gave errors in 5.2; user asked for an HDF5 contents page first (lists
  everything, no visualisation). Page `/hdf5`, nav "HDF5 contents". Small datasets' values shown (≤ 1000 elements).
- 2026-11-18: 5.2: new raw files' layout unknown (user: don't inspect, assume and fix on errors). NXtomo and Data
  Exchange detected, else the user picks datasets. User chooses which time-step files to open (experiments ~500 GB,
  files ~2 GB); files read lazily. First view: projections + scan info; flat-field toggle (5.3) and sinogram (5.4)
  as separate steps. File browser resizable on all pages.
- 2026-11-18: Tomography work starts (Phase 5). Entrance page + pages "Radiography" (previous UI) and "Tomography".
  Routing with react-router 7.18.5 (mature v7 line; v8 only 5 months old), clean URLs; the server falls back to
  index.html for page paths. Tomography first shows the layout and file browser only.
- 2026-10-26: 2.4a reviewed. D9: releases are GitHub Release wheels installed with `--find-links` (no PyPI for
  now). Packages require their siblings at the same minor version (`~=`). imagecodecs pinned to 2026.8.16: every
  release allowing NumPy 1.x needs c-blosc2 2.x, which conflicts with hdf5plugin 7.1.0; conda-forge's build runs on
  NumPy 1.26 (pip check warns, documented).
- 2026-12-03: D13 reconstruction with CIL 26.0.0 + astra-toolbox 2.5.0 (CUDA), conda-forge + ccpi channels, in
  `environment-dev.yml` only, x86 only (Jetson later). Not in any `pyproject.toml` (CIL is not on PyPI);
  `pd_xray.tomo` imports CIL lazily with an "install with conda" error. No server/UI reconstruction. Dry-run solve
  kept all our pins (numpy 1.26.4, scipy 1.15.2, h5py 3.16.0, scikit-image 0.25.2); it picked cuda-version 13.5 on
  driver 580 (CUDA 13.0): untested, pin `cuda-version=13.0` if ASTRA fails.
- 2026-12-06: D14 volume viewer in our frontend (user), reusing the dataset/tile machinery: each plane is a dataset
  (`VolumePlane`); stored OME-Zarr levels replace the server's halving for them. Chunk cache through an optional
  `cache` argument (public API addition in `pd_xray.io.omezarr`, `ChunkCache`). New `pd_xray.tomo.volumes`. 3D:
  server-rendered cut-away (no new frontend dependency); interactive 3D (vtk.js) later if wanted.
