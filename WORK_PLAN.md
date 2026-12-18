# WORK_PLAN.md

`[ ]` todo · `[~]` in progress / awaiting user review · `[x]` done and accepted. One step at a time, in order; don't
build ahead. Resolve a step's open decisions before starting it. Record decisions in the log below.

## Current

Phase 5 (tomography). Latest: 5.13a (fork-safe reading for ML) built; 5.13c-1 (labelling page) and 5.13c-2
(auto-label) built, all awaiting review. 5.11 (Volumes page) and 5.1 accepted. 5.7c series pipeline ran on a real
series (user OK pending on its decisions + D14). **Next step: the user chooses** (5.8, 5.12, 5.13b, …). D15 (`install.py`, aarch64/DGX Spark) built, awaiting
review + an x86 run of `install.py` and the IPP comparison test.

Awaiting user OK: 5.7c decisions (`[pipeline]` extra, `Storage.free_space`, writer `resume`/`finish(info)`), D14
(`cache`/`ChunkCache` public API), 5.13c reviews. Left from Phase 1/2: colleague install + Jetson (1.9); 2.4b (S3)
and real-NAS/S3 checks (need bucket access, D12).

## Reference facts

### Sample data (untracked, in `data/`)
- `pr_110_proj_0040.h5` (104 MB): datasets `projections`, `projections_E`, each (500, 512, 512) float32
  (angle, Y, X), gzip-4. Primary dev file.
- `MG36212_1_0091_narrowfov_000000.h5` (99 GB): `narrowfov`, uint16, 2304×4096. Broken extent (claims ~8.9e18
  frames; 5598 chunks to frame 5615; 18 missing frames read as 0). Large-file benchmark.
- `24_I20231030_1/0042/0042__NNNNNN_img.tif`: 13 single-frame TIFFs (darks in `dar/`, flats in `flat/`), uint16
  12-bit, 2101×5120, orientation tag 3. `0042_img_multipage.tif` = same frames as one multi-page TIFF.
- `labelled_data/imagesTr/*.tif`: 2D TIFFs + label TIFFs (legacy segmentation).

### Environment gotchas
- `numpy==1.26.4` pins everything (Jetson Orin AGX, linux-aarch64). Deps must support NumPy 1.26, Python 3.10–3.12,
  aarch64. Jetson = system Python 3.10.12; dev env = 3.12; ruff/mypy target 3.10.
- CIL 26.0.0 + astra-toolbox 2.5.0 (CUDA): not in any `pyproject.toml` (CIL not on PyPI); set up by `install.py`
  (D15). x86: conda `ccpi` channel (also listed in `environment-dev.yml`). aarch64: no conda CIL → built from the
  source tarball (`SETUPTOOLS_SCM_PRETEND_VERSION`), without Intel IPP → `cil.recon.FBP` refuses to run;
  `reconstruction._cil_fbp` subclasses it with SciPy filtering (`_filter_rows`). Unpinned cuda-version picks 13.5 on
  driver 580 → `install.py` pins `cuda-version` to the driver's `__cuda`. DGX Spark (GB10, sm_121, driver 580, CUDA
  13.0): conda-forge `libastra cuda13.0` works.
- `imagecodecs=2026.8.16` pinned in both env files (newer needs c-blosc2 2.x, clashes with hdf5plugin 7.1.0;
  conda-forge build runs on NumPy 1.26, pip check warns — documented).
- `ipykernel=7.4.0` in both env files (notebooks; not a package dependency). 7.4 needs Python ≥ 3.11: Jetson pip
  line uses 7.3.0.
- cryptography ≥ 51 deprecates DSA; asyncssh (2.24.x) names it at import. `sftp._asyncssh()` ignores that warning
  (test: `test_import_is_quiet`). Not pinning cryptography: it is a security library.
- Releases = GitHub Release wheels via `--find-links` (no PyPI). Siblings pinned `~=` same minor version.
- Built UI (`pd-xray-server/.../static/`) is committed; rebuild + commit after frontend changes. nbstripout filter
  required (install once per clone).

### Reconstruction data facts (synchrotron, parallel beam, 960 proj, 2016², 12-bit)
- 067_Al5CuFeSi_01_RT_LQ (2026-12-04): 11.34–191.22° (step 0.189°); open beam ~0.326 of flats (+2.1 % drift);
  dark 0/1, flat 0, projection 0 bad; 82 hot + 15 dead px; phase-contrast fringes; centre −1.74 px (mirror).
  Pixel 1.1 µm, sample–detector 100 mm, exposure ~1 ms, LuAG:Ce 50 µm 10×, FE filter 4 mm, beam polychromatic.
- Central disc artefact = detector row bands (projections only); found by `find_projection_defects`, filled by
  `fill_defects`. Ask the beamline about them.
- Default reconstruction = Paganin ~2–3 px + rings + Shepp-Logan FBP + 256 px edge pad; settings in docs/tomo.md
  "Default reconstruction". Paganin dominates CNR; SIRT worse than TV; TV segments well but looks unnatural.

## Done and accepted

- **Phase 0**: package skeletons, environments, sample data.
- **Phase 1 (local files in web UI)**: 1.1 core · 1.2 io Dataset+HDF5 · 1.3 TIFF/PNG/JPG/sequences/writers/convert ·
  1.4 processing (ops + YAML pipelines) · 1.5 server (files/inspect/tiles/jobs) · 1.6 frontend (browser/viewer/status)
  · 1.7 processing panel + 1.7a tone & histogram · 1.8 pipeline save & run. [~] 1.9 packaging (v0.1.0/v0.2.0 out;
  left: colleague + Jetson install).
- **Phase 2 (remote storage)**: 2.1 connect/browse (local, SFTP, S3) · 2.2 download · 2.3 any-to-any copy ·
  [~] 2.4a open remote datasets over SFTP (reviewed). [ ] 2.4b S3 (needs bucket access).
- **Phase 4**: [x] 4.0 VTK legacy → HDF5 (io; released v0.2.0). Later: EDF, VTI; histogram, line profile, ROI,
  frame arithmetic.
- **Phase 5**: [x] 5.1 entrance + pages · [x] 5.11 Volumes page (xy/xz/yz + 3D cut-away; several stores = one series).

## In progress / awaiting review ([~])

- **Viewer resolution level (Volumes)**: side-panel Resolution: Auto (by zoom) or one fixed pyramid level, listed
  from the opened data. Viewer `View.level`; `shownLevels` keeps full-res image coordinates. Other pages: later.
  Built + unit-tested; **not yet tried in the browser on real data**.
- **5.2–5.2e open tomography scans**: open HDF5 projection series, cut into tomograms across files; layout detect
  (NXtomo/DX) or user-picks; HDF5 contents page (`/contents`); isolated child process for crash-prone HDF5; angles
  from a separate file; tomograms span files. Built + headless-tested on synthetic; **real new files not fully tried**.
- **5.3 / 5.3a flat/dark correction + `pd-xray-tomo` package**: transmission / −ln T correction (separate from
  radiography); tomography code split into `pd_xray.tomo`. Not yet: flat interpolation before/after, phase retrieval,
  cancel within a file, export corrected data.
- **5.4 sinogram view**: row dragged on the projection → one sinogram on demand; follows Raw/Corrected. Not yet: File
  contents page doesn't flag virtual datasets.
- **5.5 / 5.6 single-tomogram reconstruction (CIL/ASTRA)**: `find_centre` (mirror default, xcorrelation, sharpness),
  `reconstruct_slice`, `reconstruct_tomogram` (slabs → HDF5). Centre = offset px from detector centre. Notebook
  `reconstruction.ipynb`, script `reconstruct.py`. Not yet: real-data notebook check, whole-tomogram read speed.
- **5.7 quality sweep**: `pd_xray.tomo.preprocessing` (`Corrections`, `prepare_block`, defects, zingers, flux, Paganin,
  rings, padding). `reconstruction_sweep.ipynb`. Open: Paganin 3 vs 5 px; algotom stripes; HQ (2000-angle) scan;
  segmentation.
  - **5.7a** read from Synology / read-write S3: `pd_xray.io.virtual` (VDS over a connection). Writing to S3 =
    local HDF5 + copy. `explore_series.ipynb` (suggest config from a scan).
  - **5.7b** volume storage: `pd_xray.io.omezarr` (`OmeZarrWriter`/`open_omezarr`; extra `[zarr]` = numcodecs;
    zarr-python 3 dev-only for tests). OME-Zarr v2, (t,z,y,x), 128³ chunks, uint16 scale/offset, Blosc zstd, ½–⅛
    levels. Synology works; real S3 = user.
  - **5.7d** S3 in the series run [~]: `{type: s3}` in a config asks for endpoint, bucket, folder (unless given) and
    keys (unless `profile`); dry run prints them. `explore_series.ipynb` asks both storages at the start.
    `S3Storage` retries SignatureDoesNotMatch 3× (1/2/4 s; rare false rejections stopped a run after 20 tomograms on
    Ceph); S3 errors name the operation and file.
  - **5.7c** series pipeline: tomo `pipeline` (`SeriesConfig`, `plan_series` dry run, `reconstruct_series`),
    `previews`, `cli` (`pd-xray-tomo reconstruct CONFIG [--dry-run] [--log]`). Open: grow one store per scan (vs new
    zarr_path for new time steps); slab-edge Paganin margin ≤ 3e-5; SFTP free-space may be unknown; decisions await OK.
- **5.13 Zarr store for ML & labelling**:
  - **5.13a** fork-safe reading [~]: volumes/storages restart threads/loop/clients after a fork (pid check).
  - **5.13c-1** labelling core [~]: labels in the store (OME-Zarr `labels/<name>/0`, (t,z,y,x) uint8); Labelling page
    (classes, brush/eraser/polygon/flood/wand, undo, save/load). Not done: crop tool, page-switch guard.
  - **5.13c-2** auto-label [~]: Otsu/multi-Otsu/watershed + morphology cleanup on the server. Limit: air/crucible
    fall in a phase's band.
  - Open: coarser rounding (IMC detail?); stale levels after overwrite; resume doesn't voxel-check; spawn workers
    can't pickle volumes/storages.
- **5.14 raw → reconstruction showcase** [~]: `pd_xray.tomo.stages` (`STAGES`, `correction_stages`,
  `projection_stages`, `sinogram_stages`): every preprocessing stage, same code as `prepare_block` (shared generator
  `_correction_steps`; `reconstruct_rows` block reading split into `_read_block`). Notebook
  `examples/pd-xray-tomo/raw_to_reconstruction.ipynb`: data folder + reference folder + time steps + angle + row,
  corrections from a series YAML; figures, `stages.h5` cache, histograms over time, MP4 videos. Real rampdown run by
  user; slices untested here (no GPU on this box).

## Todo ([ ])

- **2.4b** S3 lazy datasets (moto-tested; real bucket when access works).
- **Phase 3 hosted deployment**: Docker (conda), GPU ops via CuPy with CPU parity, sessions, job/cache limits, config
  + log files, verify on Jetson.
- **5.8** crop to sample + full-res 3D-chunked output (user step 1): smaller CIL `ImageGeometry` from sample
  diameter; write 64³–128³ chunks; check Fiji.
- **5.9** make 5.7 settings the defaults (user step 2).
- **5.10** automated pipeline (user step 3): Synology → reconstruct → S3; job per tomogram, logs, resumable.
- **5.12** time series (user step 5, main goal): reconstruct every tomogram, same settings, time slider, no averaging.
- **5.13b** one store per scan: time axis = every tomogram, created full length, runs fill tomograms.
- **5.13c-4** trained auto-label (ilastik-style pixel classifier): BUILT, awaiting user test.
  `pd_xray.processing.trainable` (`train_segmenter`/`segment_from_labels`/`TrainableSegmenter`/`FeatureConfig`):
  `skimage.feature.multiscale_basic_features` (intensity+edges+texture, sigma 1–16) + sklearn RandomForest, trained on
  the current slice's non-zero labels (scribbles) → predicts the whole slice. Server `POST …/volumes/{id}/segment`
  (scribble mask gzip in, predicted mask gzip out, threadpool); UI "Segment from my labels" in `AutoLabelPanel`
  (preview → Apply/Discard like the Otsu pre-annotation). Resolved: scikit-learn is the `[ml]` extra of
  pd-xray-processing (server depends on `[ml]`; added to both env files, pinned 1.6.1); 2D features; trained per
  request on the current slice only; model not persisted; synchronous (no job yet). Still open: "start from previous
  slice", retrain-loop UX, training across slices/3D, keeping a model to run on the whole volume, background job +
  progress, `min_proba` exposure.
- **5.13c-3** export (nnU-Net v2; 0 = ignore label).
- **Backlog**: 3D views, segmentation/dendrite analysis, auth, reconstruction on Jetson / in the UI.

## Open decisions

- **D12**: real test targets — NAS host/folder, S3 provider + bucket (user provides).
- **Awaiting user OK**: 5.7c (`[pipeline]` extra; `Storage.free_space`; writer `resume`/`finish(info)`); D14
  (`cache` / `ChunkCache` public API in `pd_xray.io.omezarr`; new `pd_xray.tomo.volumes`).
- **Publishing (repo is public)**: an old notebook version (commit 99a1f5b, main) shows a real S3
  endpoint/bucket/prefix + file list. No credentials ever committed. **User to decide on purging history.**

## Decisions log (compressed; newest first)

- 2026-12-18: Fixed display level = OpenSeadragon min/maxLevel pinned + custom `getLevelScale` (no server change).
- 2026-12-17: RECON_PLAN Gate 0 closed: noise + view aliasing dominate (rings ~1 %); legacy flux normalisation
  dropped, ring removal kept, Paganin ≤ 1.5 px for IMCs; Phase 1.2 and Phase 2 skipped; next Phase 1.3/1.4.
- 2026-12-15: No air in the 4D field of view (alumina tube in SiC). Phase 0 compares flux normalisation off vs the legacy
  crucible-column one; measurement region = fitted sample circle (see `RECON_PLAN.md`). Library unchanged until Gate 0.
- 2026-12-15: 4D reconstruction work now follows `RECON_PLAN.md` (phases 0-4, gates; segmentation/tracking
  later). No TomoPy (unmaintained). Algotom, PyTorch: dev env only. Phase 0 = `examples/pd-xray-tomo/recon_phase0/`.
- 2026-12-13: 5.14: stage data in the library (tomo), all rendering (matplotlib, video) in the notebook. MP4 via
  `imageio-ffmpeg` 0.6.0, dev env only (pip; bundles ffmpeg, aarch64 wheel exists). Notebook shows every correction
  stage from raw to FBP over time.

- 2026-12-12: 5.13c-4 BUILT: random-forest pixel classifier trained on the user's labels, to speed up labelling
  (Otsu bands can't separate IMCs/dendrites by texture/shape). New dep scikit-learn as pd-xray-processing `[ml]` extra
  (server depends on it; env files pinned 1.6.1). nnU-Net (5.13c-3) later, once enough slices exist.

- 2026-12-11: D15 two stdlib-only scripts at repo root + shared `_setup_common.py` (colours, questions, spinner,
  conda/env lookup): `install.py` (asks Standard/Developer + reconstruction, shows a plan, logs to
  `~/.cache/pd-xray/install.log`) and `run.py` (picks a pd_xray env, opens an activated bash/zsh; warns if none).
  `install.py` details: finds conda or
  installs Miniforge, detects platform + driver CUDA, builds env from `environment*.yml` + CIL/ASTRA (conda or
  source), checks a GPU FBP, writes `<env>/etc/pd-xray-setup.json`; re-run asks "update?" (default no), `--update`
  skips the question. No GPU / Jetson → no reconstruction. SciPy FBP filtering only where CIL lacks IPP (x86
  unchanged); `test_scipy_filtering_matches_cil_ipp` checks equality on x86. Tested on DGX Spark (aarch64): dev +
  user modes, 202 tests pass.
- 2026-12-13: "Save the slice" export on all four viewer pages (Radiography/Tomography/Volumes/Labelling). New public
  endpoints `GET /api/datasets/{id}/frames/{frame}/image.{png|tiff}` (png = rendered 8-bit view as on screen, tiff =
  raw data values, native dtype / float32 processed; not cached) and `POST /api/volumes/{id}/mask-image.{png|tiff}`
  (label mask = raw class indices). Front end `SaveSlice.tsx` + `download.ts`. Ad-hoc user request, not a plan step.
  CAVEAT (noted, not blocking): these were added without the usual public-API sign-off — OK for now because the
  server isn't on a public network, but revisit before any hosted/multi-user deployment.
- 2026-12-06: Volumes = OME-Zarr v2, uint16 scale/offset, 128³ chunks, Blosc zstd, ½–⅛ levels, written on numcodecs
  (not zarr-python 3: needs py ≥ 3.11). D14: Volumes viewer reuses dataset/tile machinery (each plane a `VolumePlane`,
  stored levels replace server halving); chunk cache via optional `cache`; 3D = server-rendered cut-away.
- 2026-12-03: D13 reconstruction = CIL 26.0.0 + astra-toolbox 2.5.0 (CUDA), ccpi channel, dev env only, x86 only,
  lazy import, no server/UI reconstruction (see Environment gotchas).
- 2026-11-18: Phase 5 start. Pages Entrance/Radiography/Tomography (react-router 7, server falls back to index.html).
  5.2: layout unknown — detect NXtomo/DX else user-picks, don't guess; user chooses which ~2 GB time-step files to
  open, read lazily. 5.2a HDF5 contents page. 5.2b first touch of each HDF5 file in a forkserver child (segfaults
  uncatchable in-process); frame reads stay in-process. 5.2c angles in one separate file, user picks file+dataset.
  5.2d Markdown as plain text (no sanitiser dep), JSON as tree, 5 MB UI cap. 5.2e tomograms cut from joined
  projection stream (P per tomogram), darks/flats in separate files. 5.3 tomography correction kept apart from
  radiography (own module/endpoint/panel); one mean dark + flat; corrected view is a separate dataset.
  5.3a sixth package `pd-xray-tomo` for all tomography code (core ← storage,io,processing ← tomo ← server).
- 2026-10-27: v0.2.0 for 4.0 (all five packages bumped, same-version rule D9). VTK reader io-only (`open_vtk`,
  `open_vtk_series`), not in `open_dataset`; binary STRUCTURED_POINTS + one scalar field; NumPy only.
- 2026-10-26: 2.4a reviewed; 2.4 moved before 1.9, split NAS (2.4a) / S3 (2.4b). io takes `storage=` (duck-typed,
  no storage import). D9: releases = Release wheels via `--find-links`, siblings `~=` minor. imagecodecs pinned (see
  gotchas). 2.3: S3 stores source mtime as object metadata; cancelled uploads keep parts for resume. 1.8: runs write
  float32 default or scaled uint16/uint8; `<output>.pipeline.yaml` records pipeline + provenance; outputs to server
  folders only.
- 2026-10-25: Phase 2 (2.1–2.3) before 1.8/1.9. Credentials per browser, server memory only; server never uses its
  own SSH/AWS creds; unknown host keys shown to trust. D11: asyncssh (SFTP) + boto3 (S3), moto for S3 tests.
  Copy checks: size always + S3 MD5 when plain, optional SHA-256; skip identical, stop on different unless overwrite;
  keep source mtime; part files kept on cancel. D4 WebSocket progress; D5 server-rendered 8-bit tiles; D7 thread-pool
  jobs. D6 React + OpenSeadragon, plain CSS, built assets shipped (no Node for users). D8 cancelled run deletes
  partial output. D10 pipelines store reference paths (relative inside dataset folder). 1.7a tone as display setting
  + pipeline step. Colour maps = built-in 256-entry tables (no matplotlib). History scan: no creds committed (but see
  Publishing note); added data-ignore rules + nbstripout.
- 2026-10-24: numpy 1.26.4 + aarch64 + py 3.10–3.12 (D1). HDF5 before TIFF; format deps are io extras (`[hdf5]`
  h5py+hdf5plugin, `[tiff]` tifffile, `[png]` Pillow). Broken HDF5 extents trimmed, missing frames reported. TIFF
  orientation recorded not applied. Conversions keep values; unavoidable scaling linear with stored mapping.
- 2026-10-23: New branch, `pd_xray` name, legacy = reference only. Five (now six) pip packages in `pd_xray`
  namespace, heavy deps as extras. Conda + pip (no uv). FastAPI + TypeScript frontend bundled in server. Phase 1 =
  local 2D/time-series (TIFF/PNG/JPG/HDF5). HDF5 datasets auto-discovered, user may supply structure. GPU optional,
  CPU is reference. British spelling, 120 cols, ruff + mypy, focused tests. Synology via NFS/SFTP. Hosted later
  (≤ 5 users, Docker, GPU, auth deferred).
