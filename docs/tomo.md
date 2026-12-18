# `pd_xray.tomo`: tomography in scripts and notebooks

Raw tomography scans in HDF5: projections spread over files and cut into tomograms (time steps), angles, dark/flat
references, flat/dark correction, sinograms and reconstruction (section 8). Everything reads lazily: only the frames you
index are read, so a 500 GB experiment opens in milliseconds.

Package `pd-xray-tomo` (pulls `pd-xray-core` and `pd-xray-io[hdf5]`). Separate from radiography
(`pd_xray.processing`). The web app's Tomography page uses exactly these functions.

```bash
pip install -e ./packages/pd-xray-tomo          # from a clone (the dev environment already has it)
```

## 1. The whole workflow

An experiment of 75 tomograms × 960 projections, stored in 12 files `…_prj0.h5` … `…_prj11.h5` (6000 projections
each), with darks and flats in their own files and one angles file:

```python
import re
from dataclasses import replace
from pathlib import Path

from pd_xray.tomo import average_references, count_projections, flat_field_correct, open_tomo_series

exp = Path("/data/experiment/scan")
number = lambda p: int(re.search(r"prj(\d+)", p.name).group(1))        # prj2 before prj10
files = sorted(exp.glob("*_prj*.h5"), key=number)

layout, counts, frame, dtype = count_projections(files)    # structure only: projections per file, (y, x), dtype
layout = replace(layout, angles="rot/theta", angles_file=str(exp / "angles.h5"))   # optional: angles elsewhere

dark = average_references(sorted(exp.glob("darks/*.h5")), "exchange/data", frame)    # float32 (y, x)
flat = average_references(sorted(exp.glob("flats/*.h5")), "exchange/data", frame)

with open_tomo_series(files, layout, projections_per_tomogram=960, tomograms=[0, 10, 20], counts=counts) as series:
    print(series.shape, series.axes)                       # (3, 960, y, x) ('time', 'angle', 'y', 'x')
    raw = series[1, 100]                                   # tomogram 10, projection 100: (y, x) uint16
    t = flat_field_correct(raw, dark, flat)                # transmission, float32
    a = flat_field_correct(raw, dark, flat, "absorption")  # -ln T, for reconstruction
    angles, unit = series.angles(1)                        # 960 angles of tomogram 10
```

The sections below explain each step.

## 2. Look inside a file first

When a file's layout is unknown, list it (structure, attributes, small values; large datasets aren't read):

```python
from pd_xray.io.hdf5 import hdf5_tree, inspect_hdf5
from pd_xray.tomo import detect_tomo_layout

for node in hdf5_tree(files[0]):
    print(node.name, node.kind, node.shape, node.dtype, node.value if node.value is not None else "")

print([(d.name, d.shape) for d in inspect_hdf5(files[0]) if d.is_image])   # image datasets only
print(detect_tomo_layout(files[0]))      # TomoLayout(...) for NXtomo / Data Exchange, else None
```

The web app's **File contents** page shows the same listing.

## 3. Layouts: where the data are in a file

`TomoLayout` names the datasets (paths inside the file):

| Field | Meaning |
|---|---|
| `data` | Projections, 3D (frame, y, x). Required. |
| `image_key` | NXtomo frame types of `data`: 0 projection, 1 flat, 2 dark (others skipped). |
| `darks`, `flats` | 3D darks/flats stored in the same file, apart from `data`. |
| `angles` | 1D rotation angles. |
| `angles_file` | Read `angles` from this other HDF5 file (one for the whole experiment). |

```python
from pd_xray.tomo import TomoLayout

TomoLayout(data="exchange/data")                                          # projections only
TomoLayout(data="scan/proj", darks="scan/dark", flats="scan/flat", angles="scan/omega")
TomoLayout(data="exchange/data", angles="rot/theta", angles_file="/data/exp/angles.h5")
```

- Detected automatically (pass `layout=None`): **NXtomo** (`…/instrument/detector/data` + `…/image_key`, angles
  `…/sample/rotation_angle`) and **Data Exchange** (`exchange/data`, `data_dark`, `data_white`, `theta`). If neither
  (or both) fit, `TomoLayoutError` asks for a layout. Nothing is guessed.
- Angles: in a series, an angles file may hold one value per projection of a tomogram (used for every tomogram) or
  one per projection of the whole sequence (cut per tomogram). A count that fits neither gives a warning and no
  angles. Units are as stored (`series.angles(i)` returns them).

## 4. Tomograms from files

The projections of all files, in file order, form one sequence. Tomogram *t* is projections *t·P* … *t·P + P − 1*
(P = `projections_per_tomogram`), so a tomogram can continue into the next file.

```python
layout, counts, frame, dtype = count_projections(files)     # optional, but avoids counting twice
series = open_tomo_series(
    files,                           # in sequence order (sort numerically, see section 1)
    layout,                          # None: detected in the first file
    projections_per_tomogram=960,    # P. Default: projections in one file (each file = one tomogram)
    n_tomograms=75,                  # default: all whole tomograms that fit (leftover projections: a warning)
    tomograms=[0, 5, *range(10, 21)],# which to put on the time axis, by number. Default: all
    counts=counts,                   # projections per file; default: each file is opened once to count
)
```

Indexing (axes `time, angle, y, x`; the time index is the position in `tomograms`, not the tomogram number):

```python
series[0, 100]              # one projection (y, x), native dtype (usually uint16)
series[2]                   # one whole tomogram (960, y, x): reads 960 frames
series[2, :, 500]           # sinogram of row 500: (960, x)
series[2, ::10, 200:800]    # every 10th projection, rows 200–799
series[:, 0]                # projection 0 of every chosen tomogram: (n, y, x)
series.tomograms            # [0, 5, 10, …]: the tomogram number of each time index
series.parts(2)             # [TomogramPart(file=1, start=3600, stop=4560)]: where it is read from
series.angles(2)            # (angles, unit) or (None, None)
series.warnings             # e.g. "240 projections after tomogram 74 are not used."
with series.scan(0) as scan:            # file 0 itself (a TomoScan)
    scan.scalars                        # single values stored in it: {"…/incident_energy": (19.5, "keV"), …}
series.close()                          # or use `with open_tomo_series(...) as series:`
```

- Files are opened when first needed; at most `max_open=4` stay open. Every file must have the first one's frame
  shape and dtype, and the counted number of projections (else `TomoLayoutError` when read).
- One file on its own: `open_tomo_scan(path, layout)` gives `scan.projections` (angle, y, x), `scan.darks`,
  `scan.flats`, `scan.angles`, `scan.angles_unit`, `scan.scalars`, `scan.warnings`.

## 5. Darks, flats and correction

Darks and flats are separate files, independent of the projection files (any number of files and frames, taken
before, after or during the experiment). All their frames are averaged into one dark D and one flat F:

```python
dark = average_references(dark_files, "exchange/data", frame)           # float32 (y, x); frame: check the size
flat = average_references(flat_files, "exchange/data_white", frame, progress=lambda p: print(p.message))

t = flat_field_correct(raw, dark, flat)                 # T = (P − D) / (F − D)
a = flat_field_correct(raw, dark, flat, "absorption")   # −ln T (T clipped at 1e-6)
t = flat_field_correct(raw, None, flat)                 # no darks: P / F
```

- Pixels where F ≤ D (dead or unlit) are 0 in both outputs. Output is float32.
- `sum_frames(file, dataset, frame)` gives one file's (sum, count), to combine references yourself, e.g. to weight
  flats taken before and after differently.
- Interpolating between flat sets, air-region normalisation and phase retrieval are not built yet.

A whole tomogram at once (the references apply to the last axes):

```python
tomogram = flat_field_correct(series[2], dark, flat)                       # (960, y, x)
```

### Sinograms

A sinogram is one detector row of every projection of a tomogram, (angle, x). `sinogram` reads only that row and,
given the references, corrects it with their same row:

```python
from pd_xray.tomo import sinogram

raw = sinogram(series, 500, time=2)                                        # (960, x), native dtype
a = sinogram(series, 500, time=2, dark=dark, flat=flat, output="absorption")   # float32
with open_tomo_scan("tomo_0001.h5") as scan:                               # one file: no `time`
    s = sinogram(scan.projections, 500, dark=dark, flat=flat)
```

Measured on a local real tomogram (960 × 2016 × 2016 uint16, uncompressed): 0.11 s per sinogram.

## 6. A corrected dataset, and saving it

`map_frames` makes a lazy corrected view (frames are corrected when read); `convert` writes it:

```python
from pd_xray.io import convert, map_frames

corrected = map_frames(series, lambda p: flat_field_correct(p, dark, flat, "absorption"), workers=8)
corrected[0, 100]                                          # corrected on the fly, float32
show = lambda p: print(f"\r{p.message} {p.current}/{p.total}", end="")   # one updating line
convert(corrected, "out/absorption.h5", frames=[0, 1], progress=show)    # time steps 0 and 1 → HDF5 (float32)
convert(corrected, "out/absorption.tif", frames=0)                       # one tomogram → multi-page TIFF
```

`frames` picks time indices (default: all chosen tomograms, which can be large). The raw files are never changed.

### Virtual datasets (one small file per tomogram)

A file can hold no data itself: its dataset is an HDF5 *virtual dataset* pointing at other files (e.g.
`./sources/…_prj.h5`). HDF5 looks for those next to the file, and reads parts it can't find as 0
**without an error**. `pd_xray.tomo` therefore checks first and raises `TomoLayoutError` naming the missing files.
In io: `missing_virtual_sources(h5_dataset, file_path)`.

Through a NAS/S3 connection (`storage=`), HDF5 can't find the sources itself (and crashes on nested ones), so
`pd_xray.io.virtual.VirtualDataset` opens them from the same storage, also nested ones (TOMCAT: tomogram file →
`_prj.h5` → one `_prjN.h5` per writer, frames interleaved). Missing sources raise `VirtualSourceError`.

## 7. Files on the NAS or S3

Every function takes `storage=` (paths are then in that storage); only the bytes needed are fetched. One tomogram
file (virtual datasets, see above):

```python
from pd_xray.storage import S3Storage, SFTPStorage, LocalStorage, copy

nas = SFTPStorage("nas.lab", "alice", root="/volume1/xray")  # SSH key/agent, or password=
with open_tomo_scan("scan/scan.h5", storage=nas) as scan:
    sino = scan.projections[:, 1030]  # reads only that row of every frame

# Writing to S3: HDF5 writes locally, then copy (multipart, resumable, size-checked).
s3 = S3Storage("bucket", endpoint_url="https://s3.lab", profile="lab")
copy(LocalStorage("/data/recon"), "volume.h5", s3, "recon/volume.h5", verify=True)
```

Projections spread over files (time series):

```python
from pd_xray.storage import SFTPStorage

nas = SFTPStorage("nas.lab", "alice", root="/volume1/xray")
files = sorted((e.path for e in nas.list("experiment/scan/projections") if "_prj" in e.name),
               key=lambda p: int(re.search(r"prj(\d+)", p).group(1)))
layout, counts, frame, dtype = count_projections(files, storage=nas)
series = open_tomo_series(files, layout, nas, projections_per_tomogram=960, counts=counts)
dark = average_references(dark_files, "exchange/data", frame, storage=nas)
```

See [storage.md](storage.md) for SFTP/S3 options. Over SFTP a projection takes tens of milliseconds; reading a whole
tomogram (960 frames of ~4 MB) reads ~4 GB, so prefer few tomograms or a region (`series[t, :, 200:800]`).

## 8. Reconstruction (CIL, GPU)

Parallel-beam FBP with [CIL](https://tomographicimaging.github.io/CIL/) and its ASTRA GPU backend. Workflow: find and
check the centre in a notebook, then reconstruct the whole tomogram from a script.

CIL is not on PyPI: `python3 install.py` installs it (conda on x86, built from source on aarch64). By hand on x86:

```bash
conda install -c conda-forge -c ccpi cil=26.0.0 astra-toolbox=2.5.0 matplotlib-base
```

Without it, the reconstruction functions raise `MissingDependencyError` with that command; everything else works.

**Conventions.** Angles are one per projection, and you always state their unit (`"degree"` or `"radian"`). The
centre of rotation is an *offset in pixels from the detector centre*, positive towards higher columns:
axis column = (width − 1) / 2 + offset. Results are attenuation per pixel, float32.

```python
from pd_xray.tomo import (Corrections, find_centre, find_defects, find_projection_defects, mean_frames,
                          open_tomo_scan, prepare_block, reconstruct_slice, reconstruct_tomogram)

with open_tomo_scan("scan_tomo.h5") as scan:          # one tomogram; for a series pass `time=t` below
    dark, read_noise = mean_frames(scan.darks, slice(2, None))       # mean + temporal std; skip bad first frames
    flat, _ = mean_frames(scan.flats, slice(1, None))
    angles = scan.angles                                            # check their unit first!
    defects = find_defects(dark, flat, detector_max=4095)           # hot, dead, saturated, flat outliers
    defects |= find_projection_defects(scan.projections, dark, flat, select=slice(1, None))  # bands of rows, ~1 min
    corrections = Corrections(
        defects=defects, zinger_k=5.0, read_noise=read_noise,
        air_columns=(slice(5, 50), slice(2004, 2013)),              # air at every angle, both edges
        paganin_px=3.0, rings={"decNum": 4, "wname": "db10", "sigma": 1.5}, pad=256)

    # centre: average ~32 rows (Paganin off) for a clean sinogram
    plain = Corrections(air_columns=corrections.air_columns)
    block, _ = prepare_block(scan.projections[1:, 992:1024], dark[992:1024], flat[992:1024], plain)
    offset = find_centre(block.mean(axis=1), angles[1:], "degree")  # mirror method
    # check by eye: for o in (offset - 2, offset, offset + 2): plt.imshow(reconstruct_slice(s, angles, "degree", o))

    reconstruct_tomogram(scan.projections, "volume.h5", angles, "degree", flat=flat, dark=dark,
                         centre_offset=offset, corrections=corrections, projections_used=slice(1, None),
                         filter="shepp-logan", slab_rows=96, progress=lambda p: print(p.message))
```

- **`find_centre` methods.** `"mirror"` (default, NumPy) minimises the RMS difference between up to 16 projection
  pairs ~180° apart, one mirrored about the trial axis; insensitive to a baseline. On the real data (32-row averages
  over the height) it gave −1.71 … −1.77 px where `"xcorrelation"` scattered from −1.9 to −1.0: no axis tilt.
  `"xcorrelation"` (CIL) cross-correlates the first projection with the mirrored one closest to 180°; its
  correlation isn't normalised, so `find_centre` subtracts the sinogram's 1st percentile first. Both need a pair
  within `angle_tolerance` of 180° (default: two angle steps). `"sharpness"` (CIL) reconstructs the slice at many
  offsets and keeps the sharpest; on ~2000 px detectors its score jumps between whole and half-pixel offsets, so
  CIL's search fails or ends far off (if needed: `smoothing=3, initial_binning=4, search_range=100`). Always check
  the result by eye: a wrong centre turns small features into half-arcs.
- **Preprocessing (`Corrections`, all off by default)**, in this order (`prepare_block`):
  1. `defects` (bool frame) are filled by linear interpolation between the good rows above and below
     (`fill_defects`), in projections and references. `find_defects`: hot dark, weak beam, saturated flat, flat
     outliers. `find_projection_defects`: detector rows that read differently in projections than in flats (same
     at every angle, so a sinogram stripe hundreds of columns wide that ring filters can't remove; FBP makes it a
     disc on the axis). On the TOMCAT data: rows 952–953, 1006–1009, 1062–1063 over the central columns, 5–8 %.
     Zingers (`zinger_k` Poisson σ from the 3x3 median, + `read_noise`) are replaced by the 3x3 median.
  2. T = (P − D) / (F − D).
  3. `air_columns`: each projection divided by its mean T there (air → 1; removes the flats/projections mismatch and
     its drift).
  4. `paganin_px`: CIL `PaganinProcessor` (filter only, 1/(1 + w²k²), w in pixels) on T, then −ln
     (`paganin_filter`). Around CIL: frames padded with edge values (CIL pads zeros) to an even size (CIL's
     frequency grid shifts odd sizes by ~0.5 px), T clipped before the log (CIL's full retrieval gives NaN there),
     projections split over threads. Else −ln T. CIL draws a tqdm bar per call: set `TQDM_DISABLE=1` in scripts.
  5. `rings`: CIL `RingRemover` on each sinogram (`remove_rings`). 6. `pad`: edge padding before FBP.
- **`reconstruct_tomogram`** reconstructs `slab_rows` rows at a time (`reconstruct_rows` does one slab in memory),
  reading `row_margin(corrections)` extra rows on each side (longest vertical defect run + 1, 1 for the median,
  6·w + 1 for Paganin) so slabs give the same slices as one block. Writes HDF5 `volume` (z = detector row, y, x), chunked per slice, with attributes
  (centre, first row, filter + cutoff, projections used, corrections as JSON). It writes `<file>.partial` and
  renames it when complete; cancelled or failed runs leave nothing; `overwrite=True` to replace. Progress callback
  and `CancelToken` as elsewhere. `filter`/`cutoff` and `pad` also work in `reconstruct_slice`.
- **Speed** (RTX A6000, 112 cores, 960 angles × 2016², VDS on local NVMe): plain FBP ~56 ms per row (~2 min per
  volume plus reading). With all corrections and Paganin 3 px, slab 96: ~11 min per volume (reading the VDS and
  the 3x3 median dominate).
- **Beyond FBP:** `acquisition_geometry(angles, unit, width, rows, centre_offset)` gives the CIL geometry (labels in
  ASTRA order) to use CIL directly, e.g. iterative methods.
- **Notebook:** `examples/pd-xray-tomo/reconstruction.ipynb`: report on darks/flats/projections/sinogram (images,
  histograms, stats, open-beam level), centre (two methods, mirror check, sweep), slice + filters, RingRemover test,
  volume (slab or whole) with views; `SAVE_*` flags for slice TIFF, volume HDF5/TIFF, JSON summary.
- **Sweep notebook:** `examples/pd-xray-tomo/reconstruction_sweep.ipynb` tests cleaning and reconstruction choices on
  ~97 rows around one row: bad frames/pixels and zingers, flux normalisation, Paganin, rings, wide stripes and the
  central disc (algotom, radial background; dev env only), padding and sample crop (CIL `Padder`, `Slicer`,
  a sample-only `ImageGeometry` from `SAMPLE_DIAMETER_MM` + centre), FBP/SIRT/TV, slice denoising; metrics (noise,
  CNR, edge σ, rings inner/outer, central bump, time), a CNR vs sharpness plot per stage, and full-slice + polar
  views.
- **Every stage, over time:** `projection_stages(projections, index, *, flat, dark, corrections, time)` and
  `sinogram_stages(projections, row, *, flat, dark, corrections, projections_used, time)` return each preprocessing
  stage (`STAGES`: raw, outliers, transmission, flux, absorption, paganin, rings; only those switched on), computed by
  the code of `prepare_block`. Notebook `examples/pd-xray-tomo/raw_to_reconstruction.ipynb` (data folder, reference
  folder, time steps, angle, row; corrections from a series config): reference/defect figures, one time step stage by
  stage (images, histograms, differences, profiles, slices), every time step cached in `stages.h5`, histograms and
  statistics over time, beam level, space-time diagrams, montages, MP4 videos (needs `imageio-ffmpeg`, dev env).
- **Scripts:** `examples/pd-xray-tomo/reconstruct.py file.h5 --angle-unit degree --centre auto --only-centre`, then
  `--centre <offset> -o volume.h5` (darks/flats from the file, or `--darks/--flats` files; `--rows 900:1100`).
  No corrections there yet; the full corrected run is `examples/pd-xray-tomo/reconstruct_corrected.py`.

### Default reconstruction

The settings used by `reconstruct_corrected.py` (also stored as volume attributes). Flowchart and contrast notes:
[reconstruction_pipeline.md](reconstruction_pipeline.md). Values below are the typical defaults; tune them per scan
with the sweep notebook.

| Step | Setting | Purpose |
|---|---|---|
| Darks | mean of the good dark frames (`mean_frames`); per-pixel std = `read_noise` | drop any bad leading frames |
| Flats | mean of the good flat frames | drop any bad leading frames |
| Projections | drop bad leading frames; angles from the file, in degrees | |
| Bad pixels | `find_defects(dark, flat, detector_max=...)` (hot_sigma 10, weak_fraction 0.2, outlier_sigma 8) | hot, dead, weak, saturated and flat-outlier pixels |
| Row bands | `find_projection_defects(select=1:)` (step 8, threshold 0.03, min_width 64, window 15) | detector row bands that cause a central disc |
| Filling | all defects: vertical linear interpolation (`fill_defects`) in projections, darks, flats | |
| Zingers | `zinger_k` Poisson σ (+ read noise) above the 3x3 median → median | typical k 3–8 |
| Transmission | T = (P − D)/(F − D); unlit pixels T = 1 | |
| Flux | `air_columns` at the detector edges: each projection / its mean air T | removes offset and drift |
| Paganin | CIL `PaganinProcessor`, filter only, empirical width (e.g. 3 px), then −ln | raises CNR; wider blurs edges |
| Rings | CIL `RingRemover` decNum 4, db10, σ 1.5 per sinogram | stronger settings remove signal |
| Padding | edge-value columns on each side of the sinogram (e.g. 256) | against the bright rim |
| FBP | CIL + ASTRA (GPU), parallel beam, Shepp-Logan, cutoff 1.0 | |
| Centre | `find_centre(method="mirror")` (offset px from the detector centre) | automatic; check by eye |
| Slabs | rows per slab + `row_margin` | a slab equals one processing block |

### Series reconstruction from a config file (overnight runs)

`pd-xray-tomo reconstruct` runs the notebook's steps for many tomograms of one raw scan and writes one OME-Zarr store
(time axis = the chosen tomograms; see io docs "Volumes as OME-Zarr") plus preview TIFFs. Install with
`pip install "./packages/pd-xray-tomo[pipeline]"` (CIL from conda as above).

**Before a new series:** run `examples/pd-xray-tomo/explore_series.ipynb` (set section 0, run all). It checks
angles/tomograms, every dark and flat (histograms, off frames), bad pixels, air columns and flux, bad projections,
row bands, zingers (k sweep), Paganin width (CNR vs edge width), rings, centre (sweep, tilt), several tomograms over
the series (flux, centre, middle slices), the value range for the whole series and the sample size; optionally the
beam in every tomogram. It writes the suggested config (`CONFIG_OUT`, each value with its reason) and runs the dry
run. Thresholds of the checks are in section 0.

```bash
cp examples/pd-xray-tomo/reconstruct_series.yaml my_run.yaml     # or the explore notebook's suggested config
pd-xray-tomo reconstruct my_run.yaml --dry-run                   # checks, size vs free space, time estimate
tmux new -s recon                                                # survives logging out
pd-xray-tomo reconstruct my_run.yaml --log my_run.log            # asks for the NAS password, then runs
```

- S3 instead of the NAS: `storage: {type: s3}` (input and/or output). Asked at the start: endpoint URL, bucket, folder
  (`prefix`; any given in the file isn't asked) and the access/secret keys (not with `profile:`). Nothing secret is
  stored; the dry run prints endpoint, bucket and folder.

- Every value that changes the data must be in the file (no silent defaults). `time_steps`: "all", "4", "0,3,9",
  "start:step:stop" (stop included; 0 = projections 0…P−1). `projections_used` counts within each tomogram.
- Darks/flats elsewhere (series): `dark_files` / `flat_files` = a file, a folder (all its .h5, natural order) or a
  list; dataset name as in the scan file unless `dark_dataset` / `flat_dataset` is set. `*_frames` count over all.
- Stopped or crashed? Run the same command again: finished tomograms are kept (`resume: true`).
- A store keeps the tomograms it was made with. Other `time_steps` → new `zarr_path` (else the run stops, nothing is
  changed). `overwrite: true` replaces the store. The dry run's "Existing:" line says what happens.
- Per tomogram: row bands and the centre (mirror) are found again unless `centre_offset` is set; the value range is
  fixed for the series (measured on the first tomogram unless `value_range` is set; clipped voxels are logged).
- Previews in `<zarr_path>_previews/`: `tNNNN_xy_zZZZZ.tif` (¼, ½, ¾ height), `_xz_`, `_yz_` (float32, µm scale,
  NaN outside the sample cylinder; Fiji), `tNNNN_3d.tif` (cut-away view, RGB).
- Python: `SeriesConfig.from_dict(...)`, `plan_series(config, source, destination)`, `reconstruct_series(...)`.

### Viewing volumes (napari, Fiji)

Reconstructed series (`.zarr`): web app, Volumes page ([web app](web_app.md#volumes)). In Python:
`pd_xray.tomo.volumes.open_volume_series([a.zarr, b.zarr], storage)` → `.read(t, level, z, y, x)` (float32, 1/pixel),
`.tomograms`, `.info(t)`.

HDF5 volumes from the single-tomogram scripts are stored one slice per chunk, so xy slices are fast but side views
read the whole file (a full-resolution float32 volume can be tens of GB). Binned copies (mean of f³ blocks) are a
quick look only:

```bash
python examples/pd-xray-tomo/bin_volume.py vol.h5 --factors 2 4 --pixel-um 1.1 --tiff   # vol_bin2/4.h5 (+ .tif)
python examples/pd-xray-tomo/view_volumes.py vol_bin2.h5 other_bin2.h5 --names A B --grid   # same contrast
python examples/pd-xray-tomo/view_volumes.py vol_bin4.h5 --3d                               # 3D rendering
python examples/pd-xray-tomo/view_volumes.py vol.h5 --crop 900:1100,400:1600,400:1600 --pixel-um 1.1
```

- **napari** (install it separately; it needs zarr 3): layers are read lazily; one shared contrast (0.5–99.8 percentiles of the first
  volume, or `--contrast lo hi`) so variants compare fairly; µm scale from `voxel_size_um`; `--labels` overlays a
  segmentation. In the viewer: "Roll dimensions"/"Transpose" for xz/yz, "Toggle 2D/3D", rendering mip/iso.
- **Remote workstation:** napari needs OpenGL; over `ssh -X` it opens but is too slow to use (tested). Copy the bin-4/bin-2 files to your
  computer and run `view_volumes.py` there (`pip install "napari[all]" h5py`; no pd_xray needed), or use a remote
  desktop (VNC, x2go, NoMachine).
- **Fiji:** open the `.tif` (ImageJ hyperstack, float32, voxel size set): File > Open, or File > Import > TIFF
  Virtual Stack for the bin-2 one. Image > Stacks > Orthogonal Views; 3D: Plugins > 3D Viewer (or 3Dscript).

## Reference

| Function / class | What |
|---|---|
| `open_tomo_series(files, layout, storage, max_open, check, *, projections_per_tomogram, n_tomograms, tomograms, counts)` | Tomograms as a lazy (time, angle, y, x) `TomoSeries` |
| `TomoSeries.parts(i)`, `.angles(i)`, `.scan(file)`, `.tomograms`, `.counts`, `.warnings` | Where a tomogram is, its angles, a file |
| `count_projections(files, layout, storage)` | (layout, projections per file, frame shape, dtype), structure only |
| `open_tomo_scan(path, layout, storage)` → `TomoScan` | One file: projections, darks, flats, angles, scalars |
| `detect_tomo_layout(path, storage)` | NXtomo / Data Exchange layout, or None |
| `TomoLayout(data, image_key, darks, flats, angles, kind, angles_file)` | Where the parts are |
| `read_angles(path, dataset, storage)` | (angles, unit) from any HDF5 file |
| `average_references(files, dataset, frame, storage, progress, cancel)` | Mean dark or flat, float32 |
| `sum_frames(path, dataset, frame, storage)` | (sum, count) of one file's frames |
| `flat_field_correct(projection, dark, flat, output)` | T or −ln T, float32; a frame, a tomogram or a sinogram |
| `sinogram(projections, row, *, time, dark, flat, output)` | One detector row over all angles, (angle, x); corrected with `flat` |
| `mean_frames(frames, select)` | (mean, temporal std) of some frames of a stack, float32 |
| `Corrections(defects, zinger_k, read_noise, air_columns, paganin_px, rings, pad)` | Preprocessing choices; `.summary()` |
| `find_defects(dark, flat, *, detector_max, hot_sigma, weak_fraction, outlier_sigma)` | Bad-pixel mask (y, x) |
| `find_projection_defects(projections, dark, flat, *, select, step, threshold, min_width, window, progress, cancel)` | Rows reading differently in projections than flats (y, x) |
| `fill_defects(frames, defects)` | Fill defects from the good rows above/below, in place |
| `remove_outliers(raw, dark, *, defects, zinger_k, read_noise)` | Fill defects, zingers → 3x3 median; (float32, zingers) |
| `normalise_flux(transmission, air_columns)` | Air → 1 per projection, in place; levels |
| `paganin_filter(transmission, width_px)` | Paganin (CIL `PaganinProcessor`) → −ln, float32 |
| `prepare_block(raw, dark, flat, corrections, *, rows)` | Raw (angle, y, x) → absorption with corrections |
| `row_margin(corrections)` | Extra rows needed on each side of a block |
| `correction_stages(raw, dark, flat, corrections, *, rows)` | Like `prepare_block`, keeping every stage: ({stage: block}, info) |
| `projection_stages(projections, index, *, flat, dark, corrections, time)` | Every stage of one projection, {stage: (y, x)} |
| `sinogram_stages(projections, row, *, flat, dark, corrections, projections_used, time)` | Every stage of one sinogram up to rings, {stage: (angle, x)} |
| `remove_rings(sinograms, decNum, wname, sigma)` | CIL `RingRemover` on (angle, x) or (row, angle, x) |
| `find_centre(sinogram, angles, angle_unit, method, *, angle_tolerance, search_range, initial_binning, smoothing)` | Centre of rotation offset (px): mirror (NumPy), xcorrelation, sharpness (CIL) |
| `reconstruct_slice(sinogram, angles, angle_unit, centre_offset, filter, *, cutoff, pad)` | FBP of one sinogram, (y, x) float32 |
| `reconstruct_rows(projections, rows, angles, angle_unit, *, flat, dark, centre_offset, corrections, projections_used, time, filter, cutoff)` | Some rows → (z, y, x) in memory, with corrections |
| `reconstruct_tomogram(projections, destination, angles, angle_unit, *, flat, dark, centre_offset, corrections, projections_used, time, rows, slab_rows, filter, cutoff, dataset, overwrite, progress, cancel)` | Whole tomogram → HDF5 (z, y, x), slab by slab |
| `acquisition_geometry(angles, angle_unit, width, rows, centre_offset, pixel_size)` | CIL parallel-beam geometry |
| `TomoLayoutError` | Layout doesn't fit, numbers don't fit the files |
