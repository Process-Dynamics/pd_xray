# Web app

Start it with `pd-xray serve --root /path/to/data` (see [Installation](installation.md) for all options).

## Pages

- **Entrance** (`/`): a card per page, and the server's `--root` folders.
- **Radiography** (`/radiography`): everything below. Three columns: the file browser (left), the viewer (middle)
  and the panels (right).
- **Tomography** (`/tomography`): raw scans, one HDF5 file per time step. See [Tomography](#tomography) below.
- **Volumes** (`/volumes`): reconstructed series (`.zarr` from `pd-xray-tomo reconstruct`). See [Volumes](#volumes).
- **Labelling** (`/labelling`): paint segmentation labels on xy slices of reconstructed series. See
  [Labelling](#labelling).
- **File contents** (`/contents`; old `/hdf5` links redirect): click a file (local or on a connection) to see what is
  inside it. Nothing is visualised.
  - **HDF5**: groups, datasets (shape, type, chunks, compression, size in the file), links, every attribute, the
    values of small datasets (distinct values or range) and the first values of long 1D ones; large datasets aren't
    read. Filter by name, attribute or value; ⚠ marks problems (broken links, unreadable data, wrong frame counts).
  - **JSON**: collapsible tree (long lists of plain values start closed, with a preview and range), filter by key or
    value, Expand/Collapse all, or **Formatted text**. Invalid JSON is shown as text with the parse error.
  - **Text** (`.txt`, `.log`, `.csv`) and **Markdown** (`.md`, shown as plain text): Wrap toggle; **Find lines** lists matching lines
    with their numbers.
  - Text files over 5 MB show their first 5 MB (said in the header).
- The top bar switches pages; the status bar (bottom) and its jobs are shared by all pages. Page addresses can be
  bookmarked. Leaving Radiography closes its dataset and forgets its steps (save them first with Save…).

## File browser (left)

- Drag its right edge to make it wider (double-click the edge to reset). The width is remembered in this browser.
- The top level lists the `--root` folders, your NAS/S3 connections (🔌) and "+ Add connection".
- Click a folder to enter it, ↑ to go up. "Filter" narrows the list as you type (big folders show the first 2000
  entries; the filter finds the rest).
- Click a file to open it. Supported: HDF5 (`.h5 .hdf5 .hdf .nxs`), TIFF (single or multi-page), PNG, JPG.
- **HDF5**: a file with one image dataset opens directly; with several, a list appears. Datasets that aren't images
  are greyed out. ⚠ marks problems found in the file (hover for details), e.g. frames that were never written.
- **Image sequences**: numbered single-frame files (`0042__002015_img.tif`, `0042__002020_img.tif`, …) show as one
  `▦ 0042__*_img.tif` entry. Opening it gives one dataset with a frame per file, in natural number order.

## Viewer (middle)

- Scroll or double-click to zoom, drag to pan, "Fit" to see the whole frame.
- Frames are drawn as tiles at the resolution needed, so large frames show quickly and sharpen as you zoom in.
- The new frame appears only once it's complete, so the screen never mixes two frames.

### Frame slider and keys

One slider per frame axis (e.g. `angle`, or `time` and `angle`). The number next to it is the frame on screen; it
greys out while the next frame loads.

| Key | Action |
|---|---|
| ← / → | Previous / next frame on the last axis |
| ↓ / ↑ | Previous / next on the axis before it (datasets with two frame axes) |
| Shift + arrows | 10 frames at a time |
| Home / End | First / last frame |
| P | Switch between original and processed (when there are processing steps) |

Keys work anywhere except while typing in a text field. Holding an arrow key plays through the frames.

## Display panel (right)

Display settings only change how the data looks on screen, never the data.

- **Histogram** of the frame on screen. Drag the black and white triangles to set Min/Max. "log" switches to
  logarithmic counts (shows rare values); "full range" shows the frame's whole range. "Reset" gives a straight curve
  and automatic Min/Max.
- **Tone curve** (blue line on the histogram): click to add a point and drag it; double-click a point to remove it.
- **Min / Max**: type exact values. "Auto" uses the 0.1–99.9 percentiles of the frame on screen, "Frame range" its
  min and max, "Dataset range" the min and max over every frame (a background job that reads the whole dataset).
- **Colours**: grey, inverted grey, viridis, magma, inferno, cividis, fire.
- **Image**: PNG shows exact 8-bit values; JPEG is smaller, which helps over slow networks.
- **Tone (display)**: exposure, contrast, highlights, shadows, whites, blacks, like a photo editor. Double-click a
  slider to reset it, or "Reset" for all. "Add as step" turns the current Min/Max and tone into a Tone processing
  step, so it can be applied to the data.
- **Dataset**: shape, type, size, warnings and the file's metadata.

## Processing panel (right)

Build a chain of steps and see the result on the current frame at full resolution.

- "+ Add step…" adds an operation. Each step card has its settings, a checkbox to switch it off without removing it,
  ↑ ↓ to reorder and × to remove. The time each step took on the last frame is shown.
- **Original / Processed** (or P) switches the view. The processed view has its own Min/Max.
- While you step through frames, only the frame you stop on is processed, so the slider stays responsive.

| Step | What it does |
|---|---|
| Flat/dark correction | (frame − dark) / (flat − dark). Dark or flat: "Choose…" a folder (every image in it is averaged) or one or more files. Paths inside the dataset's folder are kept relative. |
| Invert | high + low − value (e.g. high 4095 for 12-bit data) |
| Gaussian blur | Gaussian filter, sigma in pixels |
| Median filter | Square window; removes hot pixels and zingers |
| Normalise | This frame's low/high percentiles → 0..1 (each frame scaled separately) |
| Clip | Limit values to low..high |
| Threshold | 1 above (or below) a value, 0 elsewhere |
| Tone | Exposure, contrast, curve, … between a black and a white value; output stays in black..white |
| Crop | Keep a rectangle (top, left, height, width; 0 = to the edge) |
| Rotate | 90°, 180° or 270° clockwise |
| Flip | Horizontal or vertical mirror |
| Subtract background (rolling ball) | ImageJ's rolling ball; tick "light background" for bright backgrounds |

### Saving and running

Under the steps:

- **Save…** writes the steps to a `.yaml` file in an allowed folder (default name `<dataset>_pipeline.yaml`).
  Dark/flat paths inside the dataset's folder are saved relative to it, so the file also works on other scans with
  the same layout. **Load…** replaces the steps with a saved file's. Saving over a file asks first.
- **Run…** processes the dataset into a new file, in the background. Choose the folder and name, then:
  - **Format**: TIFF (multi-page), HDF5, PNG or JPEG (one file per frame).
  - **Values**: float32 (exact, but 2× the size of uint16 data), or uint16/uint8 scaled from **Range** (filled in
    with the processed view's Min/Max): Min becomes 0, Max the type's maximum, values outside are clipped. The
    mapping is saved in the output (`value_scaling`). Leave Range empty to use the data's own min/max (processes
    everything twice).
  - **Frames**: from, to (inclusive) and every n-th along the first frame axis. All by default.
  - The dialog shows the output size. The status bar shows frames done, frames per second and time left; × cancels
    (a cancelled run leaves no output). An existing output is only replaced after asking, and only once the new
    one is complete.
- Next to the output, `<output>.pipeline.yaml` records the pipeline, the source, the output settings, the date and
  the versions; the output's metadata has the same (`pd_xray_run`). It reproduces the run from Python (see
  [processing](processing.md#reproducing-a-web-app-run)).
- Runs write to the allowed folders only; copy the result to a NAS or S3 with ⧉.
- About 20 frames/s for median 3 + crop on 2304 × 4096 frames (32 threads); the viewer stays responsive.

## NAS and S3 connections

"+ Add connection" at the browser's top level.

- **NAS (SFTP)**: host (name or IP), port (22), user name, optionally a folder to start in (e.g. `/volume1/xray`),
  and a password or a private key file (plus its passphrase if it has one). On a Synology, an admin must enable SFTP
  (Control Panel › File Services › FTP › SFTP).
- **S3 bucket**: endpoint URL (empty for AWS; e.g. `https://minio.lab:9000` for others), region (optional), bucket,
  folder (optional), access key and secret key.
- **First connection to a NAS**: you'll see the server's key fingerprint (`SHA256:…`). Check it with your admin (or
  `ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub` on the NAS) and click "Trust this key and connect". This
  protects your password from a machine pretending to be the NAS.
- Clear errors: wrong password ("refused the login"), wrong host ("timed out" after 15 s), missing bucket, …
- Connections are private to your browser. Passwords and keys stay in the server's memory only, so after a server
  restart you connect again. The dialog remembers host, bucket etc. (never passwords): click a saved entry to fill
  the form. × next to a connection disconnects it.
- **Opening files on a connection**: click a file or a `▦` sequence there, as for local files. It's read from the
  NAS/S3 as needed (only the frames you look at), not copied. Processing, the histogram and Run… work the same.
  Dark/flat "Choose…" browses the same connection; paths inside the dataset's folder are saved relative to it.
  Run… output and saved pipelines go to the server's folders; the `.pipeline.yaml` records the connection's URL
  (never passwords). Disconnecting closes datasets opened from it.

## Copying

⧉ next to a file or folder (or next to the path, for the folder you're in) → choose the destination folder: one of
the allowed folders, or a folder in a connection (🔌) → "Copy here". Any direction works: download, upload,
NAS → S3, within one NAS, … Copies between two connections stream through the server (no temporary files).

- The copy runs in the background. The status bar shows size done, speed and time left; × cancels.
- Copying the same thing again **resumes**: completed files with the same size and date are skipped, and a
  partly copied file continues where it stopped.
- A file that already exists with a different size or date stops the copy (nothing is overwritten), unless you
  tick "Overwrite different files".
- Every file's size is checked; files from S3 are also checked against the MD5 that S3 stores (when it has one).
  "Verify (slower)" re-reads both copies and compares SHA-256.
- Copies keep their original modification date (on S3 in the object's `mtime` metadata, as rclone does). Partial
  files are hidden (`.name.….pd-xray-part`) until complete. On S3 the uploaded parts of a cancelled copy stay
  (invisible, but using space) until you copy again, which resumes and removes them.
- Hover a finished job in the status bar to see what it copied.

## Status bar (bottom)

- The dot is green while connected to the server. If the server restarts, the page reconnects and reopens your
  dataset.
- What is loading right now, with seconds elapsed.
- Background jobs with progress, time left and × to cancel.
- The last error (× to dismiss).

**Damaged or unusual HDF5 files** can crash the HDF5 library itself. The server first reads each HDF5 file in a separate
process (listing, inspecting, layout detection, and a test open that reads the first frame; for Tomography, each
time-step file before it is first opened). A crash there shows "crashed the HDF5 library" in the status bar and the
server keeps running; its terminal shows where it crashed. Frames read later run in the server itself.

## Tomography

- **Open**: tick the HDF5 projection files (Shift-click ticks a range; "All"/"None") and press Open, or click one
  file. Files are used in natural name order (`…_prj2` before `…_prj10`). The projections of all files, in that
  order, form one sequence, cut into tomograms (time steps) of P projections; a tomogram can continue into the next
  file. After the server counts the projections in each file (structure only), a dialog asks for **projections per
  tomogram**, **number of tomograms** (default: all that fit; leftover projections are not used) and **which to
  open** (`all`, or e.g. `0, 5, 10-20, 74`). The last choice is kept for the next open. Files are read only when a
  tomogram shown needs them.
- **Layout**: NXtomo and Data Exchange files are recognised. For any other layout a dialog asks which datasets hold
  the projections, darks, flats and angles; the choice applies to every file opened with it.
- **Sliders**: time (↑/↓) and angle (←/→); Shift: 10 steps. Contrast and histogram as on Radiography (no tone, no
  "Dataset range": the whole series can be huge).
- **Tomogram panel**: the tomogram's number, which files and projections it is read from, the current angle and the
  angle range (with the unit stored), dark/flat counts, the layout and datasets used, and single values stored in its
  first file (energy, pixel size, …).
- **Angles from another file** (one angles file for the whole experiment): in the scan panel, **Another file…**, click
  the HDF5 file in the browser (same place as the scans: local, or the same connection), choose its 1D dataset (✓ =
  one value per projection of a tomogram, used for each, or of all files, cut per tomogram). Kept for the next files you open; **Clear**
  goes back to the angles in the scan files. Angles whose count doesn't match the projections are not used (⚠).
- **Flat/dark correction** (right panel, separate from Radiography's processing): **Choose…** next to Darks, tick
  the dark files in the browser (any number, any folder on the same connection; or click one file) and press **Use as
  darks**, then choose their 3D dataset (✓ = the projections' frame size). Same for Flats. All frames of all chosen
  files are averaged into one dark D and one flat F (in a separate process per file, as a job; kept on the server, so
  applying again is instant). **Output**: transmission T = (P − D) / (F − D) or absorption −ln T (T clipped at 1e−6;
  pixels where F ≤ D are 0). **Apply** opens a corrected view; **Raw / Corrected** switches, each with its own
  contrast. Raw data are never changed. The correction is applied again when other tomograms are opened. Not yet:
  separate flats before/after (interpolation), phase retrieval.
- **Projections / Sinogram** (above the viewer): on Projections a yellow line marks the sinogram row; drag it to
  choose another row. Sinogram shows that row of every projection of the tomogram (angles top to bottom, x across),
  with **time** and **row** sliders. It follows Raw/Corrected and shares that view's contrast. Each sinogram is read
  when shown (one row per projection; ~0.1 s locally).
- **Virtual datasets** (one small file per tomogram pointing at the `…_prj` files): the source files must be next to
  it as the file says, on a disk or mounted folder; missing ones give an error naming them (not a silent 0).
- Every time step must have the same number and size of projections as the first; a different one gives an error
  when you go to it.

## Volumes

- **Open**: tick one or more `.zarr` stores (🧊; same folder, local or on a connection) and press Open, or click one.
  Their finished tomograms form one series ordered by tomogram number (e.g. two runs with different time steps). A
  tomogram in two stores, or stores of different size or voxel size, give an error.
- **Layout** (right): All (xy, xz, yz and 3D, 2 × 2), or one of xy / xz / yz / 3D large.
- **Sliders**: one per plane (z for xy, y for xz, x for yz; position in µm) and one **time** slider for all views.
  Arrow keys move the focused slider. On xz and yz a yellow line marks the xy slice; drag it to move it.
- **Reading**: tiles come from the stored levels (½, ¼, ⅛), so the whole slice shows from few chunks; full resolution
  is read only for the tiles on screen when zoomed in. Decoded chunks stay in the server cache (`--cache-gb`): the
  next slices in the same 128-voxel block are fast. A larger cache helps on a workstation (e.g. `--cache-gb 16`).
- **Resolution** (right): **Auto** picks the level for the zoom (default). Or choose one level (Full, 1/2, 1/4, …,
  sizes of the xy slice) to show at every zoom, e.g. to compare binned and full data. Only the opened data's levels
  are listed ("computed": not stored, made from the coarsest stored one). A slice that fits one tile (≤ 512 px) has
  only full resolution. Display only: contrast and Save slice are unchanged.
- **Contrast**: one for all views (values in 1/pixel). Auto, the histogram and the frame range use the ⅛ level of the
  xy slice (fast; averaging narrows the range a little).
- **3D**: press **Render** for the cut-away view of the current tomogram with the current contrast and angles
  (elevation, azimuth). Rendered by the server from a small level (~3–6 s, then cached). Changed settings are marked;
  render again.
- **Info** (right): stores, size, tomograms; per tomogram the store, centre offset, clipped voxels, angles, time taken
  and stored value range (recorded by the reconstruction).

## Labelling

Labels for segmentation training, saved into the volume stores themselves (`labels/manual` in each `.zarr`,
OME-Zarr labels: napari and zarr-python read them). One file per labelled xy slice; 0 = not labelled.

- **Open**: as on the Volumes page (tick `.zarr` stores, local or on a connection). Choose the slice (z) and time
  step with the sliders, or click a slice under **Labelled slices**. Contrast and tone (right) are display only.
- **Classes**: Add class, then rename (Enter), recolour, **Lock** (its pixels can't change). Saved at once, the same in
  every store. **×** removes a class (unlock it first): its pixels in every saved slice and the open one become
  "not labelled" or another class (merge). The saved slices are rewritten first, then the class goes.
- **Tools** (keys): Pan (V; or hold Space), Brush (B) and Eraser (E) with Size ([ ]), Polygon (P: click points,
  double-click or Enter fills, Backspace removes the last point), Fill (F: click fills the connected area of similar
  values), Wand (W: click selects it, Enter applies it). Fill and Wand use the slice's full-resolution values;
  Tolerance is a % of the contrast window. The eraser removes every unlocked class, or only the active one.
  Later edits paint over earlier ones; locked classes are never changed.
- **Auto-label** (pre-annotation, a first guess to correct by hand): choose Bands (2 = Otsu, 3-6 = multi-Otsu)
  and Blur (px, against noise), **Find thresholds** (from the slice's real values, not the display). Give each band
  (darkest to brightest) a class or "not labelled"; drag the thresholds; the preview updates. **Apply** (Enter) puts
  it in the labels (one undo step; its unlabelled pixels keep what is there; locked classes never change),
  **Discard** (Escape) drops it. Thresholds stay for the next slice: press **Preview** there. Thresholds can't tell
  air or the crucible from a phase with the same values: erase those, or lock a class painted there first.
- **Cleanup**, on the preview or on the slice's labels (one undo step), for every class or one: remove small objects,
  fill holes, erode, dilate, open, close, split touching objects (watershed, leaves an unlabelled line). Classes
  never take each other's pixels.
- **Undo/Redo** (Ctrl+Z / Ctrl+Y, 40 steps per slice), **Clear slice**, **Show labels** on/off (H: hides labels, preview and wand selection to check the bare image) and opacity.
- **Save** (Ctrl+S) writes the slice (~10–200 KB). Moving to another slice with unsaved labels asks first; closing
  or reloading the tab warns, switching pages doesn't (save first). A saved slice cleared to empty is unlisted.
- ML: read with `pd_xray.io.omezarr.open_labels(store).read_slice(t, z)` (see io docs), next to `open_omezarr`.

