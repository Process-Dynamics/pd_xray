<p align="center">
  <img src="docs/images/radiography.png" alt="The pd_xray web app: file browser, image viewer and live processing panel" width="900">
</p>

<h1 align="center">pd_xray</h1>

<p align="center">
  X-ray radiography and tomography toolkit from the Process Dynamics group, University of Oxford.
</p>

<p align="center">
  <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-yellow.svg">
  <img alt="Python 3.10–3.12" src="https://img.shields.io/badge/python-3.10--3.12-blue">
  <a href="https://github.com/Process-Dynamics/pd_xray/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/Process-Dynamics/pd_xray?sort=semver"></a>
</p>

---

View, process and reconstruct large X-ray image datasets (100 GB+). Everything is lazy — nothing is loaded whole.
Two ways to use it:

- **Web app** — browse files, scrub frames, try processing live, run it on the whole dataset.
- **Python packages** — the same reading, processing, storage and tomography functions for scripts and notebooks.

Linux, macOS, Windows (WSL); Python 3.10–3.12. See the
[latest release](https://github.com/Process-Dynamics/pd_xray/releases/latest).

## What it does

- **Open** HDF5, TIFF, PNG, JPG and folders of numbered images, lazily, in their native dtype.
- **Process** flat/dark correction, filters, crop, rotate, tone — live, then save as a pipeline and run
  it over the whole dataset.
- **Reconstruct** tomography: cut projection streams into tomograms, flat/dark correct, find the centre, reconstruct
  volumes (CIL + ASTRA, GPU).
- **View and label** reconstructed volumes: xy/xz/yz planes, 3D cut-away, segmentation labels saved into the store.
- **Move data** between local disk, NFS, a Synology NAS (SFTP) and S3, with resume and integrity checks.

## Run the web app

Needs git and Python 3 (any conda is found or Miniforge installed automatically).

```bash
git clone https://github.com/Process-Dynamics/pd_xray.git
cd pd_xray
python3 install.py                       # once: asks what you need, sets everything up
python3 run.py                           # each time: opens a terminal ready to use pd_xray
pd-xray serve --root /path/to/your/data  # opens http://127.0.0.1:8000
```

`install.py` installs Miniforge if needed, and GPU reconstruction (CIL + ASTRA) if there is an NVIDIA GPU (x86 or
ARM, e.g. DGX Spark). After `git pull`: `python3 install.py --update`. Ctrl-C stops it. Installing from a release, updating, the Jetson or a shared lab
server: [installation](docs/installation.md).

## The pages

The top bar switches pages; the bottom status bar shows loading, jobs and errors.

**Radiography** — browse (left), scrub and set contrast (middle/right), build processing steps that preview on the
current frame. **Save…** writes a pipeline file; **Run…** applies it to the whole dataset in the background.

<img src="docs/images/radiography.png" alt="Radiography page" width="820">

**Tomography** — open raw HDF5 projections, cut into tomograms, flat/dark correct. Switch Projections / Sinogram to
check the centre and rings. Series reconstruction runs from the CLI and needs extra dependencies (CIL + ASTRA) — see
the [reconstruction guide](docs/reconstruction_pipeline.md).

<img src="docs/images/tomography.png" alt="Tomography page" width="820">

**Volumes** and **Labelling** — scroll xy/xz/yz and a 3D cut-away of a reconstructed series, then paint segmentation
labels saved into the `.zarr` store.

<img src="docs/images/volumes.png" alt="Volumes page" width="410"> <img src="docs/images/labelling.png" alt="Labelling page" width="410">

Also **Entrance** (a card per page) and **File contents** (inspect any file). Full details, shortcuts and NAS/S3:
[web app guide](docs/web_app.md).

## Python packages

Six packages share the `pd_xray` namespace. Install only what you need; each pulls in `pd-xray-core`.

| Package | Import | For | Extras |
|---|---|---|---|
| `pd-xray-io` | `pd_xray.io` | Read HDF5/TIFF/PNG/JPG lazily, write, convert | `[hdf5]`, `[tiff]`, `[png]`, `[all]` |
| `pd-xray-processing` | `pd_xray.processing` | Operations and pipelines on NumPy frames | |
| `pd-xray-tomo` | `pd_xray.tomo` | Tomography scans, tomograms, darks/flats, reconstruction | |
| `pd-xray-storage` | `pd_xray.storage` | Local, NAS (SFTP), S3 storage, copying | `[sftp]`, `[s3]`, `[all]` |
| `pd-xray-core` | `pd_xray.core` | Axis names, progress, cancelling, errors | |
| `pd-xray-server` | `pd_xray.server` | The web app (`pd-xray serve`) | |

Not on PyPI; point pip at a release. Set `VERSION` to the current tag (the badge above, or the
[Releases](https://github.com/Process-Dynamics/pd_xray/releases/latest) page):

```bash
VERSION=0.2.0   # the release you want
REL=https://github.com/Process-Dynamics/pd_xray/releases/expanded_assets/v$VERSION
pip install --find-links $REL "pd-xray-io[hdf5,tiff]" pd-xray-processing
```

```python
from pd_xray.io import convert, map_frames, open_dataset
from pd_xray.processing import Pipeline, Step

ds = open_dataset("scan.h5", dataset="projections")   # lazy: reads only what you index
pipeline = Pipeline([Step("median", {"size": 3}), Step("crop", {"top": 100, "height": 1800})])
pipeline.save("recipe.yaml")                           # also loads in the web app
convert(map_frames(ds, pipeline, workers=8), "out/processed.tif", progress=print)
```

## Docs

| Guide | For |
|---|---|
| [Installation](docs/installation.md) | Conda, pip from a release, Python 3.10 / Jetson, lab server, updating |
| [Web app](docs/web_app.md) | Every panel, shortcuts, NAS/S3, copying |
| [`pd_xray.io`](docs/io.md) | Opening files lazily, writing, converting |
| [`pd_xray.processing`](docs/processing.md) | Operations, pipelines, processing whole datasets |
| [`pd_xray.tomo`](docs/tomo.md) | Scans, tomograms, angles, darks/flats, reconstruction |
| [Reconstruction guide](docs/reconstruction_pipeline.md) | Reconstruct a series: install deps, explore, dry-run, full run |
| [`pd_xray.storage`](docs/storage.md) | Local, NAS, S3 storage, copying, the CLI |
| [`pd_xray.core`](docs/core.md) | Axes, progress, cancelling, errors |
| [Development](docs/development.md) | Tests, rebuilding the UI, releases |

## Citing & acknowledgements

To cite pd_xray itself, use GitHub's "Cite this repository" button ([`CITATION.cff`](CITATION.cff)).

pd_xray stands on other scientific software. If you publish work that used these, please also cite them:

- **Tomography reconstruction** (`pd_xray.tomo`) uses **CIL** and its **ASTRA** GPU backend:
  - Jørgensen JS et al. 2021. Core Imaging Library – Part I. *Phil. Trans. R. Soc. A* **379**: 20200192. [doi:10.1098/rsta.2020.0192](https://doi.org/10.1098/rsta.2020.0192)
  - Papoutsellis E et al. 2021. Core Imaging Library – Part II. *Phil. Trans. R. Soc. A* **379**: 20200193. [doi:10.1098/rsta.2020.0193](https://doi.org/10.1098/rsta.2020.0193)
  - van Aarle W et al. 2016. Fast and flexible X-ray tomography using the ASTRA toolbox. *Opt. Express* **24**: 25129. [doi:10.1364/OE.24.025129](https://doi.org/10.1364/OE.24.025129)
  - van Aarle W et al. 2015. The ASTRA Toolbox. *Ultramicroscopy* **157**: 35. [doi:10.1016/j.ultramic.2015.05.002](https://doi.org/10.1016/j.ultramic.2015.05.002)
  - Palenstijn WJ et al. 2011 (ASTRA GPU). *J. Struct. Biol.* **176**: 250. [doi:10.1016/j.jsb.2011.07.017](https://doi.org/10.1016/j.jsb.2011.07.017)

The default reconstruction also applies two methods through CIL, which belong in a paper's methods section:
Paganin phase retrieval (Paganin D et al. 2002, *J. Microsc.* **206**: 33,
[doi:10.1046/j.1365-2818.2002.01010.x](https://doi.org/10.1046/j.1365-2818.2002.01010.x)) and combined wavelet–Fourier
ring removal (Münch B et al. 2009, *Opt. Express* **17**: 8567, [doi:10.1364/OE.17.008567](https://doi.org/10.1364/OE.17.008567)).

## License

[MIT](LICENSE) © Process Dynamics group. Questions: open an issue.
