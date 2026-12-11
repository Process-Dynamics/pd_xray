# Installation

## Automatic (recommended)

Needs git and Python 3. Linux or macOS (Windows: install Miniforge first, run it from the Miniforge Prompt).

```bash
git clone https://github.com/Process-Dynamics/pd_xray.git
cd pd_xray
python3 install.py          # once (asks Standard/Developer, GPU reconstruction); --help for flags
python3 run.py              # each time: a terminal with the env active (`exit` leaves it)
pd-xray serve --root /path/to/data
```

`install.py`: finds conda (or offers to install Miniforge) → reads the platform and the NVIDIA driver's CUDA version
→ creates or updates the env from `environment.yml` (`environment-dev.yml` with `--dev`), adding CIL 26.0.0 + ASTRA
2.5.0 pinned to that CUDA version, plus matplotlib and JupyterLab → builds CIL from source where conda has no build
(aarch64, e.g. DGX Spark) → checks imports and a small GPU reconstruction. No NVIDIA driver (or a Jetson): no
reconstruction, everything else installed. Output goes to `~/.cache/pd-xray/install.log` (`--verbose` shows it).
After the check passes it writes `<env>/etc/pd-xray-setup.json`; run again, it changes nothing unless you answer
"update" (an interrupted setup continues). After `git pull`: `python3 install.py --update` (`--rebuild-cil` to
recompile CIL). Scripts/CI: `--yes` (no questions), `--dev`, `--name`, `--no-reconstruction`.

`run.py` lists the conda envs with pd_xray (asks if several; `--name` picks one), shows what's installed and some
commands, then opens a new bash/zsh with the env active (a program can't activate conda in its parent shell). No
pd_xray env: it says so and points to `install.py`. Other shells/Windows: it prints `conda activate NAME`.

On aarch64, CIL is built without Intel IPP (x86 only); `pd_xray.tomo` then does CIL's FBP filtering with SciPy (same
result; `test_scipy_filtering_matches_cil_ipp` compares it with IPP on x86).

## Conda (manual)

```bash
conda env create -f environment.yml
conda activate pd-xray
```

`environment.yml` pins every dependency to an exact version (NumPy 1.26.4, matching the lab's Jetson) and installs
all six packages from the `packages/` folder. The web UI is already built; Node isn't needed.

Reconstruction (`pd_xray.tomo`, CIL + ASTRA) is not on PyPI and not in `environment.yml`; `install.py` adds it.
By hand on x86 with an NVIDIA GPU (`cuda-version` = the "CUDA Version" `nvidia-smi` shows):

```bash
conda install -c conda-forge -c ccpi cil=26.0.0 astra-toolbox=2.5.0 cuda-version=13.0 matplotlib-base jupyterlab
```

Then follow the
[reconstruction guide](reconstruction_pipeline.md). Reconstruction internals: [tomo.md](tomo.md#8-reconstruction-cil-gpu).

`pip check` reports "imagecodecs 2026.8.16 has requirement numpy>=2.1": harmless. conda-forge builds it to run on
NumPy 1.26 (compressed TIFFs read fine), and no release that allows NumPy 1.x fits with hdf5plugin 7.1.0.

Check the installation:

```bash
python -c "import pd_xray.core, pd_xray.io, pd_xray.processing, pd_xray.tomo, pd_xray.storage, pd_xray.server; print('ok')"
pd-xray serve --help
```

> Don't run `pip install .` in the repository root. The root `pyproject.toml` belongs to the old `pd_xray` package,
> which conflicts with the new ones.

### Updating

`python3 install.py --update` after `git pull`, or by hand:

```bash
cd pd_xray
git pull
conda env update -f environment.yml --prune
pip install --force-reinstall --no-deps ./packages/pd-xray-core "./packages/pd-xray-storage[all]" \
    "./packages/pd-xray-io[all]" ./packages/pd-xray-processing ./packages/pd-xray-tomo ./packages/pd-xray-server
```

The last line is needed because `environment.yml` installs copies of the packages: `git pull` alone doesn't update
them.

## From a release (other projects)

Each GitHub release has the six packages as wheels. The packages aren't on PyPI, so point pip at the release's
files with `--find-links`; their dependencies (NumPy, h5py, …) come from PyPI as usual:

Set `VERSION` to the release you want (see the [Releases](https://github.com/Process-Dynamics/pd_xray/releases/latest)
page for the current tag):

```bash
VERSION=0.2.0
REL=https://github.com/Process-Dynamics/pd_xray/releases/expanded_assets/v$VERSION
pip install --find-links $REL "pd-xray-io[hdf5,tiff]"          # e.g. read HDF5 and TIFF only (pulls pd-xray-core)
pip install --find-links $REL pd-xray-processing "pd-xray-storage[sftp]"
pip install --find-links $REL pd-xray-server                   # the whole web app
```

In another project's `requirements.txt`, put `--find-links https://github.com/…/expanded_assets/vX.Y.Z` on the first
line (a real release tag), then e.g. `pd-xray-io[hdf5]~=X.Y.Z`. The packages require each other at the same minor
version, so a release's packages always install together.

## Only the libraries, from a clone

Without a release, install from a clone (core first, because the others depend on it):

```bash
pip install ./packages/pd-xray-core "./packages/pd-xray-io[hdf5,tiff]"     # e.g. read HDF5 and TIFF only
pip install ./packages/pd-xray-processing
pip install ./packages/pd-xray-tomo                                 # tomography (pulls io[hdf5])
pip install "./packages/pd-xray-tomo[pipeline]"                     # + `pd-xray-tomo reconstruct` (NAS, Zarr, TIFF)
pip install "./packages/pd-xray-storage[sftp]"                            # NAS access
```

Extras: `pd-xray-io[hdf5]` (h5py, hdf5plugin), `[tiff]` (tifffile), `[png]` (Pillow, also JPG), `[all]`;
`pd-xray-storage[sftp]` (asyncssh), `[s3]` (boto3), `[all]`. A missing extra gives an error that names the command
to install it.

## Python 3.10 / Jetson (no conda)

Everything runs on Python 3.10 to 3.12 with NumPy 1.x. On the Jetson (system Python 3.10), use a virtual
environment and the same versions as `environment.yml`:

```bash
python3 -m venv ~/pd-xray-venv
source ~/pd-xray-venv/bin/activate
pip install numpy==1.26.4 h5py==3.16.0 hdf5plugin==7.1.0 tifffile==2025.5.10 pillow==12.3.0 scipy==1.15.3 \
    scikit-image==0.25.2 pyyaml==6.0.3 asyncssh==2.24.0 boto3==1.43.114 fastapi==0.142.2 uvicorn==0.54.0 \
    websockets==16.1.1 ipykernel==7.3.0 numcodecs==0.13.1   # numcodecs: no aarch64 wheel on PyPI, builds from source (or conda-forge)
pip install ./packages/pd-xray-core "./packages/pd-xray-storage[all]" "./packages/pd-xray-io[all]" \
    ./packages/pd-xray-processing ./packages/pd-xray-tomo ./packages/pd-xray-server
```

Without a clone, replace the last line with `pip install --find-links $REL pd-xray-server` (see above).

(SciPy 1.15.3 is the pip release of conda's 1.15.2; both are the last line for Python 3.10.)

## A shared lab server

One server can serve the app to a few people (up to about 5). There is no login yet, so only do this on a trusted
internal network.

```bash
pd-xray serve --host 0.0.0.0 --port 8000 --root /data/scans --root /mnt/nas --no-browser --cache-gb 8 --workers 4
```

Then open `http://SERVER_NAME:8000` on your own computer.

Safer alternative, no open port: keep the default `--host 127.0.0.1` on the server and use an SSH tunnel from your
computer, then open `http://localhost:8000`:

```bash
ssh -N -L 8000:localhost:8000 you@SERVER_NAME
```

| Option | Meaning |
|---|---|
| `--root FOLDER` | A folder users may browse, open and download into. Repeat for several. Default: the current folder. |
| `--host` | `127.0.0.1` (default): this computer only. `0.0.0.0`: every network interface. |
| `--port` | Default 8000. |
| `--cache-gb` | Memory for cached frames and tiles (default 2). More makes revisiting frames faster. |
| `--workers` | Background jobs (downloads, dataset range) running at once (default 2). Others wait in a queue. |
| `--no-browser` | Don't open a browser on start (for servers). |

Each browser's NAS/S3 connections are private to that browser and kept only in the server's memory: restarting the
server drops them, and passwords are never written to disk. The server never uses its own SSH keys or AWS
credentials for users' connections.
