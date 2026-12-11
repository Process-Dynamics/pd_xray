# Reconstructing a tomography series

This guide takes raw HDF5 projections to a reconstructed volume series. The pipeline cleans the raw counts into
transmission, applies Paganin phase retrieval, builds sinograms, and runs FBP on the GPU (CIL + ASTRA), writing an
OME-Zarr series you can view and label. Two steps: **explore** one scan to build a config, then **run** the config.

## 1. Install the reconstruction dependencies

The web-app environment (`environment.yml`) does **not** include them. Add CIL, ASTRA, matplotlib and Jupyter
(x86 with an NVIDIA GPU):

```bash
conda activate pd-xray
conda install -c conda-forge -c ccpi cil=26.0.0 astra-toolbox=2.5.0 matplotlib-base jupyterlab
```

Details and the Jetson note: [installation](installation.md#conda-recommended).

## 2. Explore the scan and build a config

Open [`examples/pd-xray-tomo/explore_series.ipynb`](../examples/pd-xray-tomo/explore_series.ipynb) in Jupyter, fill in
the storage and files at the top (host/user/path, scan file, dark/flat files and datasets), then **Run All**.

It inspects one scan and chooses every setting for you, each with its reason: angles and tomograms, every dark and
flat, bad pixels, air columns and flux, bad projections, detector row bands, zingers, the Paganin width, rings, the
centre of rotation, and the value range for the series. It writes a config YAML (`CONFIG_OUT`) and finishes with a dry
run. Check the figures look sensible before trusting the config.

(No scan to explore yet? Copy the template
[`examples/pd-xray-tomo/reconstruct_series.example.yaml`](../examples/pd-xray-tomo/reconstruct_series.example.yaml)
and fill it in by hand.)

## 3. Dry run first — always

```bash
pd-xray-tomo reconstruct my_run.yaml --dry-run
```

The dry run reads nothing into the output. It prints the shapes, the angle span per tomogram (and warns if it is not
~n×180°), where the output goes and whether it resumes or replaces, the size against the free space, the RAM needed,
and a one-slab benchmark giving a **time estimate**. Read it: are the right tomograms selected, is the size and disk
space sensible, is the estimated time acceptable?

## 4. Full run — long, so detach it

Reconstruction is slow: minutes per tomogram, so a whole series can run for **hours**. Run it in a `tmux` (or
`screen`) session so logging out or a dropped SSH connection doesn't kill it:

```bash
tmux new -s recon
pd-xray-tomo reconstruct my_run.yaml --log my_run.log    # asks for the storage password, then runs
# detach with Ctrl-b then d; reattach later with:  tmux attach -t recon
```

Stopped or crashed? Run the same command again — finished tomograms are kept (`resume: true`). Full config reference
(time steps, references elsewhere, resume/overwrite, previews): [tomo.md](tomo.md#series-reconstruction-from-a-config-file-overnight-runs).

## 5. View the result

Open the `.zarr` store on the web app's [Volumes page](web_app.md#volumes), or in napari / Fiji
([tomo.md](tomo.md#viewing-volumes-napari-fiji)).

## What the pipeline does

In order, per tomogram (defaults and parameters: [tomo.md](tomo.md#default-reconstruction)):

1. **References** — average the good dark and flat frames; the darks' per-pixel std is the read noise.
2. **Detector defects** — find hot/dead/weak/saturated pixels and row bands, fill them by interpolation.
3. **Zingers** — replace pixels far above the local median.
4. **Transmission** — `T = (P − D) / (F − D)`.
5. **Flux normalisation** — divide each projection by its air signal to remove offset and drift.
6. **Paganin phase retrieval** (CIL `PaganinProcessor`) — then `−ln` gives an attenuation-like signal.
7. **Sinograms** — ring removal (CIL `RingRemover`) and edge padding against the bright rim.
8. **FBP** — CIL + ASTRA on the GPU; the centre of rotation is found automatically (mirror method).

### Contrast

- With a sample-detector gap and a small pixel, the data carry propagation-based phase contrast (edge fringes).
- Paganin single-material phase retrieval with an empirical width gives a phase-retrieved, attenuation-like volume:
  smooth, high CNR, edges slightly blurred.
- The values are not quantitative μ when the beam is polychromatic, there is no beam-hardening correction, and the
  width is not derived from δ/β.
