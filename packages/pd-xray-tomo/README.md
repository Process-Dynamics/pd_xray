# pd-xray-tomo

Tomography: raw scans in HDF5 (NXtomo, Data Exchange or a given layout), tomograms over time from projections spread
over files, angles, dark/flat references, flat/dark correction, sinograms, projection preprocessing (bad pixels and
detector bands, zingers, flux normalisation, Paganin phase retrieval; NumPy/SciPy; every stage kept on request, to show
them) and parallel-beam reconstruction
(FBP with CIL + ASTRA on the GPU: centre of rotation, rings, slices, whole tomograms slab by slab). CIL is not on pip:
`python3 install.py` in the repository sets it up (x86: conda; aarch64: built from source, FBP filtering in SciPy).

```python
from pd_xray.tomo import average_references, flat_field_correct, open_tomo_series, sinogram

with open_tomo_series(files, projections_per_tomogram=960, tomograms=[0, 10]) as series:
    dark = average_references(dark_files, "exchange/data")
    flat = average_references(flat_files, "exchange/data")
    t = flat_field_correct(series[1, 100], dark, flat)  # tomogram 10, projection 100
    s = sinogram(series, 500, time=1, dark=dark, flat=flat)  # row 500 of tomogram 10: (angle, x)
```

Install from a GitHub release with `pip install --find-links …`: see the [main
README](../../README.md#2-python-packages).

Guide: [docs/tomo.md](../../docs/tomo.md).
