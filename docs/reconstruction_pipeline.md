# Reconstruction pipeline (067_Al5CuFeSi_01_RT_LQ, 2026-12-04)

Raw counts become cleaned transmission, then Paganin phase retrieval, then sinograms, then an FBP volume. Phase contrast comes from the setup. Paganin turns it into a smooth, attenuation-like image before reconstruction.

```mermaid
flowchart TD
    classDef key fill:#e67e22,stroke:#a04000,color:#fff,stroke-width:3px
    classDef side fill:#fff,stroke:#8e44ad,stroke-dasharray:4 3,color:#2c3e50

    subgraph acq ["Acquisition (TOMCAT, already done)"]
        n1_acq["Parallel-beam synchrotron<br/>polychromatic beam, 4 mm Fe filter<br/>Propagation-based phase contrast:<br/>sample-detector distance 100 mm, pixel 1.1 µm<br/>LuAG:Ce 50 µm scintillator, 10x optics, 0.995 ms exposure<br/>960 projections over 11.34-191.22°, step 0.189°<br/>2016×2016 px, 12-bit, max 4095"]
    end

    subgraph read ["Read raw data (HDF5)"]
        n2_read["File 067_Al5CuFeSi_01_RT_LQ.h5<br/>exchange/data is a virtual dataset VDS of 12 source files<br/>open_tomo_scan gives projections, darks, flats, angles in degrees<br/>Read lazily: 96 detector rows per slab<br/>plus row margin so slabs equal one block"]
    end

    subgraph refs ["References"]
        n3_refs["Darks = mean of frames 2:, frames 0, 1 bad<br/>per-pixel std = read noise<br/>Flats = mean of frames 1:, frame 0 bad<br/>Projections 1:, 959 used, frame 0 bad"]
    end

    subgraph defects ["Detector defects"]
        n4_defects["find_defects: hot, dead, weak, saturated, flat outliers<br/>82 hot + 15 dead<br/>plus find_projection_defects: row bands 952-953, 1006-1009,<br/>1062-1063, 1078, 5-8 %, which caused a central disc<br/>7147 px filled by vertical linear interpolation, fill_defects<br/>in projections, darks and flats"]
    end

    subgraph zing ["Zingers"]
        n5_zing["Pixels > 5 Poisson σ plus read noise<br/>above the 3x3 median<br/>replaced by the median"]
    end

    subgraph trans ["Transmission"]
        n6_trans["T = (P - D) / (F - D)<br/>unlit pixels T = 1"]
    end

    subgraph flux ["Flux normalisation"]
        n7_flux["Divide each projection by its mean T<br/>in air columns 5:50 and 2004:2013<br/>air = 1<br/>projections are only 0.33 of flats, drifting"]
    end

    subgraph phase ["Phase retrieval: Paganin (CIL PaganinProcessor)"]
        n8_paganin["Filter only: 1 / (1 + w²k²)<br/>width w = 3 px, α = 9 px²<br/>not a physical δ/β: polychromatic beam, energy unknown<br/>edge padding 18 px to an even size, CIL odd-size shift bug<br/>then -ln gives attenuation-like projected signal"]
    end

    subgraph sino ["Sinograms"]
        n9_sino["Reorder angle, row, column to one sinogram per row<br/>ring removal CIL RingRemover:<br/>wavelet-FFT, decNum 4, db10, σ 1.5<br/>edge padding 256 columns each side, against the bright rim"]
    end

    subgraph recon ["Reconstruction"]
        n10_fbp["FBP with CIL + ASTRA on the GPU<br/>parallel-beam geometry, Shepp-Logan filter, cutoff 1.0<br/>centre offset -1.74 px<br/>axis column 1005.76, mirror method<br/>same at every height: no tilt"]
    end

    subgraph out ["Output"]
        n11_out["HDF5 volume, axes z, y, x<br/>2016³ float32, units 1/pixel, 33 GB<br/>one slice per chunk, attributes store all settings<br/>660 s for the full volume"]
    end

    n12_left["Left: thin streak on rotation axis, weak horizontal texture.<br/>Open: Paganin 3 vs 5 px"]
    n13_side["Without Paganin: plain -ln T = attenuation contrast + edge fringes<br/>CNR 1.4 → 8-11 with Paganin"]

    n1_acq --> n2_read
    n2_read --> n3_refs
    n3_refs --> n4_defects
    n4_defects --> n5_zing
    n5_zing --> n6_trans
    n6_trans --> n7_flux
    n7_flux --> n8_paganin
    n8_paganin --> n9_sino
    n9_sino --> n10_fbp
    n10_fbp --> n11_out
    n11_out -.-> n12_left
    n13_side -.- n8_paganin

    class n8_paganin key
    class n13_side side
```

## Contrast

- The data are propagation-based phase contrast (edge fringes, from the 100 mm distance and the 1.1 µm pixels).
- Paganin single-material phase retrieval was applied with an empirical width (3 px), so the volume is phase-retrieved "attenuation-like" contrast: smooth, high CNR, edges slightly blurred (edge σ ~1.9 px).
- The values are not quantitative μ: polychromatic beam, no beam-hardening correction, width not from δ/β.
- Script: `examples/pd-xray-tomo/reconstruct_corrected.py`; settings table: `docs/tomo.md`, "Default reconstruction".
