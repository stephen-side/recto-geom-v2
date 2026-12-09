# CropRectoGeomNet3D-v2 & NeuralSheetTracerV4 (`v2.1.0`)

**`O_h`-Equivariant 3D Signed Recto-Face Distance Transform, Slope-Normalized Newton Zero-Crossing Refinement, Optional Umbilicus Polarity Lock, Touching-Wrap Seam Detection, and Crop-Local (`.tifxyz`) Papyrus Sheet Unwrapper for Herculaneum Micro-CT Scans**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

![PHerc0841 (022814) 0%-mesh recto tracing: v2.0.0 vs v2.1.0 Newton refinement](assets/recto_geom_v21_newton_comparison.png)

---

## What's New in `v2.1.0` (`100%` Pure MIT Code, Reusing Scratch-Trained `v2.0.0` MIT Checkpoints)

* **`step_uv=2` Heun Wavefronts + 3-Step Slope-Normalized Damped Newton Zero-Crossing Refinement (`s_recto(x) -> 0`):** Doubles UV ring-ODE sampling resolution (`step_uv: 4 -> 2`) and refines traced heightfields `h(u, v)` at full `1.0 vx` `(U, V)` pitch via `dh = clip(-0.65 * s_recto / sign(ds/dh) * max(|ds/dh|, 0.45), -0.85, +0.85)`, compensating for sub-unity empirical SDF slopes (`||grad s|| < 1`) without over-stepping. On a 24-crop held-out `PHerc0841` `#2877` audit (`12` `w00` + `12` high-curvature `022814` `256^3` crops), `step_uv=2` + 3-step Newton cuts `022814` `median |dz|` from **`1.9412 vx -> 1.5619 vx`** (`<= 1.0 vx`: `28.62% -> 34.11%`, `<= 2.0 vx`: `51.45% -> 60.72%` [`+9.27 pp`]) and `w00` `median |dz|` from **`2.2918 vx -> 1.9925 vx`** (`<= 2.0 vx`: `+5.91 pp`).
* **Optional Multi-Branch & S-Fold-Safe `UmbilicusSpline` Inward (`-r_hat`) Polarity Lock (`34_prizes.md` Exception 1):** When an optional scroll umbilicus polyline JSON is passed (`UmbilicusSpline.from_json(...)`), `NeuralSheetTracerV4` locks every traced sheet's `normal_zyx_uv` coherently toward `-r_hat` (pointing radially inward toward the scroll center), eliminating `180°` orientation flips on tight `360°` core swirls (`71.61% -> 97.13%` on `PHerc0343` 4-tile `360°` swirl, `100.0%` on `PHerc0841`). Standalone zero-umbilicus operation (`umbilicus=None`, default) remains `100%` self-contained.
* **S3-Verified `GP27_RESERVED_Z_RANGES_L0` Compliance Guard:** Updates all `13` Grand Prize 2027 Level-0 Z dimensions in `recto_geom_v2.compliance` to their exact S3 `.zarray`-verified shapes.

---

## 1. Problem Addressed (`scrollprize.org/2026_open_problems`)

In carbonized Herculaneum scroll scans (`7.9–9.6 µm`, `53–116 keV`), virtually unwrapping papyrus windings directly from 3D CT voxels faces three coupled geometric failure modes documented in [Open Problems](https://scrollprize.org/2026_open_problems):

1. **Midplane-vs-Recto Surface Offset (`1.0–2.0+ vx`):** Human-traced `.tifxyz` writing surfaces sit on the **papyrus-to-air recto shoulder**, `1.0–2.0 voxels` (`10–19 µm`) outward from the CT attenuation peak, while unsigned sheet-centerline predictors lock onto the sheet midplane or accidentally jump to the opposite **verso** face (`5–13 vx` = `50–125 µm` away).
2. **Compressed Touching-Wrap Mergers & Sheet Switches:** When adjacent windings compress together without a dark air gap, standard binary 3D U-Net surface masks merge across layers, sending downstream tracers onto the wrong winding.
3. **`±n` Sign Flips & `360°` Umbilical Core Swirls:** Vector normal regressors suffer artificial `180°` sign-boundary discontinuities (`+n` vs `-n`), while tight `360°` umbilical core swirls flip signed surface distance orientation across opposite sides of the scroll core.

**`CropRectoGeomNet3DV2` (`16.64M` parameters)** and **`NeuralSheetTracerV4`** solve all three strictly inside a single isolated `<= 2.500 mm` (`256³` at `9.366 µm`) 3D CT crop (`0%` external mesh required):

* **`O_h`-Equivariant 6-Channel 3D Physics Stem + Multi-Scale Dilated ResUNet (`dilation = 1, 2, 3, 5`):** GroupNorm + SiLU with **zero global pooling**, preserving translation and 48-way cube rotation/reflection equivariance.
* **Signed `.tifxyz` Recto-Face Distance Transform (`s_recto_dist ∈ [-6, +6]` vx) + Unsigned Distance (`u_dist ∈ [0, 6]` vx):** Trained from scratch on `184` watertight `<= 0.65 vx` bilinearly densified `.tifxyz` UV-quad cubes across `7` legal non-GP-27 scrolls (`PHerc1667` two-faced recto/verso, `PHerc0139`, `PHerc0500P2`, `PHercParis4`, `PHerc0009B`, `PHerc0814`, `PHercMAN5`), achieving **`0.609 vx` (`5.8 µm`) median zero-crossing error** (`-0.174 vx` signed bias) and **`0.790 vx` `u_dist` MAE (`80.2% <= 1.25 vx`)**.
* **Isometric 5D Symmetric Traceless Nematic Tensor `Φ(n)` (`||Φ(n) - Φ(m)||₂² = 2 sin² θ`) + `0.956-F1` Touching-Seam Head:** Eliminates `±n` sign-flip seams via a closed-form Cardano/Smith `3×3` eigensolver while carving compressed papyrus-to-papyrus contact seams.
* **`O_h`-Safe `360°` Umbilical Swirl Safeguard, Optional `UmbilicusSpline` Polarity Lock & Direct VC3D `.tifxyz` Export:** Automatically detects `360°` interior umbilical swirls via `<2(n_recto · n₀)² - 1> < 0.45` and falls back cleanly to sign-free unsigned ridge tracking (with optional `UmbilicusSpline` `-r_hat` normal orientation), exporting standard VC3D `.tifxyz` quadmeshes (`meta.json`, `x.tif`, `y.tif`, `z.tif`) and flattened papyrus-fiber slabs.

---

## 2. Held-Out `#2877` `PHerc0841` (`9.366 µm / 113 keV`) 3D Sheet-Geometry Benchmark

Evaluated zero-shot (`0%` external mesh at inference, `0` `PHerc0841` training voxels) across all `211` covering `256³` (`2.398 mm <= 2.500 mm`, `step=160`) crops (`142,512` interior `.tifxyz` ground-truth checks across `20260220213127-w00`, `20260220214732`, and `20260221022814`):

| Method (`0%` External Mesh, `256³ <= 2.40 mm` Isolated Crops) | Median `|dz|` (vx) | `<= 1.0 vx` | `<= 1.5 vx` | `<= 2.0 vx` | Median Normal Error |
| :--- | :---: | :---: | :---: | :---: | :---: |
| V1 Unsigned Midplane Baseline (`CropRectoGeomNet3D` + `TracerV3`) | `3.0115 vx` | — | `40.94%` | `51.78%` | `5.909°` |
| Standalone Single-Checkpoint `CropRectoGeomNet3DV2` (`step=200`) | `2.5208 vx` | `30.25%` | `43.73%` | `55.51%` | `6.856°` |
| **`CropRectoGeomNet3DV2` + Seam Fusion + `NeuralSheetTracerV4` (`v2.0.0`, `step_uv=4`)** | **`1.8210 vx` (`-39.5%`)** | **`31.65%`** | **`45.53%` (`+4.59%`)** | **`57.75%` (`+5.97%`)** | **`5.975°`** |

---

## 3. Installation & Quick Start

```bash
git clone https://github.com/stephen-side/recto-geom-v2.git
cd recto-geom-v2
pip install -e ".[test]"

# Optional explicit pre-download of Release v2.1.0 checkpoints (also auto-downloaded & SHA-256 verified on first load):
gh release download v2.1.0 -R stephen-side/recto-geom-v2 -D weights --clobber
sha256sum -c <(cd weights && cat SHA256SUMS.txt)  # or let load_recto_geom_net3d_any verify SHA-256 automatically

pytest -q
```

Direct HTTPS release assets ([`v2.1.0`](https://github.com/stephen-side/recto-geom-v2/releases/tag/v2.1.0)):
* [`best_recto_geom_net3d_v2.pt`](https://github.com/stephen-side/recto-geom-v2/releases/download/v2.1.0/best_recto_geom_net3d_v2.pt) (`33,320,217` B, `16.64M` params, SHA-256: `62775cad08310daff433ff9c50ab910370c8f990b54eab4133d284e29fa03453`)
* [`best_recto_geom_net3d_seam_v1.pt`](https://github.com/stephen-side/recto-geom-v2/releases/download/v2.1.0/best_recto_geom_net3d_seam_v1.pt) (`13,543,752` B, `6.76M` params, SHA-256: `5cdc242a53e7f55a43e5de0a93c4f77a1e8dc6e7eba1a67e43af06e38c3ff5b4`)

### Unwrap a `256³` Micro-CT Crop & Export Standard VC3D `.tifxyz` Quadmeshes

```python
from pathlib import Path
import numpy as np
import torch
from recto_geom_v2 import (
    NeuralSheetTracerV4,
    UmbilicusSpline,
    export_traced_sheet_to_tifxyz,
    load_recto_geom_net3d_any,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
geom_model = load_recto_geom_net3d_any("weights/best_recto_geom_net3d_v2.pt", device=device)

# Optional scroll umbilicus polyline for inward (-r_hat) recto-normal polarity locking:
umb = UmbilicusSpline.from_zyx_array(np.array([[0.0, 4096.0, 4096.0], [20000.0, 4096.0, 4096.0]]))
tracer = NeuralSheetTracerV4(
    geom_model=geom_model,
    uv_size=288,
    n_size=320,
    step_uv=2,
    newton_iters=3,
    umbilicus=umb,
    min_sheet_sep_vx=5.0,
)

ct_crop_u8 = np.zeros((256, 256, 256), dtype=np.uint8)
holder = {}
origin_l0 = (10240, 4096, 4608)
result = tracer.trace_crop(ct_crop_u8, voxel_um=9.366, device=device, ct_gpu_out=holder, crop_origin_zyx_l0=origin_l0)

for sheet in result.sheets:
    export_traced_sheet_to_tifxyz(
        result,
        sheet,
        out_dir=Path(f"unwrapped_sheets/sheet_{sheet.sheet_id:02d}.tifxyz"),
        crop_origin_zyx_l0=origin_l0,
    )
    slab_24 = tracer.sample_sheet_slab(holder["ct_t"], result, sheet, norm_mode="none")
```

### Reproduce the `#2877` `PHerc0841` `142,512`-Point Geometry Benchmark

```bash
recto-geom-v2-bench2877 \
  --geom-ckpt weights/best_recto_geom_net3d_v2.pt \
  --cache-dir ./cache_2877 \
  --step 160 \
  --step-uv 2 \
  --newton-iters 3 \
  --out-json ./eval_2877_geometry.json
```

---

## 4. Training Data Provenance & Zero-Reserved-Overlap Compliance

See [`TRAINING_PROVENANCE.json`](TRAINING_PROVENANCE.json) for full SHA-256 checkpoint digests and per-scroll cube counts:
* **100% trained from scratch** (`0` pretrained checkpoints, `0` non-commercial dependencies) on `184` `192³` cubes across **`7` legal non-GP-27 scrolls**: `PHerc1667 (62)`, `PHerc0139 (36)`, `PHerc0500P2 (21)`, `PHercParis4 (21)`, `PHerc0009B (19)`, `PHerc0814 (13)`, and `PHercMAN5 (12)`.
* **`0 / 13` Grand Prize 2027 scrolls** touched in any form; **`0` blind holdout scrolls** (`PHerc0841`, `PHerc0343`, `PHerc0306B`) touched during training or model selection.
