# SPDX-License-Identifier: MIT
"""Standalone Open-Source Release (`v2.1.0`): `CropRectoGeomNet3DV2` (16.64M) & `NeuralSheetTracerV4`.

Pure 3D local sheet-geometry & `.tifxyz` surface unwrapping toolkit for Herculaneum scroll micro-CT scans:
  - Predicts sub-voxel signed `.tifxyz` recto-face distance (`s_recto_dist`, `|zero_cross| = 0.609 vx`),
    unsigned surface distance (`u_dist`, `MAE = 0.790 vx`), 5D `O_h`-equivariant traceless nematic sheet
    normals (`phi5`), and touching-wrap seam boundaries (`seam_logit`, `0.956 F1`) inside an isolated
    `<= 2.500 mm` 3D CT crop (`0%` external mesh required).
  - `v2.1.0` upgrades `NeuralSheetTracerV4` with `step_uv=2` Heun wavefronts, 3-step slope-normalized
    damped Newton zero-crossing refinement (`s_recto(x) -> 0`), and optional `UmbilicusSpline` inward
    radial (`-r_hat`) sheet-normal polarity locking (`34_prizes.md` Exception 1).
"""

from recto_geom_v2.compliance import (
    GP27_RESERVED_Z_RANGES_L0,
    MAX_CROP_MM,
    ZeroDQComplianceError,
    assert_crop_size_legal,
    assert_training_region_legal,
)
from recto_geom_v2.model import (
    GITHUB_RELEASE_BASE_URL,
    NEMATIC_NORM,
    RELEASE_WEIGHT_SPECS,
    CropRectoGeomNet3D,
    CropRectoGeomNet3DV2,
    DualRectoGeomNet3DV2Wrapper,
    build_isotropic_3d_physics_stem_v2,
    compute_recto_geom_v2_loss,
    ensure_release_weight,
    load_recto_geom_net3d_any,
    nematic5_to_unit_normal_and_coh,
    normalize_crop_ct_robust,
    unit_normal_to_nematic5,
)
from recto_geom_v2.tracer import (
    LocalSheetTracer,
    NeuralSheetTracerV4,
    TracedCropResult,
    TracedSheet,
    export_traced_sheet_to_tifxyz,
    measure_crop_geometric_accuracy,
)
from recto_geom_v2.umbilicus import (
    UmbilicusSpline,
    orient_traced_sheets_inward,
)

__version__ = "2.1.0"

__all__ = [
    "CropRectoGeomNet3D",
    "CropRectoGeomNet3DV2",
    "DualRectoGeomNet3DV2Wrapper",
    "GITHUB_RELEASE_BASE_URL",
    "GP27_RESERVED_Z_RANGES_L0",
    "LocalSheetTracer",
    "MAX_CROP_MM",
    "NEMATIC_NORM",
    "NeuralSheetTracerV4",
    "RELEASE_WEIGHT_SPECS",
    "TracedCropResult",
    "TracedSheet",
    "UmbilicusSpline",
    "ZeroDQComplianceError",
    "assert_crop_size_legal",
    "assert_training_region_legal",
    "build_isotropic_3d_physics_stem_v2",
    "compute_recto_geom_v2_loss",
    "ensure_release_weight",
    "export_traced_sheet_to_tifxyz",
    "load_recto_geom_net3d_any",
    "measure_crop_geometric_accuracy",
    "nematic5_to_unit_normal_and_coh",
    "normalize_crop_ct_robust",
    "orient_traced_sheets_inward",
    "unit_normal_to_nematic5",
]
