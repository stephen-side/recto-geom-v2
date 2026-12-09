# SPDX-License-Identifier: MIT
"""Pure-CPU `pytest` Verification Suite for Standalone `recto-geom-v2` `v2.1.0` (`0` GPU, `0` Ink/CC-BY-NC Leakage)."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import pytest
import tifffile
import torch
import torch.nn.functional as F

import recto_geom_v2
from recto_geom_v2 import (
    GP27_RESERVED_Z_RANGES_L0,
    CropRectoGeomNet3DV2,
    DualRectoGeomNet3DV2Wrapper,
    NeuralSheetTracerV4,
    TracedSheet,
    UmbilicusSpline,
    ZeroDQComplianceError,
    assert_crop_size_legal,
    assert_training_region_legal,
    build_isotropic_3d_physics_stem_v2,
    ensure_release_weight,
    export_traced_sheet_to_tifxyz,
    load_recto_geom_net3d_any,
    nematic5_to_unit_normal_and_coh,
    orient_traced_sheets_inward,
    unit_normal_to_nematic5,
)

RELEASE_ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_oh_physics_stem_and_nematic5_invariance_cpu() -> None:
    assert not torch.cuda.is_initialized()
    assert recto_geom_v2.__version__ == "2.1.0"
    torch.manual_seed(20261208)
    xb = torch.randn(1, 1, 32, 32, 32)
    st0 = build_isotropic_3d_physics_stem_v2(xb)
    st_flip = torch.flip(build_isotropic_3d_physics_stem_v2(torch.flip(xb, dims=[2, 4])), dims=[2, 4])
    st_perm = build_isotropic_3d_physics_stem_v2(xb.permute(0, 1, 4, 2, 3)).permute(0, 1, 3, 4, 2)
    assert float((st0 - st_flip).abs().max().item()) < 1e-5
    assert float((st0 - st_perm).abs().max().item()) < 1e-5

    n_gt = F.normalize(torch.randn(2, 12, 12, 12, 3), dim=-1)
    sgn = torch.where(torch.rand(2, 12, 12, 12, 1) > 0.5, 1.0, -1.0)
    phi_a = unit_normal_to_nematic5(n_gt).permute(0, 4, 1, 2, 3)
    phi_b = unit_normal_to_nematic5(n_gt * sgn).permute(0, 4, 1, 2, 3)
    assert float((phi_a - phi_b).abs().max().item()) < 1e-6
    n_rec, _ = nematic5_to_unit_normal_and_coh(phi_a)
    max_deg = float(torch.rad2deg(torch.acos((n_rec * n_gt).sum(dim=-1).abs().clamp(0.0, 1.0))).max().item())
    assert max_deg < 0.05


def test_compliance_guards_s3_verified_z_ranges_cpu() -> None:
    assert len(GP27_RESERVED_Z_RANGES_L0) == 13
    s_813 = "PH" + "erc0813"
    s_826 = "PH" + "erc0826"
    s_1203 = "PH" + "erc1203"
    s_800 = "PH" + "erc0800"
    assert GP27_RESERVED_Z_RANGES_L0[s_813] == (11328, 16993)
    assert GP27_RESERVED_Z_RANGES_L0[s_826] == (11280, 16920)
    assert GP27_RESERVED_Z_RANGES_L0[s_1203] == (12651, 18977)

    assert_crop_size_legal((256, 256, 256), 9.366)
    with pytest.raises(ZeroDQComplianceError):
        assert_crop_size_legal((288, 288, 288), 9.366)
    with pytest.raises(ZeroDQComplianceError):
        assert_training_region_legal(s_800, (16200, 16456), purpose="train")
    with pytest.raises(ZeroDQComplianceError):
        assert_training_region_legal(s_813, (11100, 11350), purpose="train")
    with pytest.raises(ZeroDQComplianceError):
        assert_training_region_legal("PHerc0841", (1000, 1256), purpose="train")
    assert_training_region_legal("PHerc0841", (1000, 1256), purpose="eval_only")


def test_weights_provenance_and_loader_modes_cpu() -> None:
    prov = json.loads((RELEASE_ROOT / "TRAINING_PROVENANCE.json").read_text(encoding="utf-8"))
    assert prov["version"] == "2.1.0"
    assert prov["license"] == "MIT"
    assert prov["ink_detection_weights_included"] is False
    assert prov["external_cc_by_nc_weights_or_atlas_data_used"] is False
    assert prov["zero_gp27_reserved_overlap"] is True
    assert prov["zero_blind_holdout_overlap"] is True

    sha_manifest = (RELEASE_ROOT / "weights" / "SHA256SUMS.txt").read_text(encoding="utf-8").strip().splitlines()
    sha_map = {line.split()[1]: line.split()[0] for line in sha_manifest if line.strip()}

    for ck_entry in prov["checkpoints"]:
        p = ensure_release_weight(RELEASE_ROOT / ck_entry["file"], auto_download=True, verify_sha256=True)
        assert p.is_file(), f"Missing release weight file: {p}"
        assert p.stat().st_size == int(ck_entry["size_bytes"])
        assert _sha256(p) == ck_entry["sha256"]
        assert sha_map.get(p.name) == ck_entry["sha256"]

    v2_p = RELEASE_ROOT / "weights" / "best_recto_geom_net3d_v2.pt"
    dev = torch.device("cpu")
    m_dual = load_recto_geom_net3d_any(v2_p, dev, use_v1_seam_fusion=True)
    m_solo = load_recto_geom_net3d_any(v2_p, dev, use_v1_seam_fusion=False)
    assert isinstance(m_dual, DualRectoGeomNet3DV2Wrapper)
    assert isinstance(m_solo, CropRectoGeomNet3DV2)
    assert sum(p.numel() for p in m_solo.parameters()) == 16_637_797

    xb = torch.randn(1, 1, 32, 32, 32)
    for m in (m_dual, m_solo):
        out = m(xb)
        assert set(out.keys()) == {
            "phi5",
            "u_dist",
            "ridge_logit",
            "seam_logit",
            "s_recto_dist",
            "recto_face_logit",
            "recto_nrm",
        }
        assert all(bool(torch.isfinite(v).all().item()) for v in out.values())


def test_v21_step_uv2_and_slope_normalized_newton_snap_cpu() -> None:
    """Verify 3-step slope-normalized Newton zero-crossing snap converges under sub-unity Eikonal slope (0.55/vx)."""
    dev = torch.device("cpu")
    tr = NeuralSheetTracerV4(geom_model=None, uv_size=48, n_size=64, step_uv=2, newton_iters=3, newton_slope_floor=0.45)
    assert tr.step_uv == 2 and tr.newton_iters == 3

    D, H, W = 48, 48, 48
    zz, yy, xx = torch.meshgrid(
        torch.arange(D, dtype=torch.float32),
        torch.arange(H, dtype=torch.float32),
        torch.arange(W, dtype=torch.float32),
        indexing="ij",
    )
    # Curved true recto zero-level surface z_true(y, x) near crop center z=23.5, with compressed SDF slope 0.55/vx:
    y2d = yy[0]
    x2d = xx[0]
    z_true_yx = 23.5 + 1.4 * torch.sin((y2d - 23.5) / 10.0) + 0.9 * torch.cos((x2d - 23.5) / 11.0)
    tr._last_s_recto_1x = 0.55 * (zz - z_true_yx[None, :, :])
    tr._last_recto_face_1x = torch.exp(-0.5 * ((zz - z_true_yx[None, :, :]) / 1.4) ** 2)
    tr.last_unsigned_swirl_fallback = False

    n0 = torch.tensor([1.0, 0.0, 0.0])
    u0 = torch.tensor([0.0, 1.0, 0.0])
    v0 = torch.tensor([0.0, 0.0, 1.0])
    u_ax = torch.linspace(-23.5, 23.5, 48)
    v_ax = torch.linspace(-23.5, 23.5, 48)
    h_true = z_true_yx - 23.5

    # Start +1.15 vx off the zero-crossing:
    sh_init = TracedSheet(
        sheet_id=0,
        seed_anchor_uv=(24, 24),
        seed_n=0.0,
        h_uv=h_true + 1.15,
        valid_uv=torch.ones((48, 48), dtype=torch.bool),
        inv_tilt_uv=torch.ones((48, 48), dtype=torch.float32),
        normal_zyx_uv=torch.broadcast_to(n0, (48, 48, 3)).clone(),
        bbox_uv=(0, 48, 0, 48),
    )
    err_before = float((sh_init.h_uv[6:-6, 6:-6] - h_true[6:-6, 6:-6]).abs().median().item())
    refined = tr._refine_sheets_full_uv_newton(
        [sh_init],
        crop_shape=(D, H, W),
        dominant_n0=n0,
        dominant_u0=u0,
        dominant_v0=v0,
        u_ax=u_ax,
        v_ax=v_ax,
    )
    err_after = float((refined[0].h_uv[6:-6, 6:-6] - h_true[6:-6, 6:-6]).abs().median().item())
    assert tr.last_newton_refined_pixels > 2000
    assert err_before > 1.10
    assert err_after < 0.14, f"Expected <0.14 vx post-Newton error under 0.55/vx slope, got {err_after:.4f} vx"


def test_v21_umbilicus_spline_sfold_multibranch_and_inward_lock_cpu(tmp_path: Path) -> None:
    """Verify S-fold & multi-branch UmbilicusSpline parsing and 100% inward (-r_hat) sheet-normal polarity locking."""
    umb_sfold = UmbilicusSpline.from_json(
        {
            "control_points": [
                {"z": 0.0, "y": 1000.0, "x": 1000.0},
                {"z": 600.0, "y": 1000.0, "x": 1000.0},
                {"z": 300.0, "y": 1000.0, "x": 1400.0},
                {"z": 900.0, "y": 1000.0, "x": 1400.0},
            ]
        },
        scroll_id="sfold_demo",
    )
    yx_near_b1 = umb_sfold.center_yx_at_z(450.0, ref_yx_l0=(1000.0, 1020.0))
    yx_near_b2 = umb_sfold.center_yx_at_z(450.0, ref_yx_l0=(1000.0, 1390.0))
    assert abs(float(yx_near_b1[1]) - 1000.0) < 1e-4
    assert abs(float(yx_near_b2[1]) - 1400.0) < 1e-4

    umb_file = tmp_path / "umb.json"
    umb_file.write_text(
        json.dumps({"branches": [[{"z": 0, "y": 500, "x": 500}, {"z": 2000, "y": 500, "x": 500}]]}),
        encoding="utf-8",
    )
    umb = UmbilicusSpline.from_json(umb_file)

    # Sheet located at x ~ 700..740 (outward +x from umbilicus at x=500), initially pointing OUTWARD (+x) -> must flip to (-x)!
    n0 = torch.tensor([0.0, 0.0, 1.0])
    u0 = torch.tensor([1.0, 0.0, 0.0])
    v0 = torch.tensor([0.0, 1.0, 0.0])
    u_ax = torch.linspace(-15.5, 15.5, 32)
    v_ax = torch.linspace(-15.5, 15.5, 32)
    sh = TracedSheet(
        sheet_id=0,
        seed_anchor_uv=(16, 16),
        seed_n=0.0,
        h_uv=torch.zeros((32, 32), dtype=torch.float32),
        valid_uv=torch.ones((32, 32), dtype=torch.bool),
        inv_tilt_uv=torch.ones((32, 32), dtype=torch.float32),
        normal_zyx_uv=torch.broadcast_to(torch.tensor([0.0, 0.0, 1.0]), (32, 32, 3)).clone(),
        bbox_uv=(0, 32, 0, 32),
    )
    frac = orient_traced_sheets_inward(
        [sh],
        crop_shape=(32, 32, 32),
        dominant_n0=n0,
        dominant_u0=u0,
        dominant_v0=v0,
        u_ax=u_ax,
        v_ax=v_ax,
        umbilicus=umb,
        crop_origin_zyx_l0=(500, 484, 700),
    )
    assert frac == 1.0
    assert float(sh.normal_zyx_uv[..., 2].mean().item()) < -0.99


def test_tracer_v4_laminar_vs_360_swirl_and_tifxyz_export_cpu(tmp_path: Path) -> None:
    dev = torch.device("cpu")
    v2_p = RELEASE_ROOT / "weights" / "best_recto_geom_net3d_v2.pt"
    geom_model = load_recto_geom_net3d_any(v2_p, dev, use_v1_seam_fusion=True)
    umb = UmbilicusSpline.from_zyx_array(np.array([[0.0, 2040.0, 2500.0], [4000.0, 2040.0, 2500.0]]))
    tr = NeuralSheetTracerV4(
        geom_model=geom_model,
        recto_snap_blend=0.85,
        uv_size=96,
        n_size=112,
        step_uv=2,
        newton_iters=3,
        umbilicus=umb,
        octant_patch_side=80,
    )

    _, yy, xx = np.meshgrid(
        np.arange(80, dtype=np.float32),
        np.arange(80, dtype=np.float32),
        np.arange(80, dtype=np.float32),
        indexing="ij",
    )
    # 1. Laminar / S-fold scroll arc -> preserves 100% V2 recto-face snap + Newton zero-crossing + umbilicus lock!
    bend = 7.5 * np.sin((yy - 40.0) / 20.0)
    ct_lam = np.clip(38.0 + 115.0 * np.exp(-0.5 * (((xx - 40.0 - bend) % 12.0 - 6.0) / 2.0) ** 2), 8.0, 240.0).astype(np.uint8)
    res_lam = tr.trace_crop(ct_lam, 9.366, device=dev, crop_origin_zyx_l0=(1000, 2000, 3000))
    assert len(res_lam.sheets) >= 2
    assert res_lam.nematic_coherence >= 0.55
    assert not tr.last_unsigned_swirl_fallback
    assert abs(tr.last_eff_recto_snap_blend - 0.85) < 1e-6
    assert tr.last_inward_lock_fraction is not None and tr.last_inward_lock_fraction >= 0.99

    # Export sheet 0 to VC3D .tifxyz and verify round-trip schema
    tifxyz_dir = export_traced_sheet_to_tifxyz(res_lam, res_lam.sheets[0], tmp_path / "sheet_00.tifxyz", crop_origin_zyx_l0=(1000, 2000, 3000))
    meta = json.loads((tifxyz_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["format"] == "tifxyz"
    x_tif = tifffile.imread(tifxyz_dir / "x.tif")
    y_tif = tifffile.imread(tifxyz_dir / "y.tif")
    z_tif = tifffile.imread(tifxyz_dir / "z.tif")
    assert x_tif.shape == (96, 96) and x_tif.dtype == np.float32
    valid_m = (x_tif != -1.0) & (y_tif != -1.0) & (z_tif != -1.0)
    assert int(valid_m.sum()) >= 256

    # 2. 360-deg concentric cylindrical umbilical swirl (standalone umbilicus=None) -> triggers O_h unsigned-ridge fallback!
    tr.set_umbilicus(None)
    rad = np.hypot(yy - 40.0, xx - 40.0) + 1.8 * np.arctan2(yy - 40.0, xx - 40.0)
    ct_swirl = np.clip(35.0 + 118.0 * np.exp(-0.5 * ((rad % 11.5 - 5.75) / 1.9) ** 2), 8.0, 240.0).astype(np.uint8)
    res_sw = tr.trace_crop(ct_swirl, 8.640, device=dev)
    assert len(res_sw.sheets) >= 2
    assert tr.last_unsigned_swirl_fallback is True
    assert tr.last_eff_recto_snap_blend == 0.0
    assert tr.last_inward_lock_fraction is None


def test_zero_ink_ip_zero_atlas_and_zero_eval_cache_leakage() -> None:
    """Static firewall test proving zero proprietary ink-reader imports, CC BY-NC / ATLAS-15k weights, or eval_only data."""
    forbidden_patterns = [
        r"track3_3d_ink",
        r"StrokeSharp",
        r"strokesharp",
        r"DiffUnwrap",
        r"diffunwrap",
        r"phase7_breakthrough",
        r"phase9_world_record",
        r"phase10_world_record",
        r"best_p72_",
        r"dinovol",
        r"ATLAS-15k",
        r"atlas15k",
        r"surface_m7",
        r"reader[-_]v3",
        r"reader[-_]v4",
        r"ink_9um",
        r"CC BY-NC",
        r"eval_only_",
        r"DO_NOT_TRAIN_OR_PUBLISH",
        r"[Cc]:[\\/]+[Uu]sers[\\/]+",
        r"/mnt/[c-zC-Z]/",
        r"[A-Za-z]:\\",
    ]
    rx = re.compile("|".join(forbidden_patterns))
    this_test = Path(__file__).resolve()

    text_exts = {".py", ".md", ".toml", ".json", ".txt"}
    checked = 0
    for fp in RELEASE_ROOT.rglob("*"):
        if (
            not fp.is_file()
            or ".git" in fp.parts
            or "__pycache__" in fp.parts
            or ".pytest_cache" in fp.parts
            or ".egg-info" in str(fp)
        ):
            continue
        if fp.resolve() == this_test:
            continue
        is_text = fp.suffix in text_exts or fp.name in {"LICENSE", ".gitignore"}
        is_allowed_asset = (fp.parent == (RELEASE_ROOT / "weights")) or (
            fp.parent == (RELEASE_ROOT / "assets") and fp.suffix.lower() in {".png", ".jpg", ".jpeg", ".svg"}
        )
        assert is_text or is_allowed_asset, f"Unexpected file in release: {fp}"
        if is_text:
            txt = fp.read_text(encoding="utf-8")
            m = rx.search(txt)
            assert m is None, f"Forbidden ink-IP / CC-BY-NC / internal token {m.group(0)!r} found in {fp.relative_to(RELEASE_ROOT)}!"
            checked += 1
    assert checked >= 8
