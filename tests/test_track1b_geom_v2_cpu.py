# SPDX-License-Identifier: MIT
"""Pure-CPU `pytest` Verification Suite for Standalone `track1b_geom_v2_release` (`0` GPU, `0` Ink-IP Leakage)."""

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

from recto_geom_v2 import (
    CropRectoGeomNet3DV2,
    DualRectoGeomNet3DV2Wrapper,
    NeuralSheetTracerV4,
    ZeroDQComplianceError,
    assert_crop_size_legal,
    assert_training_region_legal,
    build_isotropic_3d_physics_stem_v2,
    ensure_release_weight,
    export_traced_sheet_to_tifxyz,
    load_recto_geom_net3d_any,
    nematic5_to_unit_normal_and_coh,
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


def test_compliance_guards_cpu() -> None:
    assert_crop_size_legal((256, 256, 256), 9.366)
    with pytest.raises(ZeroDQComplianceError):
        assert_crop_size_legal((288, 288, 288), 9.366)
    with pytest.raises(ZeroDQComplianceError):
        assert_training_region_legal("PHerc0800", (16200, 16456), purpose="train")
    with pytest.raises(ZeroDQComplianceError):
        assert_training_region_legal("PHerc0841", (1000, 1256), purpose="train")
    assert_training_region_legal("PHerc0841", (1000, 1256), purpose="eval_only")


def test_weights_provenance_and_loader_modes_cpu() -> None:
    prov = json.loads((RELEASE_ROOT / "TRAINING_PROVENANCE.json").read_text(encoding="utf-8"))
    assert prov["ink_detection_weights_included"] is False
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


def test_tracer_v4_laminar_vs_360_swirl_and_tifxyz_export_cpu(tmp_path: Path) -> None:
    dev = torch.device("cpu")
    v2_p = RELEASE_ROOT / "weights" / "best_recto_geom_net3d_v2.pt"
    geom_model = load_recto_geom_net3d_any(v2_p, dev, use_v1_seam_fusion=True)
    tr = NeuralSheetTracerV4(geom_model=geom_model, recto_snap_blend=0.85, uv_size=96, n_size=112, octant_patch_side=80)

    _, yy, xx = np.meshgrid(
        np.arange(80, dtype=np.float32),
        np.arange(80, dtype=np.float32),
        np.arange(80, dtype=np.float32),
        indexing="ij",
    )
    # 1. Laminar / S-fold scroll arc -> preserves 100% V2 recto-face snap!
    bend = 7.5 * np.sin((yy - 40.0) / 20.0)
    ct_lam = np.clip(38.0 + 115.0 * np.exp(-0.5 * (((xx - 40.0 - bend) % 12.0 - 6.0) / 2.0) ** 2), 8.0, 240.0).astype(np.uint8)
    res_lam = tr.trace_crop(ct_lam, 9.366, device=dev)
    assert len(res_lam.sheets) >= 2
    assert res_lam.nematic_coherence >= 0.55
    assert not tr.last_unsigned_swirl_fallback
    assert abs(tr.last_eff_recto_snap_blend - 0.85) < 1e-6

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

    # 2. 360-deg concentric cylindrical umbilical swirl -> triggers O_h unsigned-ridge fallback!
    rad = np.hypot(yy - 40.0, xx - 40.0) + 1.8 * np.arctan2(yy - 40.0, xx - 40.0)
    ct_swirl = np.clip(35.0 + 118.0 * np.exp(-0.5 * ((rad % 11.5 - 5.75) / 1.9) ** 2), 8.0, 240.0).astype(np.uint8)
    res_sw = tr.trace_crop(ct_swirl, 8.640, device=dev)
    assert len(res_sw.sheets) >= 2
    assert tr.last_unsigned_swirl_fallback is True
    assert tr.last_eff_recto_snap_blend == 0.0


def test_zero_ink_ip_and_zero_eval_cache_leakage() -> None:
    """Static firewall test proving zero proprietary Phase 6/7 ink-reader imports, weights, or eval_only data."""
    forbidden_patterns = [
        r"track3_3d_ink",
        r"StrokeSharp",
        r"strokesharp",
        r"DiffUnwrap",
        r"diffunwrap",
        r"phase7_breakthrough",
        r"best_p72_",
        r"dinovol",
        r"eval_only_",
        r"DO_NOT_TRAIN_OR_PUBLISH",
        r"personal_assitant",
        r"lamho",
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
        assert is_text or fp.parent == (RELEASE_ROOT / "weights"), f"Unexpected file in release: {fp}"
        if is_text:
            txt = fp.read_text(encoding="utf-8")
            m = rx.search(txt)
            assert m is None, f"Forbidden ink-IP / internal token {m.group(0)!r} found in {fp.relative_to(RELEASE_ROOT)}!"
            checked += 1
    assert checked >= 7
