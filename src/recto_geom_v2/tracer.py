# SPDX-License-Identifier: MIT
"""Standalone `LocalSheetTracer` & `NeuralSheetTracerV4` + VC3D `.tifxyz` Quadmesh Exporter.

100% Crop-Only (`<= 2.500 mm`), `0%` External Mesh, `O_h` Swirl-Safe 3D Papyrus Sheet Unwrapper:
  - Predicts `(n_s2, coh_s2, carved_ridge_1x, recto_face_1x, s_recto_1x)` inside an isolated `256^3` CT crop
    via WDDM-safe `160^3` raised-cosine octants.
  - Integrates curved sheet heightfields `h(u, v)` along the crop's dominant nematic frame `(n0, u0, v0)`
    using 9-anchor Heun predictor-corrector ring wavefronts + sub-voxel `.tifxyz` recto-face locking.
  - Protects tight `360°` cylindrical umbilical swirls via `O_h`-invariant `<2*(recto_nrm . n0)^2 - 1>`
    orientation-consistency & `nematic_coherence` gating.
  - Exports any traced sheet directly to standard VC3D `.tifxyz` quadmesh directories (`meta.json`, `x.tif`,
    `y.tif`, `z.tif`) plus optional flattened papyrus-fiber PNG/TIFF renders (`34_prizes.md` L392 & L416).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
import uuid

import cv2
import numpy as np
import tifffile
import torch
import torch.nn as nn
import torch.nn.functional as F

from recto_geom_v2.compliance import assert_crop_size_legal
from recto_geom_v2.model import (
    _analytic_sym3x3_principal,
    nematic5_to_unit_normal_and_coh,
    normalize_crop_ct_robust,
)
from recto_geom_v2.umbilicus import UmbilicusSpline, orient_traced_sheets_inward


@dataclass
class TracedSheet:
    sheet_id: int
    seed_anchor_uv: tuple[int, int]
    seed_n: float
    h_uv: torch.Tensor                  # (U, V) float32 height in n_ax coordinates (voxels from center along n0)
    valid_uv: torch.Tensor              # (U, V) bool
    inv_tilt_uv: torch.Tensor           # (U, V) float32 1 / sqrt(1 + h_u^2 + h_v^2)
    normal_zyx_uv: torch.Tensor         # (U, V, 3) float32 true local unit normal in world (z, y, x)
    bbox_uv: tuple[int, int, int, int]  # (u0, u1, v0, v1)


@dataclass
class TracedCropResult:
    crop_shape: tuple[int, int, int]
    voxel_um: float
    dominant_n0: torch.Tensor   # (3,) zyx
    dominant_u0: torch.Tensor   # (3,) zyx
    dominant_v0: torch.Tensor   # (3,) zyx
    nematic_coherence: float
    u_ax: torch.Tensor          # (U,) float32 offsets from crop center
    v_ax: torch.Tensor          # (V,) float32 offsets from crop center
    n_ax: torch.Tensor          # (N_n,) float32 offsets from crop center
    med_base: float
    iqr_base: float
    med_otsu: float
    iqr_otsu: float
    t_otsu: float
    n_hat_stride2: torch.Tensor  # (D//2, H//2, W//2, 3) float32 world zyx unit normal
    coh_stride2: torch.Tensor    # (D//2, H//2, W//2) float32 planar coherence
    sheets: list[TracedSheet]
    elapsed_ms: float
    med_lam: float = 128.0
    iqr_lam: float = 30.0


def _gauss_1d(sigma: float, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    rad = max(1, int(math.ceil(3.0 * sigma)))
    x = torch.arange(-rad, rad + 1, device=device, dtype=dtype)
    k = torch.exp(-0.5 * (x / max(sigma, 1e-4)) ** 2)
    return k / k.sum()


def _sep_smooth_3d_grouped(x_bcdhw: torch.Tensor, sigmas_zyx: tuple[float, float, float]) -> torch.Tensor:
    c = x_bcdhw.shape[1]
    out = x_bcdhw
    sz, sy, sx = sigmas_zyx
    if sx > 0.05:
        kx = _gauss_1d(sx, out.device, out.dtype)
        rx = kx.numel() // 2
        out = F.conv3d(F.pad(out, (rx, rx, 0, 0, 0, 0), mode="replicate"), kx.view(1, 1, 1, 1, -1).expand(c, 1, 1, 1, -1), groups=c)
    if sy > 0.05:
        ky = _gauss_1d(sy, out.device, out.dtype)
        ry = ky.numel() // 2
        out = F.conv3d(F.pad(out, (0, 0, ry, ry, 0, 0), mode="replicate"), ky.view(1, 1, 1, -1, 1).expand(c, 1, 1, -1, 1), groups=c)
    if sz > 0.05:
        kz = _gauss_1d(sz, out.device, out.dtype)
        rz = kz.numel() // 2
        out = F.conv3d(F.pad(out, (0, 0, 0, 0, rz, rz), mode="replicate"), kz.view(1, 1, -1, 1, 1).expand(c, 1, -1, 1, 1), groups=c)
    return out


def _sep_smooth_2d(x_bchw: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0.05:
        return x_bchw
    c = x_bchw.shape[1]
    k = _gauss_1d(sigma, x_bchw.device, x_bchw.dtype)
    r = k.numel() // 2
    out = F.conv2d(F.pad(x_bchw, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    out = F.conv2d(F.pad(out, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)
    return out


def _crop_intensity_stats(ct_t: torch.Tensor) -> tuple[float, float, float, float, float]:
    flat = ct_t.reshape(-1)[::32]
    nz = flat[flat > 1.0]
    if nz.numel() < 64:
        return 128.0, 30.0, 128.0, 30.0, 60.0
    q_b = torch.quantile(nz, torch.tensor([0.25, 0.50, 0.75], device=ct_t.device))
    med_b = float(q_b[1].item())
    iqr_b = max(float((q_b[2] - q_b[0]).item()), 5.0)

    fg = nz[nz > 5.0]
    if fg.numel() < 64:
        return med_b, iqr_b, med_b, iqr_b, med_b * 0.5
    fg_np = fg[:: max(1, fg.numel() // 16384)].cpu().numpy().astype(np.uint8)
    t_otsu, _ = cv2.threshold(fg_np.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    pap = fg[fg >= float(t_otsu)]
    if pap.numel() < 32:
        pap = fg
    q_o = torch.quantile(pap, torch.tensor([0.25, 0.50, 0.75], device=ct_t.device))
    med_o = float(q_o[1].item())
    iqr_o = max(float((q_o[2] - q_o[0]).item()), 5.0)
    return med_b, iqr_b, med_o, iqr_o, float(t_otsu)


class LocalSheetTracer:
    """Classical Anisotropic Structure-Tensor 3D Sheet Tracer & Base Ring-ODE Engine (`<= 2.500 mm` crop)."""

    def __init__(
        self,
        *,
        sigma_deriv: float = 1.0,
        sigma_integ: float = 3.6,
        uv_size: int = 288,
        n_size: int = 320,
        step_uv: int = 4,
        min_sheet_sep_vx: float = 5.6,
        search_half_vx: float = 2.0,
        slope_clamp: float = 1.65,
        alpha_lock: float = 0.20,
    ) -> None:
        self.sigma_deriv = float(sigma_deriv)
        self.sigma_integ = float(sigma_integ)
        self.uv_size = int(uv_size)
        self.n_size = int(n_size)
        self.step_uv = int(step_uv)
        self.min_sheet_sep_vx = float(min_sheet_sep_vx)
        self.search_half_vx = float(search_half_vx)
        self.slope_clamp = float(slope_clamp)
        self.alpha_lock = float(alpha_lock)
        self._ring_cache_np: dict[tuple[int, int, int, int], list[tuple[np.ndarray, ...]]] = {}

    def _get_anchor_rings_np(self, ua: int, va: int, U_ds: int, V_ds: int) -> list[tuple[np.ndarray, ...]]:
        key = (ua, va, U_ds, V_ds)
        cached = self._ring_cache_np.get(key)
        if cached is not None:
            return cached

        uu, vv = np.meshgrid(np.arange(U_ds, dtype=np.int64), np.arange(V_ds, dtype=np.int64), indexing="ij")
        rdist = np.maximum(np.abs(uu - ua), np.abs(vv - va))
        max_r = int(rdist.max())
        nbr_shifts = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

        rings: list[tuple[np.ndarray, ...]] = []
        for r in range(1, max_r + 1):
            ur_np, vr_np = np.nonzero(rdist == r)
            M = len(ur_np)
            if M == 0:
                continue
            nu = np.zeros((M, 3), dtype=np.int64)
            nv = np.zeros((M, 3), dtype=np.int64)
            step_u = np.zeros((M, 3), dtype=np.float32)
            step_v = np.zeros((M, 3), dtype=np.float32)
            base_w = np.zeros((M, 3), dtype=np.float32)
            for m in range(M):
                u_m, v_m = int(ur_np[m]), int(vr_np[m])
                slot = 0
                for du, dv in nbr_shifts:
                    un, vn = u_m + du, v_m + dv
                    if 0 <= un < U_ds and 0 <= vn < V_ds and rdist[un, vn] == r - 1:
                        if slot < 3:
                            nu[m, slot] = un
                            nv[m, slot] = vn
                            step_u[m, slot] = float(-du * self.step_uv)
                            step_v[m, slot] = float(-dv * self.step_uv)
                            base_w[m, slot] = 1.0 if (du == 0 or dv == 0) else 0.7071
                            slot += 1
            rings.append((ur_np, vr_np, nu, nv, step_u, step_v, base_w))
        self._ring_cache_np[key] = rings
        return rings

    @torch.inference_mode()
    def sample_sheet_slab(
        self,
        ct_t: torch.Tensor,
        res: TracedCropResult,
        sheet: TracedSheet,
        *,
        d_half: float = 11.5,
        d_slices: int = 24,
        norm_mode: str = "none",
    ) -> torch.Tensor:
        """Sample `(d_slices, H_b, W_b)` normal-aligned flattened CT slab along the sheet's local unit normal."""
        D, H, W = res.crop_shape
        bu0, bu1, bv0, bv1 = sheet.bbox_uv
        u_sub = res.u_ax[bu0:bu1, None]
        v_sub = res.v_ax[None, bv0:bv1]
        h_sub = sheet.h_uv[bu0:bu1, bv0:bv1]
        nrm_sub = sheet.normal_zyx_uv[bu0:bu1, bv0:bv1]

        c_zyx = torch.tensor([(D - 1) * 0.5, (H - 1) * 0.5, (W - 1) * 0.5], device=ct_t.device)
        n0, u0, v0 = res.dominant_n0, res.dominant_u0, res.dominant_v0
        sz = c_zyx[0] + h_sub * n0[0] + u_sub * u0[0] + v_sub * v0[0]
        sy = c_zyx[1] + h_sub * n0[1] + u_sub * u0[1] + v_sub * v0[1]
        sx = c_zyx[2] + h_sub * n0[2] + u_sub * u0[2] + v_sub * v0[2]

        d_offs = torch.linspace(-d_half, d_half, d_slices, device=ct_t.device).view(d_slices, 1, 1)
        qz = sz[None] + d_offs * nrm_sub[..., 0][None]
        qy = sy[None] + d_offs * nrm_sub[..., 1][None]
        qx = sx[None] + d_offs * nrm_sub[..., 2][None]

        grid = torch.stack(
            [
                (qx / max(float(W - 1), 1.0)) * 2.0 - 1.0,
                (qy / max(float(H - 1), 1.0)) * 2.0 - 1.0,
                (qz / max(float(D - 1), 1.0)) * 2.0 - 1.0,
            ],
            dim=-1,
        )[None]
        raw_slab = F.grid_sample(ct_t[None, None], grid, mode="bilinear", padding_mode="border", align_corners=True)[0, 0]
        if norm_mode == "none":
            return raw_slab
        val_sub = sheet.valid_uv[bu0:bu1, bv0:bv1].float()[None]
        med, iqr = (res.med_lam, res.iqr_lam) if norm_mode == "lam_zone" else (res.med_base, res.iqr_base)
        return torch.clamp((raw_slab - med) / iqr, -4.0, 4.0) * val_sub


class NeuralSheetTracerV4(LocalSheetTracer):
    """`CropRectoGeomNet3DV2`-powered crop-only 3D sheet tracer with sub-voxel `.tifxyz` recto-face locking."""

    def __init__(
        self,
        geom_model: nn.Module | None = None,
        *,
        neural_weight: float = 0.90,
        ring_tether_alpha: float = 0.26,
        ring_tether_half_vx: float = 1.6,
        recto_snap_half_vx: float = 3.25,
        recto_snap_blend: float = 0.85,
        octant_patch_side: int = 160,
        min_sheet_sep_vx: float = 5.0,
        uv_size: int = 288,
        n_size: int = 320,
        step_uv: int = 2,
        slope_clamp: float = 2.65,
        newton_iters: int = 3,
        newton_damping: float = 0.65,
        newton_max_step_vx: float = 0.85,
        newton_slope_floor: float = 0.45,
        umbilicus: UmbilicusSpline | None = None,
    ) -> None:
        super().__init__(
            uv_size=uv_size,
            n_size=n_size,
            step_uv=step_uv,
            min_sheet_sep_vx=min_sheet_sep_vx,
            slope_clamp=slope_clamp,
            alpha_lock=0.0,
        )
        self.geom_model = geom_model
        self.neural_weight = float(neural_weight)
        self.ring_tether_alpha = float(ring_tether_alpha)
        self.ring_tether_half_vx = float(ring_tether_half_vx)
        self.recto_snap_half_vx = float(recto_snap_half_vx)
        self.recto_snap_blend = float(recto_snap_blend)
        self.octant_patch_side = int(octant_patch_side)
        self.newton_iters = int(newton_iters)
        self.newton_damping = float(newton_damping)
        self.newton_max_step_vx = float(newton_max_step_vx)
        self.newton_slope_floor = float(newton_slope_floor)
        self.umbilicus: UmbilicusSpline | None = umbilicus
        self.rn_sign_consistency_thr = 0.45
        self.last_eff_recto_snap_blend: float = 0.0
        self.last_rn_sign_consistency: float = 1.0
        self.last_unsigned_swirl_fallback: bool = False
        self.last_newton_refined_pixels: int = 0
        self.last_inward_lock_fraction: float | None = None
        self._last_recto_nrm_s2: torch.Tensor | None = None
        self._last_carved_ridge_unsigned_1x: torch.Tensor | None = None
        self._last_s_recto_1x: torch.Tensor | None = None
        self._last_recto_face_1x: torch.Tensor | None = None

    def set_umbilicus(self, umbilicus: UmbilicusSpline | None) -> None:
        """Attach or clear an optional `UmbilicusSpline` for inward (`-r_hat`) sheet-normal polarity locking."""
        self.umbilicus = umbilicus

    @staticmethod
    def _sample_3d_field_at_zyx(
        field_dhw: torch.Tensor,
        z_uv: torch.Tensor,
        y_uv: torch.Tensor,
        x_uv: torch.Tensor,
    ) -> torch.Tensor:
        while field_dhw.ndim > 3 and field_dhw.shape[0] == 1:
            field_dhw = field_dhw.squeeze(0)
        D, H, W = (int(v) for v in field_dhw.shape)
        grid = torch.stack(
            [
                (x_uv / max(float(W - 1), 1.0)) * 2.0 - 1.0,
                (y_uv / max(float(H - 1), 1.0)) * 2.0 - 1.0,
                (z_uv / max(float(D - 1), 1.0)) * 2.0 - 1.0,
            ],
            dim=-1,
        )[None, None]
        return F.grid_sample(field_dhw[None, None], grid, mode="bilinear", padding_mode="border", align_corners=True)[0, 0, 0]

    @torch.inference_mode()
    def _refine_sheets_full_uv_newton(
        self,
        sheets: list[TracedSheet],
        *,
        crop_shape: tuple[int, int, int],
        dominant_n0: torch.Tensor,
        dominant_u0: torch.Tensor,
        dominant_v0: torch.Tensor,
        u_ax: torch.Tensor,
        v_ax: torch.Tensor,
    ) -> list[TracedSheet]:
        """Apply 3-step slope-normalized damped Newton `s_recto(x) -> 0` refinement at full `1.0 vx` `(U, V)` pitch."""
        self.last_newton_refined_pixels = 0
        sr_1x = self._last_s_recto_1x
        rf_1x = self._last_recto_face_1x
        if (
            sr_1x is None
            or rf_1x is None
            or not sheets
            or self.newton_iters <= 0
            or self.last_unsigned_swirl_fallback
        ):
            return sheets

        D, H, W = (int(v) for v in crop_shape)
        dev = sr_1x.device
        c_zyx = torch.tensor([(D - 1) * 0.5, (H - 1) * 0.5, (W - 1) * 0.5], device=dev)
        u_g = u_ax[:, None]
        v_g = v_ax[None, :]
        eps = 0.75
        s_floor = max(float(self.newton_slope_floor), 0.10)

        refined: list[TracedSheet] = []
        total_act = 0
        for sh in sheets:
            h_cur = sh.h_uv.clone()
            orig_nrm = sh.normal_zyx_uv

            for _ in range(self.newton_iters):
                sz = c_zyx[0] + h_cur * dominant_n0[0] + u_g * dominant_u0[0] + v_g * dominant_v0[0]
                sy = c_zyx[1] + h_cur * dominant_n0[1] + u_g * dominant_u0[1] + v_g * dominant_v0[1]
                sx = c_zyx[2] + h_cur * dominant_n0[2] + u_g * dominant_u0[2] + v_g * dominant_v0[2]

                s0 = self._sample_3d_field_at_zyx(sr_1x, sz, sy, sx)
                sp = self._sample_3d_field_at_zyx(
                    sr_1x, sz + eps * dominant_n0[0], sy + eps * dominant_n0[1], sx + eps * dominant_n0[2]
                )
                sm = self._sample_3d_field_at_zyx(
                    sr_1x, sz - eps * dominant_n0[0], sy - eps * dominant_n0[1], sx - eps * dominant_n0[2]
                )
                r0 = self._sample_3d_field_at_zyx(rf_1x, sz, sy, sx)

                ds_dh = (sp - sm) / (2.0 * eps)
                active = sh.valid_uv & (r0 >= 0.12) & (s0.abs() <= 2.40) & (ds_dh.abs() >= 0.25)
                act_cnt = int(active.sum().item())
                if act_cnt == 0:
                    break
                total_act += act_cnt
                denom = torch.where(ds_dh >= 0.0, torch.clamp(ds_dh, min=s_floor), torch.clamp(ds_dh, max=-s_floor))
                dh = torch.clamp(-self.newton_damping * (s0 / denom), -self.newton_max_step_vx, self.newton_max_step_vx)
                h_cur = torch.where(active, h_cur + dh, h_cur)
                h_cur = _sep_smooth_2d(h_cur[None, None], sigma=0.90)[0, 0]

            h_sm = _sep_smooth_2d(h_cur[None, None], sigma=1.8)[0, 0]
            hp = F.pad(h_sm[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
            hu = 0.5 * (hp[2:, 1:-1] - hp[:-2, 1:-1])
            hv = 0.5 * (hp[1:-1, 2:] - hp[1:-1, :-2])
            inv_tilt = torch.rsqrt(1.0 + hu * hu + hv * hv)
            nz = (dominant_n0[0] - hu * dominant_u0[0] - hv * dominant_v0[0]) * inv_tilt
            ny = (dominant_n0[1] - hu * dominant_u0[1] - hv * dominant_v0[1]) * inv_tilt
            nx = (dominant_n0[2] - hu * dominant_u0[2] - hv * dominant_v0[2]) * inv_tilt
            nrm_new = torch.stack([nz, ny, nx], dim=-1)
            dot_prev = (nrm_new * orig_nrm).sum(dim=-1, keepdim=True)
            nrm_new = torch.where(dot_prev < 0.0, -nrm_new, nrm_new)

            refined.append(
                TracedSheet(
                    sheet_id=sh.sheet_id,
                    seed_anchor_uv=sh.seed_anchor_uv,
                    seed_n=sh.seed_n,
                    h_uv=h_cur,
                    valid_uv=sh.valid_uv,
                    inv_tilt_uv=inv_tilt,
                    normal_zyx_uv=nrm_new,
                    bbox_uv=sh.bbox_uv,
                )
            )
        self.last_newton_refined_pixels = total_act
        return refined

    @staticmethod
    def _octant_axis_starts_and_weights(L: int, ps: int, device: torch.device) -> list[tuple[int, torch.Tensor]]:
        if L <= ps:
            return [(0, torch.ones(L, device=device, dtype=torch.float32))]
        ov = 2 * ps - L
        if ov > 0:
            t = torch.linspace(0.0, 1.0, ov, device=device, dtype=torch.float32)
            ramp_up = 0.5 - 0.5 * torch.cos(t * torch.pi)
            ramp_dn = 1.0 - ramp_up
            w0 = torch.ones(ps, device=device, dtype=torch.float32)
            w0[-ov:] = torch.clamp(ramp_dn, min=0.02)
            w1 = torch.ones(ps, device=device, dtype=torch.float32)
            w1[:ov] = torch.clamp(ramp_up, min=0.02)
            return [(0, w0), (L - ps, w1)]
        starts = [0, (L - ps) // 2, L - ps]
        return [(s, torch.ones(ps, device=device, dtype=torch.float32)) for s in starts]

    @torch.inference_mode()
    def _predict_neural_fields_v2(
        self, ct_t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        assert self.geom_model is not None
        D, H, W = (int(x) for x in ct_t.shape)
        ct_norm, _, _ = normalize_crop_ct_robust(ct_t)

        ps = min(self.octant_patch_side, max(D, H, W))
        ps = ((ps + 15) // 16) * 16

        if max(D, H, W) <= 176:
            pd = (16 - (D % 16)) % 16
            ph = (16 - (H % 16)) % 16
            pw = (16 - (W % 16)) % 16
            xb = ct_norm[None, None]
            if pd or ph or pw:
                xb = F.pad(xb, (0, pw, 0, ph, 0, pd), mode="replicate")
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(ct_t.device.type == "cuda")):
                p0 = self.geom_model(xb)
                pf = self.geom_model(torch.flip(xb, dims=[2]))
            phi0 = p0["phi5"][:, :, :D, :H, :W].float()
            phif = torch.flip(pf["phi5"], dims=[2])[:, :, :D, :H, :W].float()
            phif[:, 2] = -phif[:, 2]
            phif[:, 3] = -phif[:, 3]
            phi_ens = 0.5 * (phi0 + phif)
            u_dist = 0.5 * (p0["u_dist"][0, :D, :H, :W].float() + torch.flip(pf["u_dist"][0], dims=[0])[:D, :H, :W].float())
            ridge_p = 0.5 * (
                torch.sigmoid(p0["ridge_logit"][0, :D, :H, :W].float())
                + torch.sigmoid(torch.flip(pf["ridge_logit"][0], dims=[0])[:D, :H, :W].float())
            )
            seam_p = 0.5 * (
                torch.sigmoid(p0["seam_logit"][0, :D, :H, :W].float())
                + torch.sigmoid(torch.flip(pf["seam_logit"][0], dims=[0])[:D, :H, :W].float())
            )
            has_v2 = "s_recto_dist" in p0 and "recto_face_logit" in p0
            recto_nrm_s2: torch.Tensor | None = None
            if has_v2:
                s_recto = 0.5 * (
                    p0["s_recto_dist"][0, :D, :H, :W].float()
                    + torch.flip(pf["s_recto_dist"][0], dims=[0])[:D, :H, :W].float()
                )
                rface_p = 0.5 * (
                    torch.sigmoid(p0["recto_face_logit"][0, :D, :H, :W].float())
                    + torch.sigmoid(torch.flip(pf["recto_face_logit"][0], dims=[0])[:D, :H, :W].float())
                )
                if "recto_nrm" in p0:
                    rn0 = p0["recto_nrm"][:, :, :D, :H, :W].float()
                    rnf = torch.flip(pf["recto_nrm"], dims=[2])[:, :, :D, :H, :W].float()
                    rnf[:, 0] = -rnf[:, 0]
                    rn_ens = F.normalize(0.5 * (rn0 + rnf), dim=1, eps=1e-6)
                    recto_nrm_s2 = F.normalize(F.avg_pool3d(rn_ens, kernel_size=2, stride=2)[0], dim=0, eps=1e-6)
            else:
                s_recto, rface_p = None, None
        else:
            phi_acc = torch.zeros((1, 5, D, H, W), device=ct_t.device, dtype=torch.float32)
            u_acc = torch.zeros((D, H, W), device=ct_t.device, dtype=torch.float32)
            r_acc = torch.zeros((D, H, W), device=ct_t.device, dtype=torch.float32)
            s_acc = torch.zeros((D, H, W), device=ct_t.device, dtype=torch.float32)
            sr_acc: torch.Tensor | None = None
            rf_acc: torch.Tensor | None = None
            rn_acc: torch.Tensor | None = None
            w_acc = torch.zeros((D, H, W), device=ct_t.device, dtype=torch.float32)

            zs = self._octant_axis_starts_and_weights(D, min(ps, D), ct_t.device)
            ys = self._octant_axis_starts_and_weights(H, min(ps, H), ct_t.device)
            xs = self._octant_axis_starts_and_weights(W, min(ps, W), ct_t.device)
            dz_p, dy_p, dx_p = min(ps, D), min(ps, H), min(ps, W)
            pd = (16 - (dz_p % 16)) % 16
            ph = (16 - (dy_p % 16)) % 16
            pw = (16 - (dx_p % 16)) % 16

            for z0, wz in zs:
                for y0, wy in ys:
                    for x0, wx in xs:
                        w3 = wz[:, None, None] * wy[None, :, None] * wx[None, None, :]
                        xb = ct_norm[None, None, z0 : z0 + dz_p, y0 : y0 + dy_p, x0 : x0 + dx_p].contiguous()
                        if pd or ph or pw:
                            xb = F.pad(xb, (0, pw, 0, ph, 0, pd), mode="replicate")
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(ct_t.device.type == "cuda")):
                            p0 = self.geom_model(xb)
                        phi_acc[0, :, z0 : z0 + dz_p, y0 : y0 + dy_p, x0 : x0 + dx_p] += (
                            p0["phi5"][0, :, :dz_p, :dy_p, :dx_p].float() * w3[None]
                        )
                        u_acc[z0 : z0 + dz_p, y0 : y0 + dy_p, x0 : x0 + dx_p] += p0["u_dist"][0, :dz_p, :dy_p, :dx_p].float() * w3
                        r_acc[z0 : z0 + dz_p, y0 : y0 + dy_p, x0 : x0 + dx_p] += (
                            torch.sigmoid(p0["ridge_logit"][0, :dz_p, :dy_p, :dx_p].float()) * w3
                        )
                        s_acc[z0 : z0 + dz_p, y0 : y0 + dy_p, x0 : x0 + dx_p] += (
                            torch.sigmoid(p0["seam_logit"][0, :dz_p, :dy_p, :dx_p].float()) * w3
                        )
                        if "s_recto_dist" in p0 and "recto_face_logit" in p0:
                            if sr_acc is None:
                                sr_acc = torch.zeros((D, H, W), device=ct_t.device, dtype=torch.float32)
                                rf_acc = torch.zeros((D, H, W), device=ct_t.device, dtype=torch.float32)
                            sr_acc[z0 : z0 + dz_p, y0 : y0 + dy_p, x0 : x0 + dx_p] += (
                                p0["s_recto_dist"][0, :dz_p, :dy_p, :dx_p].float() * w3
                            )
                            assert rf_acc is not None
                            rf_acc[z0 : z0 + dz_p, y0 : y0 + dy_p, x0 : x0 + dx_p] += (
                                torch.sigmoid(p0["recto_face_logit"][0, :dz_p, :dy_p, :dx_p].float()) * w3
                            )
                        if "recto_nrm" in p0:
                            if rn_acc is None:
                                rn_acc = torch.zeros((3, D, H, W), device=ct_t.device, dtype=torch.float32)
                            rn_acc[:, z0 : z0 + dz_p, y0 : y0 + dy_p, x0 : x0 + dx_p] += (
                                p0["recto_nrm"][0, :, :dz_p, :dy_p, :dx_p].float() * w3[None]
                            )
                        w_acc[z0 : z0 + dz_p, y0 : y0 + dy_p, x0 : x0 + dx_p] += w3

            inv_w = 1.0 / torch.clamp(w_acc, min=1e-5)
            phi_ens = phi_acc * inv_w[None, None]
            u_dist = u_acc * inv_w
            ridge_p = r_acc * inv_w
            seam_p = s_acc * inv_w
            s_recto = (sr_acc * inv_w) if sr_acc is not None else None
            rface_p = (rf_acc * inv_w) if rf_acc is not None else None
            if rn_acc is not None:
                rn_1x = F.normalize(rn_acc * inv_w[None], dim=0, eps=1e-6)
                recto_nrm_s2 = F.normalize(F.avg_pool3d(rn_1x[None], kernel_size=2, stride=2)[0], dim=0, eps=1e-6)
            else:
                recto_nrm_s2 = None

        phi_s2 = F.avg_pool3d(phi_ens, kernel_size=2, stride=2)
        n_s2, coh_s2 = nematic5_to_unit_normal_and_coh(phi_s2)

        fg_1x = (ct_t > 2.0).float()
        seam_gate = 1.0 - 0.85 * seam_p
        dist_bell = torch.clamp(1.0 - u_dist / 3.2, 0.0, 1.0)
        carved_ridge_unsigned_1x = (0.65 * ridge_p + 0.35 * dist_bell) * seam_gate * fg_1x
        self._last_recto_nrm_s2 = recto_nrm_s2
        self._last_carved_ridge_unsigned_1x = carved_ridge_unsigned_1x

        if rface_p is not None and s_recto is not None:
            u_bell = torch.exp(-0.5 * (u_dist / 1.15) ** 2)
            zero_bell = torch.exp(-0.5 * (s_recto / 0.95) ** 2)
            recto_face_1x = (0.45 * zero_bell + 0.35 * u_bell + 0.20 * rface_p) * seam_gate * fg_1x
            carved_ridge_1x = (0.45 * ridge_p + 0.30 * u_bell + 0.25 * dist_bell) * seam_gate * fg_1x
        else:
            recto_face_1x = None
            carved_ridge_1x = carved_ridge_unsigned_1x
        self._last_s_recto_1x = s_recto
        self._last_recto_face_1x = recto_face_1x
        return n_s2[0], coh_s2[0], carved_ridge_1x, recto_face_1x, s_recto

    @torch.inference_mode()
    def trace_crop(
        self,
        ct_u8: np.ndarray,
        voxel_um: float,
        *,
        device: torch.device,
        ct_gpu_out: dict[str, torch.Tensor] | None = None,
        umbilicus: UmbilicusSpline | None = None,
        crop_origin_zyx_l0: tuple[int, int, int] = (0, 0, 0),
        scale_from_l0: float = 1.0,
    ) -> TracedCropResult:
        t0 = time.perf_counter()
        D, H, W = (int(x) for x in ct_u8.shape)
        assert_crop_size_legal((D, H, W), voxel_um, label="NeuralSheetTracerV4.trace_crop")

        ct_t = torch.from_numpy(np.ascontiguousarray(ct_u8)).to(device=device, dtype=torch.float32)
        if ct_gpu_out is not None:
            ct_gpu_out["ct_t"] = ct_t
        med_b, iqr_b, med_o, iqr_o, t_otsu = _crop_intensity_stats(ct_t)

        U, V, N_n, st = self.uv_size, self.uv_size, self.n_size, self.step_uv
        U_ds, V_ds = U // st, V // st
        u_ax = torch.linspace(-(U - 1) * 0.5, (U - 1) * 0.5, U, device=device)
        v_ax = torch.linspace(-(V - 1) * 0.5, (V - 1) * 0.5, V, device=device)
        n_ax = torch.linspace(-(N_n - 1) * 0.5, (N_n - 1) * 0.5, N_n, device=device)

        if int((ct_t[::2, ::2, ::2] > 5.0).sum().item()) < 64:
            z0 = torch.tensor([1.0, 0.0, 0.0], device=device)
            y0 = torch.tensor([0.0, 1.0, 0.0], device=device)
            x0 = torch.tensor([0.0, 0.0, 1.0], device=device)
            return TracedCropResult(
                crop_shape=(D, H, W),
                voxel_um=voxel_um,
                dominant_n0=z0,
                dominant_u0=y0,
                dominant_v0=v0 if (v0 := x0) is not None else x0,
                nematic_coherence=0.0,
                u_ax=u_ax,
                v_ax=v_ax,
                n_ax=n_ax,
                med_base=med_b,
                iqr_base=iqr_b,
                med_otsu=med_o,
                iqr_otsu=iqr_o,
                t_otsu=t_otsu,
                n_hat_stride2=torch.zeros((D // 2, H // 2, W // 2, 3), device=device),
                coh_stride2=torch.zeros((D // 2, H // 2, W // 2), device=device),
                sheets=[],
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        vn = torch.clamp((ct_t - med_o) / iqr_o, -3.5, 3.5)[None, None]
        vs = _sep_smooth_3d_grouped(vn, (self.sigma_deriv, self.sigma_deriv, self.sigma_deriv))[0, 0]
        vp = F.pad(vs[None, None], (1, 1, 1, 1, 1, 1), mode="replicate")[0, 0]
        gz = 0.5 * (vp[2::2, 1:-1:2, 1:-1:2] - vp[:-2:2, 1:-1:2, 1:-1:2])
        gy = 0.5 * (vp[1:-1:2, 2::2, 1:-1:2] - vp[1:-1:2, :-2:2, 1:-1:2])
        gx = 0.5 * (vp[1:-1:2, 1:-1:2, 2::2] - vp[1:-1:2, 1:-1:2, :-2:2])
        st6 = torch.stack([gz * gz, gy * gy, gx * gx, gz * gy, gz * gx, gy * gx], dim=0)[None]
        sig_s2 = self.sigma_integ * 0.5
        st6 = _sep_smooth_3d_grouped(st6, (sig_s2, sig_s2, sig_s2))[0]
        l1_c, l2_c, n_hat_cls = _analytic_sym3x3_principal(st6[0], st6[1], st6[2], st6[3], st6[4], st6[5])
        coh_cls = torch.clamp((l1_c - l2_c) / (l1_c + l2_c + 1e-5), 0.0, 1.0)

        carved_ridge_1x: torch.Tensor | None = None
        recto_face_1x: torch.Tensor | None = None
        s_recto_1x: torch.Tensor | None = None
        if self.geom_model is not None and self.neural_weight > 0.0:
            n_neu, coh_neu, carved_ridge_1x, recto_face_1x, s_recto_1x = self._predict_neural_fields_v2(ct_t)
            wn = self.neural_weight
            wc = 1.0 - wn
            j_zz = wn * (n_neu[..., 0] * n_neu[..., 0]) + wc * (n_hat_cls[..., 0] * n_hat_cls[..., 0])
            j_yy = wn * (n_neu[..., 1] * n_neu[..., 1]) + wc * (n_hat_cls[..., 1] * n_hat_cls[..., 1])
            j_xx = wn * (n_neu[..., 2] * n_neu[..., 2]) + wc * (n_hat_cls[..., 2] * n_hat_cls[..., 2])
            j_zy = wn * (n_neu[..., 0] * n_neu[..., 1]) + wc * (n_hat_cls[..., 0] * n_hat_cls[..., 1])
            j_zx = wn * (n_neu[..., 0] * n_neu[..., 2]) + wc * (n_hat_cls[..., 0] * n_hat_cls[..., 2])
            j_yx = wn * (n_neu[..., 1] * n_neu[..., 2]) + wc * (n_hat_cls[..., 1] * n_hat_cls[..., 2])
            _, _, n_hat_s2 = _analytic_sym3x3_principal(j_zz, j_yy, j_xx, j_zy, j_zx, j_yx)
            coh_s2 = wn * coh_neu + wc * coh_cls
        else:
            n_hat_s2 = n_hat_cls
            coh_s2 = coh_cls

        fg_s2 = (ct_t[::2, ::2, ::2] > 5.0).float()
        w_nem = (coh_s2 * fg_s2).reshape(-1)
        n_flat = n_hat_s2.reshape(-1, 3)
        q75 = torch.quantile(w_nem[::4], 0.75)
        top_m = w_nem > max(float(q75.item()), 1e-4)
        if int(top_m.sum().item()) < 32:
            top_m = w_nem >= w_nem.max() * 0.1
        wt = w_nem[top_m]
        nt = n_flat[top_m]
        nem_ev, nem_ec = torch.linalg.eigh(((nt * wt[:, None]).T @ nt).cpu())
        nem_ec = nem_ec.to(device=device, dtype=torch.float32)
        n0, u0, v0 = nem_ec[:, 2], nem_ec[:, 0], nem_ec[:, 1]
        if float(torch.dot(torch.linalg.cross(u0, v0), n0).item()) < 0.0:
            v0 = -v0
        nem_coh = float(((nem_ev[2] - nem_ev[1]) / (nem_ev.sum() + 1e-8)).item())

        coh_gate = min(1.0, max(0.0, (nem_coh - 0.25) / 0.30))
        nem_cos2_consistency = float(((nem_ev[2] - nem_ev[1] - nem_ev[0]) / (nem_ev.sum() + 1e-8)).item())
        rn_sign_consistency = nem_cos2_consistency
        if self._last_recto_nrm_s2 is not None:
            rn_s2 = self._last_recto_nrm_s2
            s2_d = min(rn_s2.shape[1], fg_s2.shape[0], coh_s2.shape[0])
            s2_h = min(rn_s2.shape[2], fg_s2.shape[1], coh_s2.shape[1])
            s2_w = min(rn_s2.shape[3], fg_s2.shape[2], coh_s2.shape[2])
            w_rn = coh_s2[:s2_d, :s2_h, :s2_w] * fg_s2[:s2_d, :s2_h, :s2_w]
            den_rn = float(w_rn.sum().item())
            if den_rn > 1e-5:
                rn_dot_n0 = (
                    rn_s2[0, :s2_d, :s2_h, :s2_w] * n0[0]
                    + rn_s2[1, :s2_d, :s2_h, :s2_w] * n0[1]
                    + rn_s2[2, :s2_d, :s2_h, :s2_w] * n0[2]
                )
                rn_cos2 = float((w_rn * (2.0 * rn_dot_n0 * rn_dot_n0 - 1.0)).sum().item()) / den_rn
                rn_sign_consistency = 0.5 * nem_cos2_consistency + 0.5 * rn_cos2

        unsigned_swirl_fallback = (rn_sign_consistency < self.rn_sign_consistency_thr) or (coh_gate <= 1e-4)
        eff_recto_snap_blend = 0.0 if unsigned_swirl_fallback else (self.recto_snap_blend * coh_gate)
        self.last_rn_sign_consistency = rn_sign_consistency
        self.last_unsigned_swirl_fallback = unsigned_swirl_fallback
        self.last_eff_recto_snap_blend = eff_recto_snap_blend

        if unsigned_swirl_fallback and self._last_carved_ridge_unsigned_1x is not None:
            carved_ridge_1x = self._last_carved_ridge_unsigned_1x
            recto_face_1x = None
            s_recto_1x = None
        elif coh_gate < 1.0 and carved_ridge_1x is not None and self._last_carved_ridge_unsigned_1x is not None:
            carved_ridge_1x = coh_gate * carved_ridge_1x + (1.0 - coh_gate) * self._last_carved_ridge_unsigned_1x

        dot0 = (n_hat_s2 * n0.view(1, 1, 1, 3)).sum(dim=-1, keepdim=True)
        n_hat_s2 = torch.where(dot0 < 0.0, -n_hat_s2, n_hat_s2)

        u_ds_ax = u_ax.view(U_ds, st).mean(dim=1)
        v_ds_ax = v_ax.view(V_ds, st).mean(dim=1)
        c_zyx = torch.tensor([(D - 1) * 0.5, (H - 1) * 0.5, (W - 1) * 0.5], device=device)
        nn_d, uu_d, vv_d = torch.meshgrid(n_ax, u_ds_ax, v_ds_ax, indexing="ij")
        qz = c_zyx[0] + nn_d * n0[0] + uu_d * u0[0] + vv_d * v0[0]
        qy = c_zyx[1] + nn_d * n0[1] + uu_d * u0[1] + vv_d * v0[1]
        qx = c_zyx[2] + nn_d * n0[2] + uu_d * u0[2] + vv_d * v0[2]
        in_cube_ds = (qz >= 1.5) & (qz <= D - 2.5) & (qy >= 1.5) & (qy <= H - 2.5) & (qx >= 1.5) & (qx <= W - 2.5)

        ct_sm_world = _sep_smooth_3d_grouped(ct_t[None, None], (1.1, 1.1, 1.1))[0, 0]
        grid_world = torch.stack(
            [
                (qx / max(float(W - 1), 1.0)) * 2.0 - 1.0,
                (qy / max(float(H - 1), 1.0)) * 2.0 - 1.0,
                (qz / max(float(D - 1), 1.0)) * 2.0 - 1.0,
            ],
            dim=-1,
        )[None]
        ct_rot_ds = F.grid_sample(ct_sm_world[None, None], grid_world, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0]

        nc4 = torch.cat([n_hat_s2, coh_s2[..., None]], dim=-1).permute(3, 0, 1, 2)[None]
        nc_rot = F.grid_sample(nc4, grid_world, mode="bilinear", padding_mode="border", align_corners=False)[0]
        n_rot_zyx = F.normalize(nc_rot[:3], p=2.0, dim=0, eps=1e-6)
        coh_rot = nc_rot[3] * in_cube_ds.float()

        if unsigned_swirl_fallback:
            min_nn = torch.full_like(coh_rot, 0.25)
            eff_slope_clamp = min(self.slope_clamp, 1.85)
        else:
            min_sfold = 0.25 - 0.07 * coh_gate
            min_nn = torch.where(coh_rot >= 0.55, min_sfold, 0.25)
            base_clamp = min(self.slope_clamp, 1.85)
            eff_slope_clamp = base_clamp + coh_gate * (self.slope_clamp - base_clamp)
        n_n = torch.maximum(n_rot_zyx[0] * n0[0] + n_rot_zyx[1] * n0[1] + n_rot_zyx[2] * n0[2], min_nn)
        n_u = n_rot_zyx[0] * u0[0] + n_rot_zyx[1] * u0[1] + n_rot_zyx[2] * u0[2]
        n_v = n_rot_zyx[0] * v0[0] + n_rot_zyx[1] * v0[1] + n_rot_zyx[2] * v0[2]
        slope_u = torch.clamp(-n_u / n_n, -eff_slope_clamp, eff_slope_clamp)
        slope_v = torch.clamp(-n_v / n_n, -eff_slope_clamp, eff_slope_clamp)

        v_s = _sep_smooth_3d_grouped(ct_rot_ds[None, None], (0.85, 0.7, 0.7))[0, 0]
        bg_n = _sep_smooth_3d_grouped(v_s[None, None], (5.5, 0.0, 0.0))[0, 0]
        prom = v_s - bg_n
        local_amp = torch.sqrt(_sep_smooth_3d_grouped((prom * prom)[None, None], (7.0, 1.0, 1.0))[0, 0] + 1.0)
        prom_cls = torch.clamp(prom / local_amp, -2.5, 2.5)

        non_mask = (ct_rot_ds > 5.0) & in_cube_ds
        lam_mask = in_cube_ds & (ct_rot_ds > 5.0) & (local_amp > 3.2)
        if int(lam_mask.sum().item()) >= 128:
            lz_i = qz[lam_mask][::4].round().long().clamp(0, D - 1)
            ly_i = qy[lam_mask][::4].round().long().clamp(0, H - 1)
            lx_i = qx[lam_mask][::4].round().long().clamp(0, W - 1)
            l_vals = ct_t[lz_i, ly_i, lx_i]
            l_vals = l_vals[l_vals > 1.0]
            if l_vals.numel() >= 32:
                q_l = torch.quantile(l_vals[:: max(1, l_vals.numel() // 16384)], torch.tensor([0.25, 0.50, 0.75], device=device))
                med_lam = float(q_l[1].item())
                iqr_lam = max(float((q_l[2] - q_l[0]).item()), 5.0)
            else:
                med_lam, iqr_lam = med_b, iqr_b
        else:
            med_lam, iqr_lam = med_b, iqr_b

        zp2 = F.pad(prom_cls[None, None], (0, 0, 0, 0, 2, 2), mode="replicate")[0, 0]
        zp3 = F.pad(prom_cls[None, None], (0, 0, 0, 0, 3, 3), mode="replicate")[0, 0]
        concave = F.relu(0.55 * (-(zp2[4:] + zp2[:-4] - 2.0 * prom_cls) / 4.0) + 0.45 * (-(zp3[6:] + zp3[:-6] - 2.0 * prom_cls) / 9.0))
        ridge_cls = non_mask.float() * (0.40 * F.relu(prom_cls + 0.20) + 1.80 * concave) * (0.35 + 0.65 * coh_rot)

        rface_rot_ds: torch.Tensor | None = None
        srecto_rot_ds: torch.Tensor | None = None
        if carved_ridge_1x is not None:
            if recto_face_1x is not None and s_recto_1x is not None and not unsigned_swirl_fallback:
                pack3 = torch.stack([carved_ridge_1x, recto_face_1x, s_recto_1x], dim=0)[None]
                rot3 = F.grid_sample(pack3, grid_world, mode="bilinear", padding_mode="zeros", align_corners=True)[0]
                neu_rot_ds, rface_rot_ds, srecto_rot_ds = rot3[0], rot3[1], rot3[2]
            else:
                neu_rot_ds = F.grid_sample(carved_ridge_1x[None, None], grid_world, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0]
            wn = self.neural_weight
            bg_neu = _sep_smooth_3d_grouped(neu_rot_ds[None, None], (5.5, 0.0, 0.0))[0, 0]
            neu_prom_v2 = 2.8 * (neu_rot_ds - bg_neu) + 1.35 * (
                neu_rot_ds - float(neu_rot_ds[non_mask].mean().item()) if int(non_mask.sum().item()) > 32 else neu_rot_ds
            )
            if unsigned_swirl_fallback:
                neu_prom_swirl = 2.6 * neu_rot_ds - 0.55
                prom_norm = wn * (0.55 * neu_prom_swirl + 0.45 * neu_prom_v2) + (1.0 - wn) * prom_cls
                ridge_ds = non_mask.float() * (wn * (2.2 * neu_rot_ds) + (1.0 - wn) * ridge_cls)
            else:
                prom_norm = wn * neu_prom_v2 + (1.0 - wn) * prom_cls
                ridge_ds = non_mask.float() * (wn * (2.35 * neu_rot_ds) + (1.0 - wn) * ridge_cls)
        else:
            non_mask = non_mask & (local_amp > 1.15)
            prom_norm = prom_cls
            ridge_ds = ridge_cls

        if int(non_mask.sum().item()) < 64:
            return TracedCropResult(
                crop_shape=(D, H, W),
                voxel_um=voxel_um,
                dominant_n0=n0,
                dominant_u0=u0,
                dominant_v0=v0,
                nematic_coherence=nem_coh,
                u_ax=u_ax,
                v_ax=v_ax,
                n_ax=n_ax,
                med_base=med_b,
                iqr_base=iqr_b,
                med_otsu=med_o,
                iqr_otsu=iqr_o,
                t_otsu=t_otsu,
                n_hat_stride2=n_hat_s2,
                coh_stride2=coh_s2,
                sheets=[],
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                med_lam=med_lam,
                iqr_lam=iqr_lam,
            )

        seed_thr = 0.05
        snap_thr = 0.04
        pack_cpu = torch.stack([ridge_ds, slope_u, slope_v, coh_rot, prom_norm], dim=0).cpu().numpy()
        ridge_np, su_np, sv_np, coh_np, prom_np = pack_cpu[0], pack_cpu[1], pack_cpu[2], pack_cpu[3], pack_cpu[4]
        guide_np = 0.5 * prom_np + 0.5 * ridge_np
        inc_np = non_mask.cpu().numpy()

        unclaimed_np = np.ones((N_n, U_ds, V_ds), dtype=bool)
        c_u, l_u, h_u = U_ds // 2, int(round(0.24 * (U_ds - 1))), int(round(0.76 * (U_ds - 1)))
        anchor_pairs = [
            (c_u, c_u),
            (l_u, l_u), (l_u, h_u), (h_u, l_u), (h_u, h_u),
            (l_u, c_u), (h_u, c_u), (c_u, l_u), (c_u, h_u),
        ]
        n_idx_col = np.arange(N_n, dtype=np.float32)[:, None, None]
        uu_np, vv_np = np.meshgrid(np.arange(U_ds, dtype=np.int64), np.arange(V_ds, dtype=np.int64), indexing="ij")
        tether_offs = np.linspace(-self.ring_tether_half_vx, self.ring_tether_half_vx, 9, dtype=np.float32)
        tether_pen = 0.055 * (tether_offs * tether_offs)

        raw_sheets_np: list[tuple[tuple[int, int], float, np.ndarray]] = []
        margin_n = 5

        for ua, va in anchor_pairs:
            u_lo, u_hi = max(0, ua - 1), min(U_ds, ua + 2)
            v_lo, v_hi = max(0, va - 1), min(V_ds, va + 2)
            col_p = prom_np[:, u_lo:u_hi, v_lo:v_hi].mean(axis=(1, 2))
            col_r = ridge_np[:, u_lo:u_hi, v_lo:v_hi].mean(axis=(1, 2))
            col_uncl = unclaimed_np[:, ua, va] & inc_np[:, ua, va]

            mid_m = (
                col_uncl[margin_n : N_n - margin_n]
                & (col_p[margin_n : N_n - margin_n] >= col_p[margin_n - 1 : N_n - margin_n - 1])
                & (col_p[margin_n : N_n - margin_n] >= col_p[margin_n + 1 : N_n - margin_n + 1])
                & (col_p[margin_n : N_n - margin_n] > seed_thr)
            )
            pk_idxs = (np.flatnonzero(mid_m) + margin_n).tolist()
            if not pk_idxs:
                continue
            pk_idxs.sort(key=lambda idx: float(col_p[idx] + col_r[idx]), reverse=True)
            chosen_pks: list[int] = []
            for pk in pk_idxs:
                if all(abs(pk - s) >= self.min_sheet_sep_vx for s in chosen_pks):
                    chosen_pks.append(pk)
            chosen_pks.sort()

            seed_vals: list[float] = []
            for pk in chosen_pks:
                ym1, y0_v, yp1 = float(col_p[pk - 1]), float(col_p[pk]), float(col_p[pk + 1])
                denom = ym1 - 2.0 * y0_v + yp1
                off = 0.5 * (ym1 - yp1) / denom if abs(denom) > 1e-6 else 0.0
                seed_vals.append(float(pk) + max(-0.5, min(0.5, off)))

            K = len(seed_vals)
            h_grid = np.full((K, U_ds, V_ds), np.nan, dtype=np.float32)
            h_grid[:, ua, va] = np.asarray(seed_vals, dtype=np.float32)

            rings = self._get_anchor_rings_np(ua, va, U_ds, V_ds)
            use_tether = (self.ring_tether_alpha > 0.0) and (carved_ridge_1x is not None)
            n_teth = len(tether_offs)
            for r_idx, (ur, vr, nu, nv, step_u_nb, step_v_nb, base_w_nb) in enumerate(rings):
                M = len(ur)
                h_nb = h_grid[:, nu, nv]
                fin = (base_w_nb[None] > 0.0) & np.isfinite(h_nb)
                h_idx = np.clip(np.rint(np.where(fin, h_nb, 0.0)).astype(np.int64), 0, N_n - 1)
                nu_e = np.broadcast_to(nu[None], (K, M, 3))
                nv_e = np.broadcast_to(nv[None], (K, M, 3))

                su = su_np[h_idx, nu_e, nv_e]
                sv = sv_np[h_idx, nu_e, nv_e]
                coh_nb = coh_np[h_idx, nu_e, nv_e]

                safe_h_nb = np.where(fin, h_nb, 0.0)
                h_mid = np.clip(np.rint(safe_h_nb + 0.5 * (step_u_nb[None] * su + step_v_nb[None] * sv)).astype(np.int64), 0, N_n - 1)
                um_e = np.broadcast_to(ur[None, :, None], (K, M, 3))
                vm_e = np.broadcast_to(vr[None, :, None], (K, M, 3))
                su_m = 0.5 * (su + su_np[h_mid, um_e, vm_e])
                sv_m = 0.5 * (sv + sv_np[h_mid, um_e, vm_e])

                step_pred = h_nb + step_u_nb[None] * su_m + step_v_nb[None] * sv_m
                w = np.where(fin, base_w_nb[None] * (0.20 + coh_nb), 0.0)
                h_pred = np.clip((w * np.where(fin, step_pred, 0.0)).sum(axis=-1) / np.maximum(w.sum(axis=-1), 1e-6), 1.0, float(N_n - 2))

                if use_tether and (r_idx % 2 == 1):
                    cand = np.clip(h_pred[:, :, None] + tether_offs[None, None, :], 1.0, float(N_n - 2))
                    i0_c = np.clip(np.floor(cand).astype(np.int64), 0, N_n - 2)
                    fr_c = cand - i0_c
                    ur_c = np.broadcast_to(ur[None, :, None], (K, M, n_teth))
                    vr_c = np.broadcast_to(vr[None, :, None], (K, M, n_teth))
                    gv = guide_np[i0_c, ur_c, vr_c] * (1.0 - fr_c) + guide_np[i0_c + 1, ur_c, vr_c] * fr_c
                    rv_c = ridge_np[i0_c, ur_c, vr_c] * (1.0 - fr_c) + ridge_np[i0_c + 1, ur_c, vr_c] * fr_c
                    sc_c = gv - tether_pen[None, None, :]
                    best_j = sc_c.argmax(axis=-1)
                    is_int_pk = (best_j > 0) & (best_j < (n_teth - 1))
                    bj_safe = np.clip(best_j, 1, n_teth - 2)
                    ym1_c = np.take_along_axis(gv, (bj_safe - 1)[:, :, None], axis=-1)[:, :, 0]
                    y0_c = np.take_along_axis(gv, bj_safe[:, :, None], axis=-1)[:, :, 0]
                    yp1_c = np.take_along_axis(gv, (bj_safe + 1)[:, :, None], axis=-1)[:, :, 0]
                    den_c = ym1_c - 2.0 * y0_c + yp1_c
                    sub_step = tether_offs[1] - tether_offs[0]
                    parab = np.where(
                        np.abs(den_c) > 1e-5,
                        np.clip(0.5 * (ym1_c - yp1_c) / np.where(np.abs(den_c) > 1e-5, den_c, 1.0), -0.5, 0.5) * sub_step,
                        0.0,
                    )
                    h_loc = np.take_along_axis(cand, bj_safe[:, :, None], axis=-1)[:, :, 0] + parab
                    r_loc = np.take_along_axis(rv_c, bj_safe[:, :, None], axis=-1)[:, :, 0]
                    hi_p = np.clip(np.rint(h_pred).astype(np.int64), 0, N_n - 1)
                    has_ridge = is_int_pk & inc_np[hi_p, ur[None, :], vr[None, :]] & (r_loc > (snap_thr * 2.0)) & (den_c < -0.02)
                    h_pred = np.where(has_ridge, (1.0 - self.ring_tether_alpha) * h_pred + self.ring_tether_alpha * h_loc, h_pred)

                h_grid[:, ur, vr] = h_pred

            for ki in range(K):
                hk = h_grid[ki]
                hi_k = np.clip(np.rint(hk).astype(np.int64), 0, N_n - 1)
                val_k = inc_np[hi_k, uu_np, vv_np]
                if int(val_k.sum()) < 20:
                    continue
                if float(unclaimed_np[hi_k, uu_np, vv_np][val_k].mean()) < 0.40:
                    continue
                raw_sheets_np.append(((ua, va), float(n_ax[0].item() + seed_vals[ki]), hk))
                band = (np.abs(n_idx_col - hk) <= (self.min_sheet_sep_vx * 0.78)) & val_k[None, :, :]
                unclaimed_np &= ~band

        if not raw_sheets_np:
            return TracedCropResult(
                crop_shape=(D, H, W),
                voxel_um=voxel_um,
                dominant_n0=n0,
                dominant_u0=u0,
                dominant_v0=v0,
                nematic_coherence=nem_coh,
                u_ax=u_ax,
                v_ax=v_ax,
                n_ax=n_ax,
                med_base=med_b,
                iqr_base=iqr_b,
                med_otsu=med_o,
                iqr_otsu=iqr_o,
                t_otsu=t_otsu,
                n_hat_stride2=n_hat_s2,
                coh_stride2=coh_s2,
                sheets=[],
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                med_lam=med_lam,
                iqr_lam=iqr_lam,
            )

        K_tot = len(raw_sheets_np)
        h_norm_ds = torch.from_numpy(np.stack([item[2] for item in raw_sheets_np], axis=0)).to(device=device, dtype=torch.float32)
        h_norm_ds = _sep_smooth_2d(h_norm_ds[:, None], sigma=0.75)[:, 0]
        uu_t, vv_t = torch.meshgrid(torch.arange(U_ds, device=device), torch.arange(V_ds, device=device), indexing="ij")

        if rface_rot_ds is not None and srecto_rot_ds is not None and eff_recto_snap_blend > 0.0:
            n_samp = 27
            deltas_t = torch.linspace(-self.recto_snap_half_vx, self.recto_snap_half_vx, n_samp, device=device)
            qpen_t = (0.018 * deltas_t * deltas_t).view(1, 1, 1, -1)
            cand_v = (h_norm_ds[..., None] + deltas_t.view(1, 1, 1, -1)).clamp(1.0, float(N_n - 2))
            i0 = cand_v.floor().long().clamp(0, N_n - 2)
            frac = cand_v - i0.float()
            ug_t = uu_t[None, :, :, None].expand(K_tot, U_ds, V_ds, n_samp)
            vg_t = vv_t[None, :, :, None].expand(K_tot, U_ds, V_ds, n_samp)

            rf_v = rface_rot_ds[i0, ug_t, vg_t] * (1.0 - frac) + rface_rot_ds[i0 + 1, ug_t, vg_t] * frac
            sr_v = srecto_rot_ds[i0, ug_t, vg_t] * (1.0 - frac) + srecto_rot_ds[i0 + 1, ug_t, vg_t] * frac
            rv = ridge_ds[i0, ug_t, vg_t] * (1.0 - frac) + ridge_ds[i0 + 1, ug_t, vg_t] * frac
            zero_v = torch.exp(-0.5 * (sr_v / 0.85) ** 2)

            sc_v = (0.62 * rf_v + 0.25 * zero_v + 0.13 * (0.45 * rv)) - qpen_t
            bj = sc_v.argmax(dim=-1)
            bj_in = bj.clamp(1, n_samp - 2)
            ym1 = sc_v.gather(-1, (bj_in - 1)[..., None]).squeeze(-1)
            y0_s = sc_v.gather(-1, bj_in[..., None]).squeeze(-1)
            yp1 = sc_v.gather(-1, (bj_in + 1)[..., None]).squeeze(-1)
            den_s = ym1 - 2.0 * y0_s + yp1
            sub_st = float((deltas_t[1] - deltas_t[0]).item())
            parab_s = torch.where(
                (bj > 0) & (bj < n_samp - 1) & (den_s < -1e-5),
                torch.clamp(0.5 * (ym1 - yp1) / torch.where(den_s.abs() > 1e-5, den_s, -torch.ones_like(den_s)), -0.5, 0.5) * sub_st,
                torch.zeros_like(y0_s),
            )
            hs = cand_v.gather(-1, bj[..., None]).squeeze(-1) + parab_s
            brf = rf_v.gather(-1, bj[..., None]).squeeze(-1)
            hi_i = h_norm_ds.round().long().clamp(0, N_n - 1)
            ok_v = non_mask[hi_i, uu_t[None].expand(K_tot, -1, -1), vv_t[None].expand(K_tot, -1, -1)] & (brf > 0.10)
            blended_h = (1.0 - eff_recto_snap_blend) * h_norm_ds + eff_recto_snap_blend * hs
            h_all_ds = _sep_smooth_2d(torch.where(ok_v, blended_h, h_norm_ds)[:, None], sigma=0.75)[:, 0]
        else:
            deltas_t = torch.linspace(-2.0, 2.0, 17, device=device)
            qpen_t = (0.05 * deltas_t * deltas_t).view(1, 1, 1, -1)
            cand_v = (h_norm_ds[..., None] + deltas_t.view(1, 1, 1, -1)).clamp(1.0, float(N_n - 2))
            i0 = cand_v.floor().long().clamp(0, N_n - 2)
            frac = cand_v - i0.float()
            ug_t = uu_t[None, :, :, None].expand(K_tot, U_ds, V_ds, 17)
            vg_t = vv_t[None, :, :, None].expand(K_tot, U_ds, V_ds, 17)
            pv = prom_norm[i0, ug_t, vg_t] * (1.0 - frac) + prom_norm[i0 + 1, ug_t, vg_t] * frac
            rv = ridge_ds[i0, ug_t, vg_t] * (1.0 - frac) + ridge_ds[i0 + 1, ug_t, vg_t] * frac
            sc_v = (0.5 * pv + 0.5 * rv) - qpen_t
            bj = sc_v.argmax(dim=-1)
            br = rv.gather(-1, bj[..., None]).squeeze(-1)
            hs = cand_v.gather(-1, bj[..., None]).squeeze(-1)
            hi_i = h_norm_ds.round().long().clamp(0, N_n - 1)
            ok_v = non_mask[hi_i, uu_t[None].expand(K_tot, -1, -1), vv_t[None].expand(K_tot, -1, -1)] & (br > snap_thr)
            h_all_ds = _sep_smooth_2d(torch.where(ok_v, hs, h_norm_ds)[:, None], sigma=0.75)[:, 0]

        hi_f = h_all_ds.round().long().clamp(0, N_n - 1)
        val_all_ds = in_cube_ds[hi_f, uu_t[None].expand(K_tot, -1, -1), vv_t[None].expand(K_tot, -1, -1)] & (
            ct_rot_ds[hi_f, uu_t[None].expand(K_tot, -1, -1), vv_t[None].expand(K_tot, -1, -1)] > 5.0
        )

        n0_origin = float(n_ax[0].item())
        h_all_uv = n0_origin + F.interpolate(h_all_ds[:, None], size=(U, V), mode="bicubic", align_corners=False)[:, 0]
        val_all_uv = F.interpolate(val_all_ds.float()[:, None], size=(U, V), mode="bilinear", align_corners=False)[:, 0] > 0.25

        h_sm_uv = _sep_smooth_2d(h_all_uv[:, None], sigma=2.2)[:, 0]
        hp = F.pad(h_sm_uv[:, None], (1, 1, 1, 1), mode="replicate")[:, 0]
        hu = 0.5 * (hp[:, 2:, 1:-1] - hp[:, :-2, 1:-1])
        hv = 0.5 * (hp[:, 1:-1, 2:] - hp[:, 1:-1, :-2])
        inv_tilt_all = torch.rsqrt(1.0 + hu * hu + hv * hv)

        u_g = u_ax[None, :, None]
        v_g = v_ax[None, None, :]
        sz = c_zyx[0] + h_all_uv * n0[0] + u_g * u0[0] + v_g * v0[0]
        sy = c_zyx[1] + h_all_uv * n0[1] + u_g * u0[1] + v_g * v0[1]
        sx = c_zyx[2] + h_all_uv * n0[2] + u_g * u0[2] + v_g * v0[2]
        in_full = (sz >= 1.0) & (sz <= D - 2.0) & (sy >= 1.0) & (sy <= H - 2.0) & (sx >= 1.0) & (sx <= W - 2.0)
        in_core = (sz >= 24.0) & (sz <= D - 25.0) & (sy >= 24.0) & (sy <= H - 25.0) & (sx >= 24.0) & (sx <= W - 25.0)
        valid_all = in_full & val_all_uv
        core_counts = (in_core & val_all_uv).flatten(1).sum(dim=1).cpu().tolist()

        nz_all = (n0[0] - hu * u0[0] - hv * v0[0]) * inv_tilt_all
        ny_all = (n0[1] - hu * u0[1] - hv * v0[1]) * inv_tilt_all
        nx_all = (n0[2] - hu * u0[2] - hv * v0[2]) * inv_tilt_all
        nrm_all = torch.stack([nz_all, ny_all, nx_all], dim=-1)

        valid_counts = valid_all.flatten(1).sum(dim=1).cpu().tolist()
        med_heights = [
            float(h_all_ds[k][val_all_ds[k]].median().item()) if int(val_all_ds[k].sum().item()) > 0 else 0.0
            for k in range(K_tot)
        ]
        order = sorted(range(K_tot), key=lambda k: med_heights[k])

        sheets: list[TracedSheet] = []
        for k in order:
            if valid_counts[k] < 256 or core_counts[k] < 128:
                continue
            anc_uv, s_n, _ = raw_sheets_np[k]
            sheets.append(
                TracedSheet(
                    sheet_id=len(sheets),
                    seed_anchor_uv=anc_uv,
                    seed_n=s_n,
                    h_uv=h_all_uv[k],
                    valid_uv=valid_all[k],
                    inv_tilt_uv=inv_tilt_all[k],
                    normal_zyx_uv=nrm_all[k],
                    bbox_uv=(0, U, 0, V),
                )
            )

        sheets = self._refine_sheets_full_uv_newton(
            sheets,
            crop_shape=(D, H, W),
            dominant_n0=n0,
            dominant_u0=u0,
            dominant_v0=v0,
            u_ax=u_ax,
            v_ax=v_ax,
        )

        eff_umb = umbilicus if umbilicus is not None else self.umbilicus
        if eff_umb is not None and sheets:
            self.last_inward_lock_fraction = orient_traced_sheets_inward(
                sheets,
                crop_shape=(D, H, W),
                dominant_n0=n0,
                dominant_u0=u0,
                dominant_v0=v0,
                u_ax=u_ax,
                v_ax=v_ax,
                umbilicus=eff_umb,
                crop_origin_zyx_l0=crop_origin_zyx_l0,
                scale_from_l0=scale_from_l0,
            )
        else:
            self.last_inward_lock_fraction = None

        return TracedCropResult(
            crop_shape=(D, H, W),
            voxel_um=voxel_um,
            dominant_n0=n0,
            dominant_u0=u0,
            dominant_v0=v0,
            nematic_coherence=nem_coh,
            u_ax=u_ax,
            v_ax=v_ax,
            n_ax=n_ax,
            med_base=med_b,
            iqr_base=iqr_b,
            med_otsu=med_o,
            iqr_otsu=iqr_o,
            t_otsu=t_otsu,
            n_hat_stride2=n_hat_s2,
            coh_stride2=coh_s2,
            sheets=sheets,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            med_lam=med_lam,
            iqr_lam=iqr_lam,
        )


def export_traced_sheet_to_tifxyz(
    res: TracedCropResult,
    sheet: TracedSheet,
    out_dir: Path | str,
    *,
    crop_origin_zyx_l0: tuple[int, int, int] = (0, 0, 0),
    step_uv: int = 1,
    segment_uuid: str | None = None,
) -> Path:
    """Export a traced `TracedSheet` to a standard VC3D `.tifxyz` quadmesh directory (`meta.json`, `x/y/z.tif`)."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    D, H, W = res.crop_shape
    oz, oy, ox = (float(v) for v in crop_origin_zyx_l0)

    c_zyx = torch.tensor([(D - 1) * 0.5, (H - 1) * 0.5, (W - 1) * 0.5], device=sheet.h_uv.device)
    n0, u0, v0 = res.dominant_n0, res.dominant_u0, res.dominant_v0
    st = max(1, int(step_uv))
    h_sub = sheet.h_uv[::st, ::st]
    val_sub = sheet.valid_uv[::st, ::st]
    u_sub = res.u_ax[::st, None]
    v_sub = res.v_ax[None, ::st]

    z_world = (oz + c_zyx[0] + h_sub * n0[0] + u_sub * u0[0] + v_sub * v0[0]).cpu().numpy().astype(np.float32)
    y_world = (oy + c_zyx[1] + h_sub * n0[1] + u_sub * u0[1] + v_sub * v0[1]).cpu().numpy().astype(np.float32)
    x_world = (ox + c_zyx[2] + h_sub * n0[2] + u_sub * u0[2] + v_sub * v0[2]).cpu().numpy().astype(np.float32)
    val_np = val_sub.cpu().numpy()

    # VC3D tifxyz invalid-vertex sentinel: (-1.0, -1.0, -1.0)
    x_world = np.where(val_np, x_world, -1.0).astype(np.float32)
    y_world = np.where(val_np, y_world, -1.0).astype(np.float32)
    z_world = np.where(val_np, z_world, -1.0).astype(np.float32)

    tifffile.imwrite(out_p / "x.tif", x_world)
    tifffile.imwrite(out_p / "y.tif", y_world)
    tifffile.imwrite(out_p / "z.tif", z_world)

    scale_val = 1.0 / float(st)
    meta = {
        "uuid": segment_uuid or f"recto_geom_v2_sh{sheet.sheet_id:02d}_{uuid.uuid4().hex[:8]}",
        "type": "seg",
        "format": "tifxyz",
        "scale": [scale_val, scale_val],
        "voxel_size_um": float(res.voxel_um),
    }
    (out_p / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return out_p


def measure_crop_geometric_accuracy(
    res: TracedCropResult,
    crop_origin_zyx: tuple[int, int, int],
    gt_pts_zyx: np.ndarray,
    gt_normals_zyx: np.ndarray,
    *,
    interior_margin_vx: float = 20.0,
) -> dict[str, float | int]:
    """Compare crop-only traced sheets against ground-truth `.tifxyz` surface vertices inside the crop."""
    oz, oy, ox = crop_origin_zyx
    D, H, W = res.crop_shape
    lz = gt_pts_zyx[:, 0] - oz
    ly = gt_pts_zyx[:, 1] - oy
    lx = gt_pts_zyx[:, 2] - ox
    inside = (
        (lz >= interior_margin_vx)
        & (lz <= D - 1 - interior_margin_vx)
        & (ly >= interior_margin_vx)
        & (ly <= H - 1 - interior_margin_vx)
        & (lx >= interior_margin_vx)
        & (lx <= W - 1 - interior_margin_vx)
    )
    n_pts = int(inside.sum())
    if n_pts == 0 or not res.sheets:
        return {"n_pts": 0}

    dev = res.dominant_n0.device
    p_sub = torch.from_numpy(np.stack([lz[inside], ly[inside], lx[inside]], axis=-1).astype(np.float32)).to(dev)
    ng_sub = torch.from_numpy(gt_normals_zyx[inside].astype(np.float32)).to(dev)

    g_s2 = torch.stack(
        [
            (p_sub[:, 2] / max(float(W - 1), 1.0)) * 2.0 - 1.0,
            (p_sub[:, 1] / max(float(H - 1), 1.0)) * 2.0 - 1.0,
            (p_sub[:, 0] / max(float(D - 1), 1.0)) * 2.0 - 1.0,
        ],
        dim=-1,
    ).view(1, 1, 1, -1, 3)
    np_s2 = F.grid_sample(
        res.n_hat_stride2.permute(3, 0, 1, 2)[None], g_s2, mode="bilinear", padding_mode="border", align_corners=False
    )[0, :, 0, 0, :].T
    np_s2 = F.normalize(np_s2, p=2.0, dim=-1, eps=1e-6)
    cos_st = (np_s2 * ng_sub).sum(dim=-1).abs().clamp(0.0, 1.0)
    ang_deg = torch.rad2deg(torch.acos(cos_st)).cpu().numpy()

    c_zyx = torch.tensor([(D - 1) * 0.5, (H - 1) * 0.5, (W - 1) * 0.5], device=dev)
    dp = p_sub - c_zyx[None, :]
    n_q = dp @ res.dominant_n0
    u_q = dp @ res.dominant_u0
    v_q = dp @ res.dominant_v0

    U = res.u_ax.numel()
    V = res.v_ax.numel()
    half_u = float(res.u_ax[-1].item())
    half_v = float(res.v_ax[-1].item())
    uv_q = torch.stack([v_q / max(half_v, 1.0), u_q / max(half_u, 1.0)], dim=-1).view(1, 1, -1, 2)

    K = len(res.sheets)
    maps = torch.zeros((1, 3 * K, U, V), device=dev, dtype=torch.float32)
    for k, sh in enumerate(res.sheets):
        maps[0, 3 * k + 0] = sh.h_uv
        maps[0, 3 * k + 1] = sh.inv_tilt_uv
        maps[0, 3 * k + 2] = sh.valid_uv.float()
    smp = F.grid_sample(maps, uv_q, mode="bilinear", padding_mode="zeros", align_corners=True)[0, :, 0, :].view(K, 3, -1)
    d_perp_all = ((n_q[None, :] - smp[:, 0, :]) * smp[:, 1, :]).abs()
    d_perp_all = torch.where(smp[:, 2, :] > 0.5, d_perp_all, torch.full_like(d_perp_all, 999.0))
    min_dz = d_perp_all.amin(dim=0).cpu().numpy()

    return {
        "n_pts": n_pts,
        "n_sheets": K,
        "median_abs_dz_vx": float(np.median(min_dz)),
        "p75_abs_dz_vx": float(np.percentile(min_dz, 75)),
        "p90_abs_dz_vx": float(np.percentile(min_dz, 90)),
        "pct_le_1vx": float(np.mean(min_dz <= 1.0) * 100.0),
        "pct_le_1p5vx": float(np.mean(min_dz <= 1.5) * 100.0),
        "pct_le_2vx": float(np.mean(min_dz <= 2.0) * 100.0),
        "median_normal_deg": float(np.median(ang_deg)),
    }
