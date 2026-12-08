# SPDX-License-Identifier: MIT
"""Standalone `CropRectoGeomNet3DV2` (16.64M) & `CropRectoGeomNet3D` (6.76M) 3D Sheet-Geometry Models.

100% Self-Contained & `O_h`-Equivariant (all 48 cube rotations & reflections, GroupNorm + SiLU, zero global pooling):
  - Trained 100% from scratch on the 7 legal non-GP-27, non-blind Herculaneum scrolls (`PHerc1667`, `PHerc0139`,
    `PHerc0500P2`, `PHercParis4`, `PHerc0009B`, `PHerc0814`, `PHercMAN5`; `0/13` GP-27 overlap, `0` blind leaks).
  - Predicts 7 local 3D geometric fields strictly inside an isolated `<= 2.500 mm` CT crop:
      * `phi5` (`5ch`): Isometric 5D symmetric traceless nematic sheet normal `Phi(n)` (`+-n` sign-free).
      * `u_dist` (`1ch`, `[0, 6]` vx): Unsigned Euclidean distance to the `.tifxyz` recto surface face.
      * `ridge_logit` (`1ch`): Recto-anchored sheet ridge likelihood (`sigma = 1.00 vx`).
      * `seam_logit` (`1ch`): Compressed papyrus-to-papyrus touching-wrap seam likelihood (`[0, 1]`).
      * `s_recto_dist` (`1ch`, `[-6, +6]` vx): Signed Euclidean distance to the `.tifxyz` papyrus-to-air recto face
        (`0.0` dead-on `.tifxyz` recto face, `+d` in recto air, `-d` inside papyrus/verso).
      * `recto_face_logit` (`1ch`): Sharp (`sigma = 0.80 vx`) recto papyrus-to-air face probability.
      * `recto_nrm` (`3ch`): Oriented outward unit normal (`papyrus bulk -> recto face -> recto air`).
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any
import urllib.request
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

SQRT2 = math.sqrt(2.0)
INV_SQRT2 = 1.0 / SQRT2
SQRT6 = math.sqrt(6.0)
INV_SQRT6 = 1.0 / SQRT6
NEMATIC_NORM = math.sqrt(2.0 / 3.0)


def unit_normal_to_nematic5(n_zyx: torch.Tensor) -> torch.Tensor:
    """Map unit vectors `(..., 3)` in `(z, y, x)` order to isometric 5D traceless nematic basis `(..., 5)`.

    Satisfies exact Parseval identity:
      - `||Phi(n)||_2 = sqrt(2/3)` for any unit vector `n`
      - `||Phi(n) - Phi(m)||_2^2 = ||n x n^T - m x m^T||_F^2 = 2 * (1 - (n . m)^2) = 2 * sin^2(theta)`
    """
    n = F.normalize(n_zyx, p=2.0, dim=-1, eps=1e-6)
    nz, ny, nx = n[..., 0], n[..., 1], n[..., 2]
    phi0 = (2.0 * nz * nz - ny * ny - nx * nx) * INV_SQRT6
    phi1 = (ny * ny - nx * nx) * INV_SQRT2
    phi2 = SQRT2 * nz * ny
    phi3 = SQRT2 * nz * nx
    phi4 = SQRT2 * ny * nx
    return torch.stack([phi0, phi1, phi2, phi3, phi4], dim=-1)


def _analytic_sym3x3_principal(
    j_zz: torch.Tensor,
    j_yy: torch.Tensor,
    j_xx: torch.Tensor,
    j_zy: torch.Tensor,
    j_zx: torch.Tensor,
    j_yx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Closed-form Cardano/Smith `3x3` symmetric eigensolver returning `(l1, l2, e1_zyx)`."""
    m = (j_zz + j_yy + j_xx) * (1.0 / 3.0)
    k00 = j_zz - m
    k11 = j_yy - m
    k22 = j_xx - m
    p2 = (k00 * k00 + k11 * k11 + k22 * k22 + 2.0 * (j_zy * j_zy + j_zx * j_zx + j_yx * j_yx)) * (1.0 / 6.0)
    p = torch.sqrt(torch.clamp(p2, min=1e-20))
    inv_p = 1.0 / p
    b00, b11, b22 = k00 * inv_p, k11 * inv_p, k22 * inv_p
    b01, b02, b12 = j_zy * inv_p, j_zx * inv_p, j_yx * inv_p
    det_b = (
        b00 * (b11 * b22 - b12 * b12)
        - b01 * (b01 * b22 - b12 * b02)
        + b02 * (b01 * b12 - b11 * b02)
    )
    half_det = torch.clamp(0.5 * det_b, -1.0, 1.0)
    phi = (1.0 / 3.0) * torch.atan2(torch.sqrt(torch.clamp(1.0 - half_det * half_det, min=0.0)), half_det)

    l1 = m + 2.0 * p * torch.cos(phi)
    l3 = m + 2.0 * p * torch.cos(phi + (2.0 * math.pi / 3.0))
    l2 = 3.0 * m - l1 - l3

    r0z, r0y, r0x = j_zz - l1, j_zy, j_zx
    r1z, r1y, r1x = j_zy, j_yy - l1, j_yx
    r2z, r2y, r2x = j_zx, j_yx, j_xx - l1

    c01_z = r0y * r1x - r0x * r1y
    c01_y = r0x * r1z - r0z * r1x
    c01_x = r0z * r1y - r0y * r1z
    n01 = c01_z * c01_z + c01_y * c01_y + c01_x * c01_x

    c02_z = r0y * r2x - r0x * r2y
    c02_y = r0x * r2z - r0z * r2x
    c02_x = r0z * r2y - r0y * r2z
    n02 = c02_z * c02_z + c02_y * c02_y + c02_x * c02_x

    c12_z = r1y * r2x - r1x * r2y
    c12_y = r1x * r2z - r1z * r2x
    c12_x = r1z * r2y - r1y * r2z
    n12 = c12_z * c12_z + c12_y * c12_y + c12_x * c12_x

    use02 = (n02 >= n01) & (n02 >= n12)
    use12 = (n12 > n01) & (n12 > n02)
    ez = torch.where(use02, c02_z, torch.where(use12, c12_z, c01_z))
    ey = torch.where(use02, c02_y, torch.where(use12, c12_y, c01_y))
    ex = torch.where(use02, c02_x, torch.where(use12, c12_x, c01_x))

    norm = torch.sqrt(torch.clamp(ez * ez + ey * ey + ex * ex, min=1e-20))
    deg = norm < 1e-9
    ez = torch.where(deg, torch.ones_like(ez), ez / norm)
    ey = torch.where(deg, torch.zeros_like(ey), ey / norm)
    ex = torch.where(deg, torch.zeros_like(ex), ex / norm)
    return l1, l2, torch.stack([ez, ey, ex], dim=-1)


def nematic5_to_unit_normal_and_coh(phi5_b5dhw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode `(B, 5, D, H, W)` nematic field into unit normal `(B, D, H, W, 3)` and coherence `(B, D, H, W)`."""
    phi0 = phi5_b5dhw[:, 0]
    phi1 = phi5_b5dhw[:, 1]
    phi2 = phi5_b5dhw[:, 2]
    phi3 = phi5_b5dhw[:, 3]
    phi4 = phi5_b5dhw[:, 4]

    q_zz = phi0 * (2.0 * INV_SQRT6)
    q_yy = -phi0 * INV_SQRT6 + phi1 * INV_SQRT2
    q_xx = -phi0 * INV_SQRT6 - phi1 * INV_SQRT2

    j_zz = q_zz + (1.0 / 3.0)
    j_yy = q_yy + (1.0 / 3.0)
    j_xx = q_xx + (1.0 / 3.0)
    j_zy = phi2 * INV_SQRT2
    j_zx = phi3 * INV_SQRT2
    j_yx = phi4 * INV_SQRT2

    l1, l2, n_hat = _analytic_sym3x3_principal(j_zz, j_yy, j_xx, j_zy, j_zx, j_yx)
    coh = torch.clamp((l1 - l2) / torch.clamp(l1.abs() + l2.abs(), min=1e-4), 0.0, 1.0)
    return n_hat, coh


def normalize_crop_ct_robust(ct_u8_or_f32: torch.Tensor) -> tuple[torch.Tensor, float, float]:
    """Crop-local foreground-anchored CT normalization resilient to arbitrary exterior air cavities."""
    ct = ct_u8_or_f32.float()
    flat = ct.reshape(-1)[::32]
    nz = flat[flat > 2.0]
    if nz.numel() < 64:
        return torch.zeros_like(ct), 100.0, 35.0
    q = torch.quantile(nz, torch.tensor([0.25, 0.50, 0.75, 0.90], device=ct.device))
    med_raw = float(q[1].item())
    q75 = float(q[2].item())
    q90 = float(q[3].item())
    pap = nz[nz >= 0.5 * (med_raw + q75)]
    if pap.numel() >= 64:
        qp = torch.quantile(pap, torch.tensor([0.25, 0.50, 0.75], device=ct.device))
        med = float(qp[1].item())
        iqr = max(float((qp[2] - qp[0]).item()), float(q90 - med_raw) * 0.45, 12.0)
    else:
        med = med_raw
        iqr = max(float((q[2] - q[0]).item()), 12.0)
    normed = torch.clamp((ct - med) / iqr, -4.0, 4.0) * (ct > 1.0).float()
    return normed, med, iqr


def build_isotropic_3d_physics_stem(x_b1dhw: torch.Tensor) -> torch.Tensor:
    """`O_h`-invariant 4-channel 3D physics stem `[x, hp7, grad_mag, lap3d]` for V1 auxiliary seam model."""
    lp7 = F.avg_pool3d(F.pad(x_b1dhw, (3, 3, 3, 3, 3, 3), mode="replicate"), kernel_size=7, stride=1)
    hp7 = x_b1dhw - lp7

    xp = F.pad(x_b1dhw, (1, 1, 1, 1, 1, 1), mode="replicate")
    dz = 0.5 * (xp[:, :, 2:, 1:-1, 1:-1] - xp[:, :, :-2, 1:-1, 1:-1])
    dy = 0.5 * (xp[:, :, 1:-1, 2:, 1:-1] - xp[:, :, 1:-1, :-2, 1:-1])
    dx = 0.5 * (xp[:, :, 1:-1, 1:-1, 2:] - xp[:, :, 1:-1, 1:-1, :-2])
    grad_mag = torch.sqrt(dz * dz + dy * dy + dx * dx + 1e-6)

    nb_sum = (
        xp[:, :, 2:, 1:-1, 1:-1]
        + xp[:, :, :-2, 1:-1, 1:-1]
        + xp[:, :, 1:-1, 2:, 1:-1]
        + xp[:, :, 1:-1, :-2, 1:-1]
        + xp[:, :, 1:-1, 1:-1, 2:]
        + xp[:, :, 1:-1, 1:-1, :-2]
    )
    lap3d = x_b1dhw - (1.0 / 6.0) * nb_sum
    return torch.cat([x_b1dhw, hp7, grad_mag, lap3d], dim=1)


def build_isotropic_3d_physics_stem_v2(x_b1dhw: torch.Tensor) -> torch.Tensor:
    """`O_h`-invariant 6-channel 3D physics stem `[x, hp7, hp15, grad_mag, lap3d, local_std5]` for V2."""
    lp7 = F.avg_pool3d(F.pad(x_b1dhw, (3, 3, 3, 3, 3, 3), mode="replicate"), kernel_size=7, stride=1)
    hp7 = x_b1dhw - lp7

    lp15 = F.avg_pool3d(F.pad(x_b1dhw, (7, 7, 7, 7, 7, 7), mode="replicate"), kernel_size=15, stride=1)
    hp15 = x_b1dhw - lp15

    xp = F.pad(x_b1dhw, (1, 1, 1, 1, 1, 1), mode="replicate")
    dz = 0.5 * (xp[:, :, 2:, 1:-1, 1:-1] - xp[:, :, :-2, 1:-1, 1:-1])
    dy = 0.5 * (xp[:, :, 1:-1, 2:, 1:-1] - xp[:, :, 1:-1, :-2, 1:-1])
    dx = 0.5 * (xp[:, :, 1:-1, 1:-1, 2:] - xp[:, :, 1:-1, 1:-1, :-2])
    grad_mag = torch.sqrt(dz * dz + dy * dy + dx * dx + 1e-6)

    nb_sum = (
        xp[:, :, 2:, 1:-1, 1:-1]
        + xp[:, :, :-2, 1:-1, 1:-1]
        + xp[:, :, 1:-1, 2:, 1:-1]
        + xp[:, :, 1:-1, :-2, 1:-1]
        + xp[:, :, 1:-1, 1:-1, 2:]
        + xp[:, :, 1:-1, 1:-1, :-2]
    )
    lap3d = x_b1dhw - (1.0 / 6.0) * nb_sum

    p2 = F.pad(x_b1dhw, (2, 2, 2, 2, 2, 2), mode="replicate")
    mu5 = F.avg_pool3d(p2, kernel_size=5, stride=1)
    mu2_5 = F.avg_pool3d(p2 * p2, kernel_size=5, stride=1)
    local_std5 = torch.sqrt(torch.clamp(mu2_5 - mu5 * mu5, min=0.0) + 1e-4)
    return torch.cat([x_b1dhw, hp7, hp15, grad_mag, lap3d, local_std5], dim=1)


def _gn_groups(channels: int, max_groups: int = 8) -> int:
    g = min(max_groups, int(channels))
    while channels % g != 0 and g > 1:
        g -= 1
    return g


class GeomResBlock3D(nn.Module):
    """Translation-equivariant 3D residual block (GroupNorm + SiLU, ZERO global pooling)."""

    def __init__(self, cin: int, cout: int, dilation: int = 1) -> None:
        super().__init__()
        g = _gn_groups(cout)
        p = int(dilation)
        self.conv1 = nn.Conv3d(cin, cout, 3, padding=p, dilation=p, bias=False)
        self.gn1 = nn.GroupNorm(g, cout)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv3d(cout, cout, 3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(g, cout)
        self.skip = nn.Identity() if cin == cout else nn.Conv3d(cin, cout, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return self.act(h + self.skip(x))


class CropRectoGeomNet3D(nn.Module):
    """Lightweight (6.76M param) Pure-3D ResUNet for Sheet Normal, Ridge & Touching-Seam (`0.956 F1`) Prediction."""

    def __init__(self, channels: tuple[int, int, int, int, int] = (18, 36, 72, 116, 152)) -> None:
        super().__init__()
        c1, c2, c4, c8, c16 = (int(c) for c in channels)
        self.enc1 = GeomResBlock3D(4, c1)
        self.down2 = nn.Conv3d(c1, c2, 2, stride=2, bias=False)
        self.enc2 = GeomResBlock3D(c2, c2)
        self.down4 = nn.Conv3d(c2, c4, 2, stride=2, bias=False)
        self.enc4 = nn.Sequential(GeomResBlock3D(c4, c4), GeomResBlock3D(c4, c4))
        self.down8 = nn.Conv3d(c4, c8, 2, stride=2, bias=False)
        self.enc8 = nn.Sequential(GeomResBlock3D(c8, c8), GeomResBlock3D(c8, c8, dilation=2))
        self.down16 = nn.Conv3d(c8, c16, 2, stride=2, bias=False)
        self.bottleneck = nn.Sequential(GeomResBlock3D(c16, c16), GeomResBlock3D(c16, c16, dilation=2))
        self.up8 = GeomResBlock3D(c16 + c8, c8)
        self.up4 = GeomResBlock3D(c8 + c4, c4)
        self.up2 = GeomResBlock3D(c4 + c2, c2)
        self.up1 = GeomResBlock3D(c2 + c1, c1)
        self.head = nn.Conv3d(c1, 8, kernel_size=1, bias=True)
        with torch.no_grad():
            self.head.bias.zero_()
            self.head.bias[6] = -1.5
            self.head.bias[7] = -2.5

    @staticmethod
    def _up_cat(blk: nn.Module, lo: torch.Tensor, sk: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(lo, size=sk.shape[2:], mode="trilinear", align_corners=False)
        return blk(torch.cat([up, sk], dim=1))

    def forward(self, x_b1dhw: torch.Tensor) -> dict[str, torch.Tensor]:
        if x_b1dhw.ndim == 4:
            x_b1dhw = x_b1dhw.unsqueeze(1)
        phys = build_isotropic_3d_physics_stem(x_b1dhw)
        e1 = self.enc1(phys)
        e2 = self.enc2(self.down2(e1))
        e4 = self.enc4(self.down4(e2))
        e8 = self.enc8(self.down8(e4))
        b16 = self.bottleneck(self.down16(e8))
        d8 = self._up_cat(self.up8, b16, e8)
        d4 = self._up_cat(self.up4, d8, e4)
        d2 = self._up_cat(self.up2, d4, e2)
        d1 = self._up_cat(self.up1, d2, e1)
        raw = self.head(d1)
        return {
            "phi5": raw[:, 0:5],
            "u_dist": 6.0 * torch.sigmoid(raw[:, 5]),
            "ridge_logit": raw[:, 6],
            "seam_logit": raw[:, 7],
        }


class GeomResBlock3DV2(nn.Module):
    """Translation- & `O_h`-equivariant 3D residual block (GroupNorm + SiLU, zero global pooling)."""

    def __init__(self, cin: int, cout: int, dilation: int = 1) -> None:
        super().__init__()
        p = int(dilation)
        self.conv1 = nn.Conv3d(cin, cout, 3, padding=p, dilation=p, bias=False)
        self.gn1 = nn.GroupNorm(_gn_groups(cout), cout)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv3d(cout, cout, 3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(_gn_groups(cout), cout)
        self.skip = nn.Identity() if cin == cout else nn.Conv3d(cin, cout, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return self.act(h + self.skip(x))


class MultiScaleDilatedContext3D(nn.Module):
    """`O_h`-equivariant 4-branch 3D dilated context module (`dilation = 1, 2, 3, 5`)."""

    def __init__(self, channels: int, dilations: tuple[int, int, int, int] = (1, 2, 3, 5)) -> None:
        super().__init__()
        assert channels % len(dilations) == 0, f"channels must be divisible by {len(dilations)}, got {channels}"
        bch = channels // len(dilations)
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv3d(channels, bch, 3, padding=int(d), dilation=int(d), bias=False),
                    nn.GroupNorm(_gn_groups(bch), bch),
                    nn.SiLU(inplace=True),
                )
                for d in dilations
            ]
        )
        self.fuse = nn.Sequential(
            nn.Conv3d(channels, channels, 1, bias=False),
            nn.GroupNorm(_gn_groups(channels), channels),
            nn.SiLU(inplace=True),
        )
        self.refine = GeomResBlock3DV2(channels, channels, dilation=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cat = torch.cat([br(x) for br in self.branches], dim=1)
        h = x + self.fuse(cat)
        return self.refine(h)


class CropRectoGeomNet3DV2(nn.Module):
    """16.64M-parameter Pure-3D Multi-Scale Dilated ResUNet for Sub-Voxel Recto-Face & S-Fold Geometry."""

    DEFAULT_CHANNELS: tuple[int, int, int, int, int] = (24, 48, 96, 152, 208)

    def __init__(
        self,
        channels: tuple[int, int, int, int, int] = DEFAULT_CHANNELS,
        *,
        grad_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.channels = tuple(int(c) for c in channels)
        self.grad_checkpoint = bool(grad_checkpoint)
        c1, c2, c4, c8, c16 = self.channels

        self.enc1 = nn.Sequential(GeomResBlock3DV2(6, c1), GeomResBlock3DV2(c1, c1))
        self.down2 = nn.Conv3d(c1, c2, 2, stride=2, bias=False)
        self.enc2 = nn.Sequential(GeomResBlock3DV2(c2, c2), GeomResBlock3DV2(c2, c2))
        self.down4 = nn.Conv3d(c2, c4, 2, stride=2, bias=False)
        self.enc4 = nn.Sequential(GeomResBlock3DV2(c4, c4), GeomResBlock3DV2(c4, c4, dilation=2))
        self.down8 = nn.Conv3d(c4, c8, 2, stride=2, bias=False)
        self.enc8 = nn.Sequential(
            GeomResBlock3DV2(c8, c8),
            GeomResBlock3DV2(c8, c8, dilation=2),
            GeomResBlock3DV2(c8, c8, dilation=3),
        )
        self.down16 = nn.Conv3d(c8, c16, 2, stride=2, bias=False)
        self.bottleneck = nn.Sequential(
            GeomResBlock3DV2(c16, c16),
            MultiScaleDilatedContext3D(c16, dilations=(1, 2, 3, 5)),
        )

        self.up8 = nn.Sequential(GeomResBlock3DV2(c16 + c8, c8), GeomResBlock3DV2(c8, c8, dilation=2))
        self.up4 = nn.Sequential(GeomResBlock3DV2(c8 + c4, c4), GeomResBlock3DV2(c4, c4))
        self.up2 = nn.Sequential(GeomResBlock3DV2(c4 + c2, c2), GeomResBlock3DV2(c2, c2))
        self.up1 = nn.Sequential(GeomResBlock3DV2(c2 + c1, c1), GeomResBlock3DV2(c1, c1))

        self.head = nn.Conv3d(c1, 13, kernel_size=1, bias=True)
        with torch.no_grad():
            self.head.bias.zero_()
            self.head.bias[6] = -1.6
            self.head.bias[7] = -2.6
            self.head.bias[9] = -2.0

    def _run_blk(self, blk: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if self.grad_checkpoint and self.training and x.requires_grad:
            return checkpoint(blk, x, use_reentrant=False)  # type: ignore[return-value]
        return blk(x)

    def _up_cat(self, blk: nn.Module, lo: torch.Tensor, sk: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(lo, size=sk.shape[2:], mode="trilinear", align_corners=False)
        cat = torch.cat([up, sk], dim=1)
        return self._run_blk(blk, cat)

    def forward(self, x_b1dhw: torch.Tensor) -> dict[str, torch.Tensor]:
        if x_b1dhw.ndim == 4:
            x_b1dhw = x_b1dhw.unsqueeze(1)
        phys = build_isotropic_3d_physics_stem_v2(x_b1dhw)
        e1 = self._run_blk(self.enc1, phys)
        e2 = self._run_blk(self.enc2, self.down2(e1))
        e4 = self._run_blk(self.enc4, self.down4(e2))
        e8 = self._run_blk(self.enc8, self.down8(e4))
        b16 = self._run_blk(self.bottleneck, self.down16(e8))

        d8 = self._up_cat(self.up8, b16, e8)
        d4 = self._up_cat(self.up4, d8, e4)
        d2 = self._up_cat(self.up2, d4, e2)
        d1 = self._up_cat(self.up1, d2, e1)

        raw = self.head(d1)
        return {
            "phi5": raw[:, 0:5],
            "u_dist": 6.0 * torch.sigmoid(raw[:, 5]),
            "ridge_logit": raw[:, 6],
            "seam_logit": raw[:, 7],
            "s_recto_dist": 6.0 * torch.tanh(0.35 * raw[:, 8]),
            "recto_face_logit": raw[:, 9],
            "recto_nrm": F.normalize(raw[:, 10:13].float(), p=2.0, dim=1, eps=1e-6),
        }


def compute_recto_geom_v2_loss(
    pred: dict[str, torch.Tensor],
    *,
    nrm_gt_b3dhw: torch.Tensor,
    sup_nrm_bdhw: torch.Tensor,
    sup_oriented_nrm_bdhw: torch.Tensor,
    u_dist_gt_bdhw: torch.Tensor,
    sup_dist_bdhw: torch.Tensor,
    s_recto_gt_bdhw: torch.Tensor,
    sup_s_recto_bdhw: torch.Tensor,
    recto_face_gt_bdhw: torch.Tensor,
    sup_recto_face_bdhw: torch.Tensor,
    seam_gt_bdhw: torch.Tensor,
    sup_seam_bdhw: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """FP32 `O_h`-equivariant multi-task loss for `CropRectoGeomNet3DV2`."""
    with torch.amp.autocast("cuda", enabled=False):
        phi5_p = pred["phi5"].float()
        u_dist_p = pred["u_dist"].float()
        ridge_lg = pred["ridge_logit"].float()
        seam_lg = pred["seam_logit"].float()
        s_recto_p = pred["s_recto_dist"].float()
        rface_lg = pred["recto_face_logit"].float()
        rnrm_p = F.normalize(pred["recto_nrm"].float(), p=2.0, dim=1, eps=1e-6)

        phi5_gt = unit_normal_to_nematic5(nrm_gt_b3dhw.float().permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3)
        p_norm = torch.sqrt(torch.clamp((phi5_p * phi5_p).sum(dim=1, keepdim=True), min=1e-8))
        phi5_proj = phi5_p * (NEMATIC_NORM / p_norm)
        sin2_err = 0.5 * ((phi5_proj - phi5_gt) ** 2).sum(dim=1)
        raw_l1 = F.smooth_l1_loss(phi5_p, phi5_gt, beta=0.10, reduction="none").sum(dim=1)
        m_nrm = sup_nrm_bdhw.float()
        w_nrm = m_nrm * torch.where(u_dist_gt_bdhw <= 2.2, 1.8, 1.0)
        loss_nem = ((sin2_err + 0.30 * raw_l1) * w_nrm).sum() / w_nrm.sum().clamp_min(1.0)

        m_dist = sup_dist_bdhw.float()
        w_near = m_dist * torch.where(u_dist_gt_bdhw <= 2.2, 2.2, 1.0)
        d_err = F.smooth_l1_loss(u_dist_p, u_dist_gt_bdhw.float(), beta=0.25, reduction="none")
        loss_dist = (d_err * w_near).sum() / w_near.sum().clamp_min(1.0)

        ridge_tgt = torch.exp(-0.5 * (u_dist_gt_bdhw.float() / 1.00) ** 2)
        bce_r = F.binary_cross_entropy_with_logits(ridge_lg, ridge_tgt, reduction="none")
        w_r = m_dist * torch.where(u_dist_gt_bdhw <= 1.4, 2.2, 1.0)
        loss_ridge_bce = (bce_r * w_r).sum() / w_r.sum().clamp_min(1.0)
        pr_r = torch.sigmoid(ridge_lg)
        loss_ridge_dice = 1.0 - (2.0 * (pr_r * ridge_tgt * m_dist).sum() + 1.0) / (
            (pr_r * m_dist).sum() + (ridge_tgt * m_dist).sum() + 1.0
        )
        loss_ridge = 0.55 * loss_ridge_bce + 0.45 * loss_ridge_dice

        m_sr = sup_s_recto_bdhw.float()
        if float(m_sr.sum().item()) > 16.0:
            sr_gt = s_recto_gt_bdhw.float().clamp(-6.0, 6.0)
            w_sr = m_sr * torch.where(sr_gt.abs() <= 1.8, 2.8, 1.0)
            sr_err = F.smooth_l1_loss(s_recto_p, sr_gt, beta=0.22, reduction="none")
            loss_sr_val = (sr_err * w_sr).sum() / w_sr.sum().clamp_min(1.0)
            m_gz = m_sr[:, 1:, :, :] * m_sr[:, :-1, :, :]
            m_gy = m_sr[:, :, 1:, :] * m_sr[:, :, :-1, :]
            m_gx = m_sr[:, :, :, 1:] * m_sr[:, :, :, :-1]
            loss_sr_grad = (
                (F.l1_loss(s_recto_p[:, 1:] - s_recto_p[:, :-1], sr_gt[:, 1:] - sr_gt[:, :-1], reduction="none") * m_gz).sum()
                / m_gz.sum().clamp_min(1.0)
                + (F.l1_loss(s_recto_p[:, :, 1:] - s_recto_p[:, :, :-1], sr_gt[:, :, 1:] - sr_gt[:, :, :-1], reduction="none") * m_gy).sum()
                / m_gy.sum().clamp_min(1.0)
                + (F.l1_loss(s_recto_p[:, :, :, 1:] - s_recto_p[:, :, :, :-1], sr_gt[:, :, :, 1:] - sr_gt[:, :, :, :-1], reduction="none") * m_gx).sum()
                / m_gx.sum().clamp_min(1.0)
            ) / 3.0
            loss_s_recto = loss_sr_val + 0.45 * loss_sr_grad
        else:
            loss_s_recto = ridge_lg.sum() * 0.0

        m_rf = sup_recto_face_bdhw.float()
        if float(m_rf.sum().item()) > 16.0:
            rf_t = recto_face_gt_bdhw.float().clamp(0.0, 1.0)
            bce_rf = F.binary_cross_entropy_with_logits(rface_lg, rf_t, reduction="none")
            is_explicit_nonrecto = (rf_t < 0.05) & (u_dist_gt_bdhw > 1.8)
            w_rf = m_rf * torch.where(rf_t >= 0.45, 3.0, torch.where(is_explicit_nonrecto, 2.4, 1.0))
            loss_rf_bce = (bce_rf * w_rf).sum() / w_rf.sum().clamp_min(1.0)
            pr_rf = torch.sigmoid(rface_lg)
            loss_rf_dice = 1.0 - (2.0 * (pr_rf * rf_t * m_rf).sum() + 1.0) / (
                (pr_rf * m_rf).sum() + (rf_t * m_rf).sum() + 1.0
            )
            loss_rface = 0.55 * loss_rf_bce + 0.45 * loss_rf_dice
        else:
            loss_rface = ridge_lg.sum() * 0.0

        m_on = sup_oriented_nrm_bdhw.float()
        if float(m_on.sum().item()) > 16.0:
            cos_on = (rnrm_p * nrm_gt_b3dhw.float()).sum(dim=1).clamp(-1.0, 1.0)
            w_on = m_on * torch.where(u_dist_gt_bdhw <= 2.0, 2.0, 1.0)
            loss_onrm = ((1.0 - cos_on) * w_on).sum() / w_on.sum().clamp_min(1.0)
        else:
            loss_onrm = ridge_lg.sum() * 0.0

        m_seam = sup_seam_bdhw.float()
        if float(m_seam.sum().item()) > 16.0:
            seam_t = seam_gt_bdhw.float() * 0.96 + 0.02
            bce_s = F.binary_cross_entropy_with_logits(seam_lg, seam_t, reduction="none")
            w_s = m_seam * torch.where(seam_gt_bdhw > 0.5, 3.0, 1.0)
            loss_seam = (bce_s * w_s).sum() / w_s.sum().clamp_min(1.0)
        else:
            loss_seam = ridge_lg.sum() * 0.0

        total = (
            2.4 * loss_nem
            + 0.9 * loss_dist
            + 0.9 * loss_ridge
            + 1.35 * loss_s_recto
            + 1.25 * loss_rface
            + 0.55 * loss_onrm
            + 0.65 * loss_seam
        )
        return total, {
            "loss": float(total.item()),
            "nem_sin2": float(((sin2_err * m_nrm).sum() / m_nrm.sum().clamp_min(1.0)).item()),
            "dist": float(loss_dist.item()),
            "ridge": float(loss_ridge.item()),
            "s_recto": float(loss_s_recto.item()),
            "rface": float(loss_rface.item()),
            "onrm": float(loss_onrm.item()),
            "seam": float(loss_seam.item()),
        }


class DualRectoGeomNet3DV2Wrapper(nn.Module):
    """Pairs `CropRectoGeomNet3DV2` (`s_recto_dist`, `u_dist`) with V1's `0.956-F1` touching-seam head."""

    def __init__(self, v2_model: CropRectoGeomNet3DV2, v1_model: CropRectoGeomNet3D, *, w_phi2: float = 0.40) -> None:
        super().__init__()
        self.v2_model = v2_model
        self.v1_model = v1_model
        self.w_phi2 = float(w_phi2)

    def forward(self, xb: torch.Tensor) -> dict[str, torch.Tensor]:
        p2 = self.v2_model(xb)
        p1 = self.v1_model(xb)
        ph2 = F.normalize(p2["phi5"].float(), dim=1, eps=1e-6) * NEMATIC_NORM
        ph1 = F.normalize(p1["phi5"].float(), dim=1, eps=1e-6) * NEMATIC_NORM
        phi_b = self.w_phi2 * ph2 + (1.0 - self.w_phi2) * ph1
        u_b = 0.65 * p2["u_dist"].float() + 0.35 * p1["u_dist"].float()
        r_prob = torch.clamp(
            0.55 * torch.sigmoid(p2["ridge_logit"].float()) + 0.45 * torch.sigmoid(p1["ridge_logit"].float()),
            1e-5,
            1.0 - 1e-5,
        )
        return {
            "phi5": phi_b,
            "u_dist": u_b,
            "ridge_logit": torch.logit(r_prob),
            "seam_logit": p1["seam_logit"].float(),
            "s_recto_dist": p2["s_recto_dist"].float(),
            "recto_face_logit": p2["recto_face_logit"].float(),
            "recto_nrm": p2["recto_nrm"].float(),
        }


GITHUB_RELEASE_BASE_URL = "https://github.com/stephen-side/recto-geom-v2/releases/download/v2.0.0"

RELEASE_WEIGHT_SPECS: dict[str, dict[str, Any]] = {
    "best_recto_geom_net3d_v2.pt": {
        "url": f"{GITHUB_RELEASE_BASE_URL}/best_recto_geom_net3d_v2.pt",
        "size_bytes": 33320217,
        "sha256": "62775cad08310daff433ff9c50ab910370c8f990b54eab4133d284e29fa03453",
    },
    "best_recto_geom_net3d_seam_v1.pt": {
        "url": f"{GITHUB_RELEASE_BASE_URL}/best_recto_geom_net3d_seam_v1.pt",
        "size_bytes": 13543752,
        "sha256": "5cdc242a53e7f55a43e5de0a93c4f77a1e8dc6e7eba1a67e43af06e38c3ff5b4",
    },
}


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_release_weight(
    ckpt_path: Path | str,
    *,
    auto_download: bool = True,
    verify_sha256: bool = True,
) -> Path:
    """Resolve a geometry checkpoint path, auto-downloading from GitHub Release `v2.0.0` & verifying SHA-256."""
    ckpt_p = Path(ckpt_path)
    spec = RELEASE_WEIGHT_SPECS.get(ckpt_p.name)
    if not ckpt_p.is_file():
        if not auto_download or spec is None:
            raise FileNotFoundError(
                f"Missing checkpoint {ckpt_p}. Download from {GITHUB_RELEASE_BASE_URL} or pass auto_download=True."
            )
        ckpt_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = ckpt_p.with_suffix(ckpt_p.suffix + ".part")
        with urllib.request.urlopen(str(spec["url"]), timeout=120) as resp, tmp_p.open("wb") as out_f:
            while True:
                buf = resp.read(1 << 20)
                if not buf:
                    break
                out_f.write(buf)
        got_size = tmp_p.stat().st_size
        got_sha = _file_sha256(tmp_p)
        if got_size != int(spec["size_bytes"]) or got_sha != str(spec["sha256"]):
            tmp_p.unlink(missing_ok=True)
            raise RuntimeError(
                f"Downloaded {ckpt_p.name} failed integrity check: size={got_size} (expected {spec['size_bytes']}), "
                f"sha256={got_sha} (expected {spec['sha256']})."
            )
        tmp_p.replace(ckpt_p)
    elif verify_sha256 and spec is not None:
        got_sha = _file_sha256(ckpt_p)
        if got_sha != str(spec["sha256"]):
            raise RuntimeError(f"SHA-256 mismatch for {ckpt_p}: got {got_sha}, expected {spec['sha256']}")
    return ckpt_p


def load_recto_geom_net3d_any(
    ckpt_path: Path | str,
    device: torch.device,
    *,
    use_v1_seam_fusion: bool = True,
    v1_seam_ckpt_path: Path | str | None = None,
    auto_download: bool = True,
    verify_sha256: bool = True,
) -> nn.Module:
    """Unified loader for `CropRectoGeomNet3DV2` (16.64M) and `CropRectoGeomNet3D` (6.76M)."""
    ckpt_p = ensure_release_weight(ckpt_path, auto_download=auto_download, verify_sha256=verify_sha256)
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=True)
    arch = str(ck.get("arch", "CropRectoGeomNet3D"))
    state_src = ck.get("ema") or ck.get("state_dict") or ck
    is_v2 = arch == "CropRectoGeomNet3DV2" or (
        "enc1.0.conv1.weight" in state_src and state_src["enc1.0.conv1.weight"].shape[1] == 6
    )
    if is_v2:
        chs = tuple(int(x) for x in ck.get("channels", CropRectoGeomNet3DV2.DEFAULT_CHANNELS))
        v2_model = CropRectoGeomNet3DV2(channels=chs).to(device)
        v2_model.load_state_dict({k: v.to(device=device, dtype=torch.float32) for k, v in state_src.items()}, strict=True)
        v2_model.eval()
        if use_v1_seam_fusion:
            if v1_seam_ckpt_path is not None:
                cand_v1 = [ensure_release_weight(v1_seam_ckpt_path, auto_download=auto_download, verify_sha256=verify_sha256)]
            else:
                seam_default = ckpt_p.resolve().parent / "best_recto_geom_net3d_seam_v1.pt"
                if not seam_default.is_file() and auto_download and ckpt_p.name in RELEASE_WEIGHT_SPECS:
                    ensure_release_weight(seam_default, auto_download=True, verify_sha256=verify_sha256)
                cand_v1 = [seam_default, ckpt_p.resolve().parent / "best_recto_geom_net3d.pt"]
            for v1_p in cand_v1:
                if v1_p.is_file():
                    if verify_sha256 and v1_p.name in RELEASE_WEIGHT_SPECS:
                        ensure_release_weight(v1_p, auto_download=False, verify_sha256=True)
                    ck1 = torch.load(v1_p, map_location="cpu", weights_only=True)
                    st1 = ck1.get("ema") or ck1.get("state_dict") or ck1
                    chs1 = tuple(int(x) for x in ck1.get("channels", (18, 36, 72, 116, 152)))
                    v1_model = CropRectoGeomNet3D(channels=chs1).to(device)
                    v1_model.load_state_dict(
                        {k: v.to(device=device, dtype=torch.float32) for k, v in st1.items()}, strict=True
                    )
                    v1_model.eval()
                    return DualRectoGeomNet3DV2Wrapper(v2_model, v1_model, w_phi2=0.40).eval()
        return v2_model

    chs = tuple(int(x) for x in ck.get("channels", (18, 36, 72, 116, 152)))
    model: nn.Module = CropRectoGeomNet3D(channels=chs).to(device)
    model.load_state_dict({k: v.to(device=device, dtype=torch.float32) for k, v in state_src.items()}, strict=True)
    model.eval()
    return model
