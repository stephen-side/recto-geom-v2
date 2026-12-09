# SPDX-License-Identifier: MIT
"""Standalone Multi-Branch & S-Fold-Safe 3D Scroll Umbilicus Spline & Recto Polarity Lock (`34_prizes.md` Exception 1).

Provides optional inference-time inward radial sheet-normal locking (`-r_hat` toward the scroll center)
without requiring any external surface mesh:
  - Parses standard Vesuvius umbilicus JSON files (`control_points` `[{'x':..,'y':..,'z':..}]`,
    multi-branch `branches`, `(N, 3)` `(z, y, x)` arrays, or `{'z_l0', 'y_l0', 'x_l0'}` knot dicts).
  - Evaluates `(y_u(z), x_u(z))` safely across non-monotone S-folded axes and multi-branch scrolls.
  - Locks `TracedSheet.normal_zyx_uv` coherently toward `-r_hat` (inward recto-air direction), eliminating
    `180°` sign flips across `360°` umbilical core swirls while keeping standalone (`umbilicus=None`)
    operation 100% self-contained.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _parse_control_points_zyx(cps: list[Any]) -> np.ndarray:
    """Parse `[{'x': .., 'y': .., 'z': ..}, ...]` or `[[z, y, x], ...]` into `(N, 3)` float64 `(z, y, x)`."""
    if not cps:
        raise ValueError("Empty control_points in umbilicus specification")
    first = cps[0]
    if isinstance(first, dict):
        arr = np.asarray([[float(p["z"]), float(p["y"]), float(p["x"])] for p in cps], dtype=np.float64)
    else:
        arr = np.asarray(cps, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 3:
            raise ValueError(f"Expected (N, 3) control-point array, got shape={arr.shape}")
    return arr


@dataclass(frozen=True)
class UmbilicusSpline:
    """Multi-branch & S-fold-safe 3D polyline representation of a scroll's central axis in Level-0 `(z, y, x)` voxels."""

    scroll_id: str
    branches_zyx_l0: tuple[np.ndarray, ...]
    source: str = "memory"

    @classmethod
    def from_zyx_array(cls, pts_zyx_l0: np.ndarray, *, scroll_id: str = "custom", source: str = "array") -> UmbilicusSpline:
        arr = np.asarray(pts_zyx_l0, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] < 2:
            raise ValueError(f"Expected (N>=2, 3) (z, y, x) array, got shape={arr.shape}")
        return cls(scroll_id=scroll_id, branches_zyx_l0=(arr,), source=source)

    @classmethod
    def from_json(cls, path_or_obj: str | Path | dict[str, Any] | list[Any], *, scroll_id: str = "custom") -> UmbilicusSpline:
        src = "dict"
        if isinstance(path_or_obj, (str, Path)):
            p = Path(path_or_obj)
            src = p.name
            if scroll_id == "custom":
                scroll_id = p.stem.split("_")[0]
            raw = json.loads(p.read_text(encoding="utf-8"))
        else:
            raw = path_or_obj

        branches: list[np.ndarray] = []
        if isinstance(raw, list):
            branches.append(_parse_control_points_zyx(raw))
        elif isinstance(raw, dict):
            if "branches" in raw and isinstance(raw["branches"], list):
                for br in raw["branches"]:
                    cps = br.get("control_points", br) if isinstance(br, dict) else br
                    arr = _parse_control_points_zyx(cps)
                    if arr.shape[0] >= 2:
                        branches.append(arr)
            elif "control_points" in raw:
                branches.append(_parse_control_points_zyx(raw["control_points"]))
            elif "points_zyx" in raw:
                branches.append(_parse_control_points_zyx(raw["points_zyx"]))
            elif all(k in raw for k in ("z_l0", "y_l0", "x_l0")):
                arr = np.stack([raw["z_l0"], raw["y_l0"], raw["x_l0"]], axis=-1).astype(np.float64)
                branches.append(arr)
            else:
                for v in raw.values():
                    if isinstance(v, list) and len(v) >= 2 and isinstance(v[0], dict) and {"x", "y", "z"} <= set(v[0]):
                        branches.append(_parse_control_points_zyx(v))
        if not branches:
            raise ValueError(f"Could not parse >=2 control points from umbilicus JSON ({src})")
        return cls(scroll_id=scroll_id, branches_zyx_l0=tuple(branches), source=src)

    def center_yx_at_z(
        self,
        z_l0: np.ndarray | float,
        *,
        ref_yx_l0: tuple[float, float] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Evaluate `(y_u(z), x_u(z))` in L0 voxels for scalar or ND `z_l0` (`(..., 2)` output)."""
        z_arr = np.asarray(z_l0, dtype=np.float64)
        orig_shape = z_arr.shape
        z_flat = z_arr.reshape(-1)
        out_yx = np.empty((z_flat.size, 2), dtype=np.float64)
        ref = None if ref_yx_l0 is None else np.asarray(ref_yx_l0, dtype=np.float64).reshape(2)

        if len(self.branches_zyx_l0) == 1:
            br = self.branches_zyx_l0[0]
            dz = np.diff(br[:, 0])
            if np.all(dz > 0) or np.all(dz < 0):
                br_ord = br if dz[0] > 0 else br[::-1]
                out_yx[:, 0] = np.interp(z_flat, br_ord[:, 0], br_ord[:, 1])
                out_yx[:, 1] = np.interp(z_flat, br_ord[:, 0], br_ord[:, 2])
                return out_yx[0] if orig_shape == () else out_yx.reshape(*orig_shape, 2)

        for idx, zq in enumerate(z_flat):
            cands: list[np.ndarray] = []
            nearest_pt: np.ndarray | None = None
            nearest_dz = float("inf")
            for br in self.branches_zyx_l0:
                z0s = br[:-1, 0]
                z1s = br[1:, 0]
                lo = np.minimum(z0s, z1s)
                hi = np.maximum(z0s, z1s)
                hits = np.flatnonzero((zq >= lo) & (zq <= hi))
                for h in hits:
                    denom = z1s[h] - z0s[h]
                    t = 0.5 if abs(denom) < 1e-9 else (zq - z0s[h]) / denom
                    cands.append(br[h, 1:] + t * (br[h + 1, 1:] - br[h, 1:]))
                d_end = np.abs(br[:, 0] - zq)
                j = int(np.argmin(d_end))
                if float(d_end[j]) < nearest_dz:
                    nearest_dz = float(d_end[j])
                    nearest_pt = br[j, 1:]
            if not cands:
                assert nearest_pt is not None
                out_yx[idx] = nearest_pt
            elif len(cands) == 1 or ref is None:
                out_yx[idx] = cands[0]
            else:
                c_arr = np.stack(cands, axis=0)
                best = int(np.argmin(np.sum((c_arr - ref[None, :]) ** 2, axis=-1)))
                out_yx[idx] = c_arr[best]
        return out_yx[0] if orig_shape == () else out_yx.reshape(*orig_shape, 2)

    def inward_unit_vector_zyx(
        self,
        pts_zyx: np.ndarray,
        *,
        scale_from_l0: float = 1.0,
    ) -> np.ndarray:
        """Compute inward radial unit vector `-r_hat = (0, (y_u - y)/r, (x_u - x)/r)` in `(..., 3)` `(z, y, x)` order."""
        pts = np.asarray(pts_zyx, dtype=np.float64)
        pts_l0 = pts / max(float(scale_from_l0), 1e-8)
        ref_yx = (float(np.median(pts_l0[..., 1])), float(np.median(pts_l0[..., 2])))
        u_yx_l0 = self.center_yx_at_z(pts_l0[..., 0], ref_yx_l0=ref_yx)
        dy = u_yx_l0[..., 0] - pts_l0[..., 1]
        dx = u_yx_l0[..., 1] - pts_l0[..., 2]
        r = np.maximum(np.hypot(dy, dx), 1e-6)
        inw = np.zeros_like(pts_l0, dtype=np.float32)
        inw[..., 1] = (dy / r).astype(np.float32)
        inw[..., 2] = (dx / r).astype(np.float32)
        return inw


def orient_traced_sheets_inward(
    sheets: list[Any],
    *,
    crop_shape: tuple[int, int, int],
    dominant_n0: torch.Tensor,
    dominant_u0: torch.Tensor,
    dominant_v0: torch.Tensor,
    u_ax: torch.Tensor,
    v_ax: torch.Tensor,
    umbilicus: UmbilicusSpline,
    crop_origin_zyx_l0: tuple[int, int, int] = (0, 0, 0),
    scale_from_l0: float = 1.0,
) -> float:
    """Orient each `TracedSheet.normal_zyx_uv` toward the umbilicus inward radial vector `-r_hat`.

    Returns the weighted fraction `[0.0, 1.0]` of valid sheet vertices whose final normal satisfies `n · (-r_hat) > 0`.
    """
    if not sheets:
        return 1.0
    D, H, W = (int(v) for v in crop_shape)
    dev = dominant_n0.device
    oz, oy, ox = (float(v) for v in crop_origin_zyx_l0)
    c_zyx = torch.tensor([(D - 1) * 0.5, (H - 1) * 0.5, (W - 1) * 0.5], device=dev)
    u_g = u_ax[:, None]
    v_g = v_ax[None, :]

    tot_valid = 0
    tot_inward = 0
    for sh in sheets:
        sz = oz + c_zyx[0] + sh.h_uv * dominant_n0[0] + u_g * dominant_u0[0] + v_g * dominant_v0[0]
        sy = oy + c_zyx[1] + sh.h_uv * dominant_n0[1] + u_g * dominant_u0[1] + v_g * dominant_v0[1]
        sx = ox + c_zyx[2] + sh.h_uv * dominant_n0[2] + u_g * dominant_u0[2] + v_g * dominant_v0[2]
        pts_np = torch.stack([sz, sy, sx], dim=-1).detach().cpu().numpy()
        inw_t = torch.from_numpy(umbilicus.inward_unit_vector_zyx(pts_np, scale_from_l0=scale_from_l0)).to(dev)

        val_m = sh.valid_uv
        if bool(val_m.any().item()):
            dots = (sh.normal_zyx_uv * inw_t).sum(dim=-1)
            mean_dot = float(dots[val_m].mean().item())
            if mean_dot < 0.0:
                sh.normal_zyx_uv = -sh.normal_zyx_uv
                dots = -dots
            tot_valid += int(val_m.sum().item())
            tot_inward += int((dots[val_m] >= 0.0).sum().item())
    return float(tot_inward / max(tot_valid, 1))
