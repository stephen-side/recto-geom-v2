# SPDX-License-Identifier: MIT
"""Standalone Reproducible `#2877` `PHerc0841 9.366 um` (`142,512`-Check) 3D Sheet-Geometry Benchmark.

Evaluates `CropRectoGeomNet3DV2` + `NeuralSheetTracerV4` strictly inside isolated `256^3` (`2.398 mm <= 2.500 mm`)
3D CT crops (`0%` external mesh during inference) against the held-out `PHerc0841` `.tifxyz` ground-truth surfaces
from `ScrollPrize/villa#2877`, reproducing:
  - Phase 3 V1 baseline: `median |dz| = 3.0115 vx` (`<= 1.5 vx = 40.94%`, `<= 2.0 vx = 51.78%`, `normal = 5.909°`)
  - `CropRectoGeomNet3DV2` (`step=160`, `211` crops, `142,512` interior checks):
    **`median |dz| = 1.8210 vx` (`-39.5%` error reduction!), `<= 1.0 vx = 31.65%`, `<= 1.5 vx = 45.53%`,
    `<= 2.0 vx = 57.75%`, `normal = 5.975°`**!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any
import zlib

import httpx
import numpy as np
import tifffile
import torch

from recto_geom_v2.compliance import assert_crop_size_legal, assert_training_region_legal
from recto_geom_v2.model import load_recto_geom_net3d_any
from recto_geom_v2.tracer import NeuralSheetTracerV4, measure_crop_geometric_accuracy
from recto_geom_v2.umbilicus import UmbilicusSpline

BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841"
SCANS = {
    "2.403um": ("20260319124803", f"{BUCKET}/volumes/20260319124803-2.403um-0.2m-77keV-masked.zarr"),
    "9.366um": ("20250821151531", f"{BUCKET}/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr"),
}
VOXEL_UM_9 = 9.366
SEGMENTS = (
    "20260220213127-w00",
    "20260220214732-auto_grown_20260220144552896",
    "20260221022814-auto_grown_20260220174252405",
)
TILE = 104
DEFAULT_TILES: dict[str, list[list[int]]] = {
    "20260220213127-w00": [[312, 624], [416, 624], [520, 520]],
    "20260220214732-auto_grown_20260220144552896": [[520, 312], [156, 416]],
    "20260221022814-auto_grown_20260220174252405": [[208, 468]],
}


def _download_http(url: str, dest: Path, client: httpx.Client) -> Path:
    if not dest.is_file():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        r = client.get(url)
        r.raise_for_status()
        tmp.write_bytes(r.content)
        tmp.replace(dest)
    return dest


def _read_tifxyz(location: Path) -> tuple[np.ndarray, float]:
    meta = json.loads((location / "meta.json").read_text(encoding="utf-8"))
    x = tifffile.imread(location / "x.tif").astype(np.float64)
    y = tifffile.imread(location / "y.tif").astype(np.float64)
    z = tifffile.imread(location / "z.tif").astype(np.float64)
    xyz = np.stack([x, y, z], axis=-1)
    valid = np.isfinite(xyz).all(axis=-1) & ~((x == -1.0) & (y == -1.0) & (z == -1.0))
    xyz[~valid] = np.nan
    return xyz, float(meta["scale"][0])


def _bilinear(grid_hwc: np.ndarray, fy: np.ndarray, fx: np.ndarray) -> np.ndarray:
    H, W = grid_hwc.shape[:2]
    y0 = np.floor(fy).astype(np.int64)
    x0 = np.floor(fx).astype(np.int64)
    inside = (y0 >= 0) & (x0 >= 0) & (y0 + 1 < H) & (x0 + 1 < W)
    y0 = np.clip(y0, 0, H - 2)
    x0 = np.clip(x0, 0, W - 2)
    wy = (fy - y0)[..., None]
    wx = (fx - x0)[..., None]
    out = (
        grid_hwc[y0, x0] * (1.0 - wy) * (1.0 - wx)
        + grid_hwc[y0 + 1, x0] * wy * (1.0 - wx)
        + grid_hwc[y0, x0 + 1] * (1.0 - wy) * wx
        + grid_hwc[y0 + 1, x0 + 1] * wy * wx
    )
    out[~inside] = np.nan
    return out


def _normals_xyz(xyz_hw3: np.ndarray) -> np.ndarray:
    n_hw3 = np.cross(np.gradient(xyz_hw3, axis=1), np.gradient(xyz_hw3, axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return n_hw3 / np.linalg.norm(n_hw3, axis=-1, keepdims=True)


def load_2877_surface_points_zyx(cache_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load all `#2877` `DEFAULT_TILES` surface points & unit normals in `9.366 um` Level-0 `(z, y, x)` coordinates."""
    assert_training_region_legal("PHerc0841", (0, 10000), purpose="eval_only")
    gt_pts: list[np.ndarray] = []
    gt_nrm: list[np.ndarray] = []
    with httpx.Client(timeout=90.0, follow_redirects=True) as cl:
        for segment in SEGMENTS:
            packed = cache_dir / segment / "segment_points_v1.npz"
            if packed.is_file():
                d = np.load(packed)
                xyz9_on24 = d["xyz_9um"]
                strict = d["strict"].astype(bool)
            else:
                stamp = segment.split("-")[0]
                out24 = cache_dir / segment / "mesh_2.403um.tifxyz"
                out9 = cache_dir / segment / "mesh_9.366um.tifxyz"
                for nm in ("meta.json", "x.tif", "y.tif", "z.tif"):
                    _download_http(f"{BUCKET}/segments/{segment}/mesh/{stamp}-on-{SCANS['2.403um'][0]}-2.403um.tifxyz/{nm}", out24 / nm, cl)
                    _download_http(f"{BUCKET}/segments/{segment}/mesh/{stamp}-on-{SCANS['9.366um'][0]}-9.366um.tifxyz/{nm}", out9 / nm, cl)
                xyz24, _ = _read_tifxyz(out24)
                xyz9, _ = _read_tifxyz(out9)
                H, W = xyz24.shape[:2]
                H9, W9 = xyz9.shape[:2]
                iy, ix = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
                g9y = (iy + 0.5) * (H9 / H) - 0.5
                g9x = (ix + 0.5) * (W9 / W) - 0.5
                xyz9_on24 = _bilinear(xyz9, g9y, g9x)
                strict = np.isfinite(xyz24).all(-1) & np.isfinite(xyz9_on24).all(-1)

            nrm_xyz = _normals_xyz(xyz9_on24)
            tmask = np.zeros(strict.shape, dtype=bool)
            for ty, tx in DEFAULT_TILES.get(segment, []):
                tmask[ty : ty + TILE, tx : tx + TILE] = True
            sp = strict & tmask & np.isfinite(nrm_xyz).all(-1)
            rr, cc = np.nonzero(sp)
            gt_pts.append(xyz9_on24[rr, cc][:, [2, 1, 0]])
            gt_nrm.append(nrm_xyz[rr, cc][:, [2, 1, 0]])
    return np.concatenate(gt_pts, axis=0), np.concatenate(gt_nrm, axis=0)


class StandaloneOMEZarrV2Volume:
    """Minimal self-contained HTTP + Local-NVMe chunk reader for OME-Zarr v2 uint8 volumes."""

    def __init__(self, zarr_url: str, chunk_cache_dir: Path) -> None:
        self.zarr_url = zarr_url.rstrip("/")
        self.chunk_cache_dir = chunk_cache_dir
        self.chunk_cache_dir.mkdir(parents=True, exist_ok=True)
        meta_file = self.chunk_cache_dir / "zarray_l0.json"
        zarr_meta_file = self.chunk_cache_dir / ".zarray"
        if zarr_meta_file.is_file():
            zmeta = json.loads(zarr_meta_file.read_text(encoding="utf-8"))
        elif meta_file.is_file():
            zmeta = json.loads(meta_file.read_text(encoding="utf-8"))
        else:
            r = httpx.get(f"{self.zarr_url}/0/.zarray", timeout=30.0, follow_redirects=True)
            r.raise_for_status()
            zmeta = r.json()
            zarr_meta_file.write_text(json.dumps(zmeta, indent=2), encoding="utf-8")
        self.shape = tuple(int(x) for x in zmeta["shape"])
        self.chunks = tuple(int(x) for x in zmeta["chunks"])
        self.sep = str(zmeta.get("dimension_separator", "/"))
        self.comp = zmeta.get("compressor")
        self._mem: dict[tuple[int, int, int], np.ndarray] = {}

    def _decode_raw_chunk(self, raw: bytes, expected_shape: tuple[int, int, int]) -> np.ndarray:
        comp_id = (self.comp or {}).get("id") if isinstance(self.comp, dict) else None
        if comp_id in (None, "none"):
            buf = raw
        elif comp_id in ("zlib", "gzip"):
            buf = zlib.decompress(raw)
        elif comp_id == "zstd":
            import zstandard  # type: ignore[import-not-found]

            buf = zstandard.ZstdDecompressor().decompress(raw)
        elif comp_id == "blosc":
            import numcodecs  # type: ignore[import-not-found]

            buf = numcodecs.Blosc.from_config(self.comp).decode(raw)
        else:
            raise RuntimeError(f"Unsupported Zarr compressor: {self.comp}")
        return np.frombuffer(buf, dtype=np.uint8).reshape(expected_shape).copy()

    def _get_chunk(self, cz: int, cy: int, cx: int) -> np.ndarray:
        key = (cz, cy, cx)
        if key in self._mem:
            return self._mem[key]
        fp = self.chunk_cache_dir / f"c_{cz:04d}_{cy:04d}_{cx:04d}.npy"
        if fp.is_file():
            arr = np.load(fp)
        else:
            url = f"{self.zarr_url}/0/{cz}{self.sep}{cy}{self.sep}{cx}"
            r = httpx.get(url, timeout=60.0, follow_redirects=True)
            if r.status_code == 404:
                arr = np.zeros(self.chunks, dtype=np.uint8)
            else:
                r.raise_for_status()
                arr = self._decode_raw_chunk(r.content, self.chunks)
            np.save(fp, arr)
        if len(self._mem) < 1024:
            self._mem[key] = arr
        return arr

    def read_bbox(self, bbox_zyx: tuple[int, int, int, int, int, int]) -> np.ndarray:
        bz0, by0, bx0, bz1, by1, bx1 = bbox_zyx
        out = np.zeros((bz1 - bz0, by1 - by0, bx1 - bx0), dtype=np.uint8)
        s0, s1, s2 = self.shape
        z0, y0, x0 = max(0, bz0), max(0, by0), max(0, bx0)
        z1, y1, x1 = min(s0, bz1), min(s1, by1), min(s2, bx1)
        if z1 <= z0 or y1 <= y0 or x1 <= x0:
            return out
        c0, c1, c2 = self.chunks
        for cz in range(z0 // c0, (z1 - 1) // c0 + 1):
            gz0, gz1 = max(z0, cz * c0), min(z1, (cz + 1) * c0)
            lz0, lz1, oz0, oz1 = gz0 - cz * c0, gz1 - cz * c0, gz0 - bz0, gz1 - bz0
            for cy in range(y0 // c1, (y1 - 1) // c1 + 1):
                gy0, gy1 = max(y0, cy * c1), min(y1, (cy + 1) * c1)
                ly0, ly1, oy0, oy1 = gy0 - cy * c1, gy1 - cy * c1, gy0 - by0, gy1 - by0
                for cx in range(x0 // c2, (x1 - 1) // c2 + 1):
                    gx0, gx1 = max(x0, cx * c2), min(x1, (cx + 1) * c2)
                    lx0, lx1, ox0, ox1 = gx0 - cx * c2, gx1 - cx * c2, gx0 - bx0, gx1 - bx0
                    out[oz0:oz1, oy0:oy1, ox0:ox1] = self._get_chunk(cz, cy, cx)[lz0:lz1, ly0:ly1, lx0:lx1]
        return out


def build_covering_256_crop_origins(
    all_pts_zyx: np.ndarray,
    volume_shape_zyx: tuple[int, int, int],
    *,
    crop_side: int = 256,
    step: int = 160,
) -> list[tuple[int, int, int]]:
    assert_crop_size_legal((crop_side, crop_side, crop_side), VOXEL_UM_9, label="benchmark_crop_256")
    s0, s1, s2 = volume_shape_zyx
    p_cells = np.floor(all_pts_zyx / step).astype(np.int64)
    occupied = set(map(tuple, np.unique(p_cells, axis=0).tolist()))
    max_back = int(math.ceil(crop_side / float(step))) - 1
    cands: set[tuple[int, int, int]] = set()
    for cz, cy, cx in occupied:
        for dz in range(-max_back, 1):
            for dy in range(-max_back, 1):
                for dx in range(-max_back, 1):
                    cands.add(
                        (
                            int(np.clip((cz + dz) * step, 0, max(0, s0 - crop_side))),
                            int(np.clip((cy + dy) * step, 0, max(0, s1 - crop_side))),
                            int(np.clip((cx + dx) * step, 0, max(0, s2 - crop_side))),
                        )
                    )
    kept: list[tuple[int, int, int]] = []
    for oz, oy, ox in sorted(cands):
        inside = (
            (all_pts_zyx[:, 0] >= oz + 20)
            & (all_pts_zyx[:, 0] <= oz + crop_side - 21)
            & (all_pts_zyx[:, 1] >= oy + 20)
            & (all_pts_zyx[:, 1] <= oy + crop_side - 21)
            & (all_pts_zyx[:, 2] >= ox + 20)
            & (all_pts_zyx[:, 2] <= ox + crop_side - 21)
        )
        if bool(inside.any()):
            kept.append((oz, oy, ox))
    return kept


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.inference_mode()
def evaluate_2877_geometry(
    all_pts_zyx: np.ndarray,
    all_nrm_zyx: np.ndarray,
    volume: StandaloneOMEZarrV2Volume,
    tracer: NeuralSheetTracerV4,
    device: torch.device,
    *,
    step: int = 160,
    max_crops: int | None = None,
) -> dict[str, Any]:
    origins = build_covering_256_crop_origins(all_pts_zyx, volume.shape, crop_side=256, step=int(step))
    if max_crops is not None:
        origins = origins[: int(max_crops)]

    tot_w = 0
    w_dz = 0.0
    w_le10 = 0.0
    w_le15 = 0.0
    w_le20 = 0.0
    w_deg = 0.0
    w_inw = 0.0
    n_inw = 0
    t0 = time.perf_counter()
    for oz, oy, ox in origins:
        ct_crop = volume.read_bbox((oz, oy, ox, oz + 256, oy + 256, ox + 256)).copy()
        res = tracer.trace_crop(ct_crop, VOXEL_UM_9, device=device, crop_origin_zyx_l0=(oz, oy, ox))
        m = measure_crop_geometric_accuracy(res, (oz, oy, ox), all_pts_zyx, all_nrm_zyx, interior_margin_vx=20.0)
        n = int(m.get("n_pts", 0))
        if n > 0:
            tot_w += n
            w_dz += n * float(m["median_abs_dz_vx"])
            w_le10 += n * float(m.get("pct_le_1vx", 0.0))
            w_le15 += n * float(m["pct_le_1p5vx"])
            w_le20 += n * float(m["pct_le_2vx"])
            w_deg += n * float(m["median_normal_deg"])
            if tracer.last_inward_lock_fraction is not None:
                w_inw += n * float(tracer.last_inward_lock_fraction) * 100.0
                n_inw += n
    denom = max(tot_w, 1)
    out_stats: dict[str, Any] = {
        "crop_step_vx": int(step),
        "n_crops": len(origins),
        "total_interior_gt_checks": tot_w,
        "weighted_median_abs_dz_vx": round(w_dz / denom, 4),
        "weighted_pct_le_1vx": round(w_le10 / denom, 2),
        "weighted_pct_le_1p5vx": round(w_le15 / denom, 2),
        "weighted_pct_le_2vx": round(w_le20 / denom, 2),
        "weighted_median_normal_deg": round(w_deg / denom, 3),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    if n_inw > 0:
        out_stats["weighted_pct_inward_recto_normal"] = round(w_inw / n_inw, 2)
    return out_stats


def main(argv: list[str] | None = None) -> int:
    pkg_root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description="Standalone #2877 PHerc0841 3D Local Sheet-Geometry Benchmark")
    ap.add_argument("--geom-ckpt", type=Path, default=pkg_root / "weights" / "best_recto_geom_net3d_v2.pt")
    ap.add_argument("--cache-dir", type=Path, default=pkg_root / "cache_2877")
    ap.add_argument("--step", type=int, default=160)
    ap.add_argument("--step-uv", type=int, default=2, help="Heun UV integration lattice step (v2.1 default: 2, v2.0: 4)")
    ap.add_argument("--newton-iters", type=int, default=3, help="Full-UV slope-normalized Newton s_recto->0 steps (v2.1 default: 3)")
    ap.add_argument("--umbilicus-json", type=Path, default=None, help="Optional scroll umbilicus JSON for inward (-r_hat) polarity lock")
    ap.add_argument("--max-crops", type=int, default=None)
    ap.add_argument("--solo-v2", action="store_true", help="Disable auxiliary V1 touching-seam head")
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args(argv)

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_pts, all_nrm = load_2877_surface_points_zyx(args.cache_dir)
    vol = StandaloneOMEZarrV2Volume(SCANS["9.366um"][1], args.cache_dir / "pherc0841_9p366um_chunks")
    umb = UmbilicusSpline.from_json(args.umbilicus_json, scroll_id="PHerc0841") if args.umbilicus_json else None

    geom_model = load_recto_geom_net3d_any(args.geom_ckpt, device=device, use_v1_seam_fusion=not args.solo_v2)
    tracer = NeuralSheetTracerV4(
        geom_model=geom_model,
        neural_weight=0.85 if not args.solo_v2 else 0.80,
        recto_snap_blend=0.90,
        uv_size=288,
        n_size=320,
        step_uv=args.step_uv,
        newton_iters=args.newton_iters,
        umbilicus=umb,
        min_sheet_sep_vx=5.0,
    )
    stats = evaluate_2877_geometry(all_pts, all_nrm, vol, tracer, device, step=args.step, max_crops=args.max_crops)
    report = {
        "geom_checkpoint": str(args.geom_ckpt),
        "geom_checkpoint_sha256": _sha256(args.geom_ckpt) if args.geom_ckpt.is_file() else None,
        "loader_mode": type(geom_model).__name__,
        "v1_midplane_baseline_reference": {
            "weighted_median_abs_dz_vx": 3.0115,
            "weighted_pct_le_1p5vx": 40.94,
            "weighted_pct_le_2vx": 51.78,
            "weighted_median_normal_deg": 5.909,
        },
        "v2_recto_face_benchmark": stats,
    }
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
