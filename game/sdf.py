"""P3 (WBS 4.1) | Signed Distance Field (SDF) 2D murni NumPy + baseline AABB.

Konvensi PRD:
- Satuan jarak adalah sel grid.
- Nilai positif  -> ruang kosong (udara).
- Nilai negatif -> area padat (objek / tepian tetap).
- Nilai nol     -> tepat di batas permukaan.

Titik pusat sel (row, col) berada di koordinat kontinu (x = col + 0.5, y = row + 0.5).
"""
from __future__ import annotations

import math

import numpy as np

EMPTY_FALLBACK_DIST = 1e3


def _nearest_distance_to_points(
    ys: np.ndarray,
    xs: np.ndarray,
    target_coords: np.ndarray,
    chunk_size: int = 2048,
) -> np.ndarray:
    """Hitung jarak Euclidean eksak dari titik (ys, xs) ke himpunan titik batas."""
    n_pts = len(ys)
    if n_pts == 0 or len(target_coords) == 0:
        return np.full(n_pts, EMPTY_FALLBACK_DIST, dtype=np.float32)

    pts = np.stack((ys.astype(np.float32), xs.astype(np.float32)), axis=1)
    tgt = target_coords.astype(np.float32)
    min_d2 = np.full(n_pts, np.inf, dtype=np.float32)
    for start in range(0, n_pts, chunk_size):
        sub = pts[start : start + chunk_size]
        dy = sub[:, None, 0] - tgt[None, :, 0]
        dx = sub[:, None, 1] - tgt[None, :, 1]
        d2 = dy * dy + dx * dx
        min_d2[start : start + chunk_size] = d2.min(axis=1)
    return np.sqrt(min_d2)


def _find_boundary_coords(mask: np.ndarray) -> np.ndarray:
    """Temukan sel yang bertetangga 4-arah dengan nilai kebalikan (batas solid/kosong)."""
    h, w = mask.shape
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    diff = (
        (mask != padded[:-2, 1:-1])
        | (mask != padded[2:, 1:-1])
        | (mask != padded[1:-1, :-2])
        | (mask != padded[1:-1, 2:])
    )
    by, bx = np.nonzero(diff)
    if len(by) == 0:
        return np.empty((0, 2), dtype=np.float32)
    return np.stack((by, bx), axis=1).astype(np.float32)


def compute_sdf(solid_mask: np.ndarray) -> np.ndarray:
    """Hitung SDF 2D dalam satuan sel dari mask boolean (True = padat)."""
    mask = np.asarray(solid_mask, dtype=bool)
    rows, cols = mask.shape
    if not np.any(mask):
        return np.full((rows, cols), EMPTY_FALLBACK_DIST, dtype=np.float32)
    if np.all(mask):
        return np.full((rows, cols), -EMPTY_FALLBACK_DIST, dtype=np.float32)

    boundary_solid = _find_boundary_coords(mask)
    solid_pts = boundary_solid[mask[boundary_solid[:, 0].astype(int), boundary_solid[:, 1].astype(int)]]
    empty_pts = boundary_solid[~mask[boundary_solid[:, 0].astype(int), boundary_solid[:, 1].astype(int)]]

    sdf = np.empty((rows, cols), dtype=np.float32)
    ey, ex = np.nonzero(~mask)
    sy, sx = np.nonzero(mask)

    # Geser 0.5 sel agar garis nol tepat berada di batas antar sel kosong dan padat.
    dist_out = _nearest_distance_to_points(ey, ex, solid_pts) - 0.5
    dist_in = _nearest_distance_to_points(sy, sx, empty_pts) - 0.5
    sdf[~mask] = np.maximum(0.0, dist_out)
    sdf[mask] = -np.maximum(0.0, dist_in)
    return sdf


def sample_sdf(sdf: np.ndarray, x: float, y: float) -> float:
    """Interpolasi bilinear nilai SDF di koordinat kontinu (x, y) satuan sel."""
    rows, cols = sdf.shape
    fx = x - 0.5
    fy = y - 0.5
    # Di luar sisi kiri/kanan dianggap batas terbuka (atau jauh di atas dianggap kosong).
    if fy < -1.0:
        return EMPTY_FALLBACK_DIST
    fx = max(0.0, min(cols - 1.001, fx))
    fy = max(0.0, min(rows - 1.001, fy))

    x0 = int(math.floor(fx))
    y0 = int(math.floor(fy))
    x1 = min(cols - 1, x0 + 1)
    y1 = min(rows - 1, y0 + 1)
    tx = fx - x0
    ty = fy - y0

    v00 = float(sdf[y0, x0])
    v10 = float(sdf[y0, x1])
    v01 = float(sdf[y1, x0])
    v11 = float(sdf[y1, x1])
    top = v00 * (1.0 - tx) + v10 * tx
    bot = v01 * (1.0 - tx) + v11 * tx
    return top * (1.0 - ty) + bot * ty


def sample_gradient(sdf: np.ndarray, x: float, y: float, eps: float = 0.5) -> tuple[float, float]:
    """Gradien normal SDF ternormalisasi yang mengarah ke ruang kosong."""
    dx = sample_sdf(sdf, x + eps, y) - sample_sdf(sdf, x - eps, y)
    dy = sample_sdf(sdf, x, y + eps) - sample_sdf(sdf, x, y - eps)
    mag = math.hypot(dx, dy)
    if mag < 1e-6:
        return (0.0, -1.0)
    return (dx / mag, dy / mag)


def aabb_collides_mask(
    solid_mask: np.ndarray,
    cx: float,
    cy: float,
    half_w: float,
    half_h: float,
) -> bool:
    """Baseline kotak pembatas (AABB) untuk eksperimen pembanding WBS 6.3."""
    rows, cols = solid_mask.shape
    x0 = max(0, int(math.floor(cx - half_w)))
    x1 = min(cols, int(math.ceil(cx + half_w)))
    y0 = max(0, int(math.floor(cy - half_h)))
    y1 = min(rows, int(math.ceil(cy + half_h)))
    if x1 <= x0 or y1 <= y0:
        return False
    return bool(np.any(solid_mask[y0:y1, x0:x1]))
