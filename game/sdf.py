"""P3 (WBS 4.1) | Signed Distance Field (SDF) 2D murni NumPy + baseline AABB.

Konvensi PRD:
- Satuan jarak adalah sel grid.
- Nilai positif  -> ruang kosong (udara).
- Nilai negatif -> area padat (objek / tepian tetap).
- Nilai nol     -> tepat di batas permukaan.

Implementasi memakai Transformasi Jarak Euclidean 2D separable (eksak):
    d2(y, x) = min_u [ (y - u)^2 + min_{k: S[u,k]} (x - k)^2 ]
Kompleksitas bergantung hanya pada ukuran grid (bukan jumlah piksel batas),
sehingga FPS tetap stabil tinggi bahkan saat >70% layar penuh objek kamera.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

EMPTY_FALLBACK_DIST = 1e3


def _reference_edt_2d(target_mask: np.ndarray, row_chunk: int = 32) -> np.ndarray:
    """Transformasi jarak Euclidean 2D eksak murni NumPy ke piksel bernilai True."""
    rows, cols = target_mask.shape
    mask = np.asarray(target_mask, dtype=bool)
    if not np.any(mask):
        return np.full((rows, cols), EMPTY_FALLBACK_DIST, dtype=np.float32)

    # Pass 1 (horizontal): untuk tiap baris r dan kolom x, cari min_k (x - k)^2 dengan mask[r, k] True.
    xs = np.arange(cols, dtype=np.float32)
    dx2 = (xs[:, None] - xs[None, :]) ** 2  # (cols, cols)
    h_d2 = np.empty((rows, cols), dtype=np.float32)
    inf = np.float32(np.inf)

    for r0 in range(0, rows, row_chunk):
        r1 = min(rows, r0 + row_chunk)
        # sub: (chunk, cols) -> expand jadi (chunk, 1, cols) untuk memfilter k yang aktif.
        sub_mask = mask[r0:r1, None, :]
        cand = np.where(sub_mask, dx2[None, :, :], inf)
        h_d2[r0:r1] = cand.min(axis=2)

    # Pass 2 (vertikal): untuk tiap kolom x dan baris y, cari min_u [ (y - u)^2 + h_d2[u, x] ].
    ys = np.arange(rows, dtype=np.float32)
    dy2 = (ys[:, None] - ys[None, :]) ** 2  # (rows, rows)
    out_d2 = np.empty((rows, cols), dtype=np.float32)
    for r0 in range(0, rows, row_chunk):
        r1 = min(rows, r0 + row_chunk)
        # (chunk, rows, 1) + (1, rows, cols) -> min atas u (axis=1)
        cand = dy2[r0:r1, :, None] + h_d2[None, :, :]
        out_d2[r0:r1] = cand.min(axis=1)

    return np.sqrt(out_d2)


def _exact_edt_2d(target_mask: np.ndarray, row_chunk: int = 32) -> np.ndarray:
    """Nearest target on each side, then minimize squared distance over rows."""
    mask = np.asarray(target_mask, dtype=bool)
    h, w = mask.shape
    if not mask.any():
        return np.full(mask.shape, EMPTY_FALLBACK_DIST, dtype=np.float32)
    x = np.arange(w, dtype=np.float32)
    left = np.maximum.accumulate(np.where(mask, x, -np.inf), axis=1)
    right = np.minimum.accumulate(np.where(mask, x, np.inf)[:, ::-1], axis=1)[:, ::-1]
    horizontal = np.minimum(x - left, right - x) ** 2
    y = np.arange(h, dtype=np.float32)
    result = np.empty_like(horizontal)
    for start in range(0, h, row_chunk):
        part = slice(start, start + row_chunk)
        vertical = (y[part, None] - y[None, :]) ** 2
        result[part] = (vertical[:, :, None] + horizontal).min(axis=1)
    return np.sqrt(result)


def compute_sdf(solid_mask: np.ndarray) -> np.ndarray:
    """Reuse identical frames. Callers get independent writable arrays."""
    mask = np.asarray(solid_mask, dtype=bool)
    return _cached_sdf(mask.shape, mask.tobytes()).copy()


@lru_cache(maxsize=1)
def _cached_sdf(shape, data):
    return _build_sdf(np.frombuffer(data, dtype=bool).reshape(shape))


def _build_sdf(solid_mask: np.ndarray, edt=_exact_edt_2d) -> np.ndarray:
    """Hitung SDF 2D eksak dalam satuan sel dari mask boolean (True = padat)."""
    mask = np.asarray(solid_mask, dtype=bool)
    rows, cols = mask.shape
    if not np.any(mask):
        return np.full((rows, cols), EMPTY_FALLBACK_DIST, dtype=np.float32)
    if np.all(mask):
        return np.full((rows, cols), -EMPTY_FALLBACK_DIST, dtype=np.float32)

    # Geser 0.5 sel agar garis nol tepat berada di batas antar sel kosong dan padat.
    dist_out = edt(mask) - 0.5
    dist_in = edt(~mask) - 0.5
    sdf = np.where(mask, -np.maximum(0.0, dist_in), np.maximum(0.0, dist_out)).astype(np.float32)
    return sdf


def sample_sdf(sdf: np.ndarray, x: float, y: float) -> float:
    """Interpolasi bilinear nilai SDF di koordinat kontinu (x, y) satuan sel."""
    rows, cols = sdf.shape
    fx = x - 0.5
    fy = y - 0.5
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
