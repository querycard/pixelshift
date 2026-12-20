"""P2 (WBS 3.2) | Kuantisasi warna ke palet terbatas (8, 16, atau 32 warna).

Seluruh metode ditulis sendiri menggunakan NumPy dan hanya mempelajari palet
dari sel objek aktif (pixel_mask == True) agar kuota warna tidak habis oleh latar.
"""
from __future__ import annotations

import numpy as np

from config import DEFAULT_PALETTE_SIZE, DEFAULT_QUANTIZE_METHOD


def median_cut_palette(colors: np.ndarray, num_colors: int) -> np.ndarray:
    """Bangun palet adaptif dengan membelah bucket RGB ber-rentang terlebar."""
    pts = np.asarray(colors, dtype=np.float32)
    if len(pts) == 0:
        return np.zeros((1, 3), dtype=np.uint8)
    unique_pts = np.unique(pts.astype(np.uint8), axis=0)
    if len(unique_pts) <= num_colors:
        return unique_pts

    buckets: list[np.ndarray] = [pts]
    while len(buckets) < num_colors:
        # Pilih bucket dengan jumlah warna > 1 dan rentang kanal terbesar.
        best_idx = -1
        best_range = -1.0
        best_ch = 0
        for idx, b in enumerate(buckets):
            if len(b) <= 1:
                continue
            ranges = b.max(axis=0) - b.min(axis=0)
            ch = int(np.argmax(ranges))
            r = float(ranges[ch])
            if r > best_range:
                best_range = r
                best_idx = idx
                best_ch = ch
        if best_idx < 0 or best_range <= 0.0:
            break

        target = buckets.pop(best_idx)
        order = np.argsort(target[:, best_ch], kind="mergesort")
        target = target[order]
        mid = len(target) // 2
        if mid == 0 or mid == len(target):
            buckets.append(target)
            break
        buckets.append(target[:mid])
        buckets.append(target[mid:])

    palette = np.array([np.round(b.mean(axis=0)).clip(0, 255) for b in buckets], dtype=np.uint8)
    return palette


def uniform_palette(num_colors: int) -> np.ndarray:
    """Bangun palet seragam deterministik untuk perbandingan kecepatan & kualitas."""
    if num_colors == 8:
        dims = (2, 2, 2)
    elif num_colors == 16:
        dims = (2, 4, 2)
    elif num_colors == 32:
        dims = (4, 4, 2)
    else:
        n = max(2, int(round(num_colors ** (1.0 / 3.0))))
        dims = (n, n, n)
    rs = np.linspace(0, 255, dims[0], dtype=np.uint8)
    gs = np.linspace(0, 255, dims[1], dtype=np.uint8)
    bs = np.linspace(0, 255, dims[2], dtype=np.uint8)
    grid = np.stack(np.meshgrid(rs, gs, bs, indexing="ij"), axis=-1).reshape(-1, 3)
    return grid[:num_colors]


def kmeans_palette(
    colors: np.ndarray,
    num_colors: int,
    max_iters: int = 8,
    seed: int = 42,
) -> np.ndarray:
    """Bangun palet dengan K-Means sederhana di ruang RGB (seed tetap)."""
    pts = np.asarray(colors, dtype=np.float32)
    if len(pts) == 0:
        return np.zeros((1, 3), dtype=np.uint8)
    unique_pts = np.unique(pts.astype(np.uint8), axis=0)
    if len(unique_pts) <= num_colors:
        return unique_pts

    rng = np.random.default_rng(seed)
    init_idx = rng.choice(len(pts), size=num_colors, replace=False)
    centroids = pts[init_idx].copy()

    for _ in range(max_iters):
        # Jarak kuadrat (N, K)
        dists = np.sum((pts[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
        labels = np.argmin(dists, axis=1)
        new_centroids = centroids.copy()
        for k in range(num_colors):
            members = pts[labels == k]
            if len(members) > 0:
                new_centroids[k] = members.mean(axis=0)
        if np.allclose(new_centroids, centroids, atol=0.5):
            break
        centroids = new_centroids

    return np.round(centroids).clip(0, 255).astype(np.uint8)


def apply_palette(
    pixel_frame: np.ndarray,
    pixel_mask: np.ndarray,
    palette: np.ndarray,
) -> np.ndarray:
    """Petakan setiap sel aktif ke warna palet terdekat (Euclidean^2 RGB)."""
    out = np.zeros_like(pixel_frame, dtype=np.uint8)
    active = np.asarray(pixel_mask, dtype=bool)
    if not np.any(active) or len(palette) == 0:
        return out

    colors = pixel_frame[active].astype(np.int32)
    pal = palette.astype(np.int32)
    # Chunking menjaga memori tetap kecil jika jumlah sel aktif besar (mis. block=4).
    mapped = np.empty_like(colors, dtype=np.uint8)
    chunk_size = 4096
    for start in range(0, len(colors), chunk_size):
        sub = colors[start : start + chunk_size]
        diff = sub[:, None, :] - pal[None, :, :]
        dists = np.sum(diff * diff, axis=2)
        nearest = np.argmin(dists, axis=1)
        mapped[start : start + chunk_size] = palette[nearest]
    out[active] = mapped
    return out


def quantize_colors(
    pixel_frame: np.ndarray,
    pixel_mask: np.ndarray,
    num_colors: int = DEFAULT_PALETTE_SIZE,
    method: str = DEFAULT_QUANTIZE_METHOD,
) -> np.ndarray:
    """Kuantisasi warna sel aktif pada pixel_frame ke `num_colors` warna."""
    if num_colors <= 0:
        out = np.zeros_like(pixel_frame, dtype=np.uint8)
        out[pixel_mask] = pixel_frame[pixel_mask]
        return out

    active_colors = pixel_frame[pixel_mask]
    if len(active_colors) == 0:
        return np.zeros_like(pixel_frame, dtype=np.uint8)

    if method == "median_cut":
        palette = median_cut_palette(active_colors, num_colors)
    elif method == "uniform":
        palette = uniform_palette(num_colors)
    elif method == "kmeans":
        palette = kmeans_palette(active_colors, num_colors)
    else:
        raise ValueError(f"Metode kuantisasi tidak dikenal: {method!r}")

    return apply_palette(pixel_frame, pixel_mask, palette)
