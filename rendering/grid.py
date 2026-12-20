"""P2 (WBS 3.1) | Downsampling citra kamera menjadi grid blok & warna rata-rata objek.

Logika inti ditulis sendiri menggunakan operasi vektor NumPy:
- Ukuran blok dapat diubah (4, 8, atau 16 piksel) untuk eksperimen WBS 6.2.
- Sel dianggap padat jika jumlah piksel objek >= min_coverage * (block_size^2).
- Warna blok hanya dirata-ratakan dari piksel objek (mask == True), sehingga
  warna latar tidak pernah mencemari warna blok objek.
"""
from __future__ import annotations

import numpy as np

from config import BLOCK, DEFAULT_COVERAGE_THRESHOLD, coverage_pixels


def downsample_to_grid(
    frame: np.ndarray,
    mask: np.ndarray,
    block_size: int = BLOCK,
    min_coverage: float = DEFAULT_COVERAGE_THRESHOLD,
) -> tuple[np.ndarray, np.ndarray]:
    """Mengubah frame (H, W, 3) uint8 RGB dan mask (H, W) bool menjadi grid piksel.

    Mengembalikan:
    - pixel_frame: (H // b, W // b, 3) uint8 RGB (warna latar tidak masuk rata-rata)
    - pixel_mask:  (H // b, W // b) bool (True berarti sel padat)
    """
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"frame harus berbentuk (H, W, 3), diterima {frame.shape}")
    if mask.ndim != 2 or mask.shape != frame.shape[:2]:
        raise ValueError(f"mask harus berbentuk {frame.shape[:2]}, diterima {mask.shape}")
    h, w = mask.shape
    if block_size <= 0 or h % block_size != 0 or w % block_size != 0:
        raise ValueError(f"block_size={block_size} harus membagi habis ukuran {h}x{w}")

    rows = h // block_size
    cols = w // block_size
    mask_bool = np.asarray(mask, dtype=bool)

    # Susun menjadi (rows, block, cols, block) lalu hitung jumlah piksel objek tanpa transpose.
    mask_blocks = mask_bool.reshape(rows, block_size, cols, block_size)
    counts = mask_blocks.sum(axis=(1, 3), dtype=np.uint32)

    threshold = coverage_pixels(block_size, min_coverage)
    pixel_mask = counts >= threshold

    pixel_frame = np.zeros((rows, cols, 3), dtype=np.uint8)
    valid = counts > 0
    if np.any(valid):
        # Hanya hitung rata-rata pada blok yang memiliki piksel objek (menghemat ~85-90% kerja CPU).
        sum_dtype = np.uint16 if (block_size * block_size * 255) < 65535 else np.uint32
        frame_blocks = frame.reshape(rows, block_size, cols, block_size, 3)
        vy, vx = np.nonzero(valid)
        vb_rgb = frame_blocks[vy, :, vx, :, :]  # (N_valid, block, block, 3)
        vb_mask = mask_blocks[vy, :, vx, :]     # (N_valid, block, block)
        masked_sum = (vb_rgb * vb_mask[..., None]).sum(axis=(1, 2), dtype=sum_dtype)
        avg = np.round(masked_sum.astype(np.float32) / counts[vy, vx, None]).clip(0, 255).astype(np.uint8)
        pixel_frame[vy, vx] = avg

    # Sel non-padat dinolkan agar tampilan maupun evaluasi konsisten dengan pixel_mask.
    pixel_frame[~pixel_mask] = 0
    return pixel_frame, pixel_mask
