"""WBS 1.2 | Pemeriksa kontrak data config.py dan mock_data.py."""
from __future__ import annotations

import numpy as np

from config import BLOCK, GRID_COLS, GRID_ROWS, HEIGHT, WIDTH
from mock_data import create_mock_scene, scene


def main() -> None:
    assert WIDTH == 640 and HEIGHT == 480 and BLOCK == 8, "Konstanta dasar tidak sesuai PRD."
    assert GRID_COLS == 80 and GRID_ROWS == 60, (
        f"TODO 1.2a belum sesuai: GRID_COLS={GRID_COLS}, GRID_ROWS={GRID_ROWS}"
    )

    frame, mask = create_mock_scene()
    assert frame.shape == (HEIGHT, WIDTH, 3), f"Shape frame salah: {frame.shape}"
    assert frame.dtype == np.uint8, f"Dtype frame salah: {frame.dtype}"
    assert mask.shape == (HEIGHT, WIDTH), f"Shape mask salah: {mask.shape}"
    assert mask.dtype == bool, f"Dtype mask salah: {mask.dtype}"
    assert int(mask.sum()) > 1000, "Area objek mock terlalu kecil."

    # Pastikan setidaknya terdapat 3 warna berbeda di dalam mask (buku merah, botol biru, baji hijau).
    unique_colors = np.unique(frame[mask], axis=0)
    assert len(unique_colors) >= 3, f"Objek mock harus punya >=3 warna, ditemukan {len(unique_colors)}."

    # Pastikan scene() demo kosong tidak memiliki piksel objek.
    _, empty_mask = scene("empty")
    assert not empty_mask.any(), "scene('empty') harus menghasilkan mask kosong."

    print(
        f"[OK] config: grid={GRID_ROWS}x{GRID_COLS} (block={BLOCK}) | "
        f"mock: frame={frame.shape} {frame.dtype}, mask={mask.shape} {mask.dtype}, "
        f"object_px={int(mask.sum())}, unique_colors={len(unique_colors)}"
    )


if __name__ == "__main__":
    main()
