"""WBS 1.3 | Tata letak arena tetap yang diskalakan otomatis untuk berbagai ukuran blok."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config import (
    LEDGE_TOP_ROW,
    LEFT_LEDGE_END,
    PLAYER_RADIUS_REF,
    PLAYER_SPAWN_REF,
    PORTAL_CENTER_REF,
    PORTAL_SIZE_REF,
    REF_GRID_COLS,
    REF_GRID_ROWS,
    RIGHT_LEDGE_START,
)


@dataclass(frozen=True)
class ArenaLayout:
    """Seluruh ukuran berada dalam satuan sel grid aktif (rows x cols)."""

    rows: int
    cols: int
    left_ledge_end: int
    right_ledge_start: int
    ledge_top_row: int
    spawn_pos: tuple[float, float]
    player_radius: float
    portal_center: tuple[float, float]
    portal_size: tuple[float, float]

    def build_terrain_mask(self) -> np.ndarray:
        """Mask boolean untuk dua tepian tetap arena (kiri & kanan jurang)."""
        mask = np.zeros((self.rows, self.cols), dtype=bool)
        mask[self.ledge_top_row :, : self.left_ledge_end] = True
        mask[self.ledge_top_row :, self.right_ledge_start :] = True
        return mask

    def portal_overlaps(self, x: float, y: float, radius: float) -> bool:
        """Cek apakah lingkaran karakter menyentuh area portal kanan."""
        px, py = self.portal_center
        hw, hh = self.portal_size[0] / 2.0, self.portal_size[1] / 2.0
        nearest_x = max(px - hw, min(x, px + hw))
        nearest_y = max(py - hh, min(y, py + hh))
        dx = x - nearest_x
        dy = y - nearest_y
        return (dx * dx + dy * dy) <= (radius * radius)


def make_arena_layout(rows: int, cols: int) -> ArenaLayout:
    """Skalakan tata letak referensi (80x60) ke dimensi grid aktif (rows x cols)."""
    sx = cols / REF_GRID_COLS
    sy = rows / REF_GRID_ROWS
    return ArenaLayout(
        rows=rows,
        cols=cols,
        left_ledge_end=int(round(LEFT_LEDGE_END * sx)),
        right_ledge_start=int(round(RIGHT_LEDGE_START * sx)),
        ledge_top_row=int(round(LEDGE_TOP_ROW * sy)),
        spawn_pos=(PLAYER_SPAWN_REF[0] * sx, PLAYER_SPAWN_REF[1] * sy),
        player_radius=PLAYER_RADIUS_REF * sx,
        portal_center=(PORTAL_CENTER_REF[0] * sx, PORTAL_CENTER_REF[1] * sy),
        portal_size=(PORTAL_SIZE_REF[0] * sx, PORTAL_SIZE_REF[1] * sy),
    )


def merge_masks(object_mask: np.ndarray, terrain_mask: np.ndarray) -> np.ndarray:
    """Gabungkan mask objek fisik dan tepian tetap agar rendering & SDF memakai data identik."""
    if object_mask.shape != terrain_mask.shape:
        raise ValueError(f"Ukuran mask berbeda: object={object_mask.shape}, terrain={terrain_mask.shape}")
    return np.logical_or(object_mask, terrain_mask)
