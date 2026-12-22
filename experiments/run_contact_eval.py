"""WBS 6.3 | Perbandingan keputusan kontak SDF vs kotak pembatas (AABB) pada 30 titik."""
from __future__ import annotations

import csv
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pygame

from config import BLOCK, grid_dims
from game import aabb_collides_mask, compute_sdf, make_arena_layout, merge_masks, sample_sdf
from mock_data import scene
from rendering import downsample_to_grid


def _circle_point_in_mask(mask: np.ndarray, cx: float, cy: float, radius: float) -> bool:
    """Acuan geometris presisi tinggi (sampling grid halus 8x8 di dalam lingkaran)."""
    rows, cols = mask.shape
    offsets = np.linspace(-radius, radius, 49)
    for dy in offsets:
        for dx in offsets:
            if dx * dx + dy * dy <= radius * radius:
                r = int(math.floor(cy + dy))
                c = int(math.floor(cx + dx))
                if 0 <= r < rows and 0 <= c < cols and mask[r, c]:
                    return True
    return False


def main() -> None:
    out_dir = ROOT / "results" / "contact_eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, cols = grid_dims(BLOCK)
    layout = make_arena_layout(rows, cols)
    terrain = layout.build_terrain_mask()
    radius = layout.player_radius

    # 30 titik pusat karakter: 10 bidang datar, 10 lereng, 10 celah/sudut.
    flat_f, flat_m = scene("flat")
    _, flat_pm = downsample_to_grid(flat_f, flat_m, block_size=BLOCK)
    flat_combined = merge_masks(flat_pm, terrain)
    flat_sdf = compute_sdf(flat_combined)

    slope_f, slope_m = scene("slope")
    _, slope_pm = downsample_to_grid(slope_f, slope_m, block_size=BLOCK)
    slope_combined = merge_masks(slope_pm, terrain)
    slope_sdf = compute_sdf(slope_combined)

    gap_f, gap_m = scene("empty")
    _, gap_pm = downsample_to_grid(gap_f, gap_m, block_size=BLOCK)
    gap_combined = merge_masks(gap_pm, terrain)
    gap_sdf = compute_sdf(gap_combined)

    # Titik uji dipilih di dekat permukaan & sudut agar menguji perbedaan lingkaran SDF vs AABB.
    points: list[tuple[str, float, float, np.ndarray, np.ndarray]] = []
    # 10 titik bidang datar (top row = 42)
    for dx in (-2.0, -0.5, 0.0, 0.5, 2.0):
        points.append(("flat", 38.0 + dx, 42.0 - radius - 0.15, flat_combined, flat_sdf))
        points.append(("flat", 38.0 + dx, 42.0 - radius + 0.25, flat_combined, flat_sdf))
    # 10 titik di sekitar lereng diagonal (menguji sudut miring tempat AABB rawan false-positive!)
    for i in range(10):
        x = 24.0 + i * 2.0
        col_i = int(np.clip(round(x), 0, cols - 1))
        ys = np.nonzero(slope_combined[:, col_i])[0]
        top_y = float(ys[0]) if len(ys) > 0 else 43.0
        offset = -0.25 if i % 2 == 0 else 0.15
        points.append(("slope", x, top_y - radius + offset, slope_combined, slope_sdf))
    # 10 titik di sekitar sudut celah/jurang (left edge x=22, right edge x=58)
    for i, (cx, cy) in enumerate(
        [
            (22.0 + radius * 0.85, 42.0 - radius * 0.85),  # sudut luar kiri (diagonal)
            (22.0 + radius * 0.72, 42.0 - radius * 0.72),
            (22.0 + radius * 0.90, 42.0 - radius * 0.40),
            (22.0 + radius * 0.40, 42.0 - radius * 0.90),
            (22.0 + radius + 0.2, 42.0),
            (58.0 - radius * 0.85, 42.0 - radius * 0.85),  # sudut luar kanan (diagonal)
            (58.0 - radius * 0.72, 42.0 - radius * 0.72),
            (58.0 - radius * 0.90, 42.0 - radius * 0.40),
            (58.0 - radius * 0.40, 42.0 - radius * 0.90),
            (58.0 - radius - 0.2, 42.0),
        ]
    ):
        points.append(("gap", cx, cy, gap_combined, gap_sdf))

    assert len(points) == 30
    records = []
    sdf_errors = 0
    aabb_errors = 0

    for idx, (category, cx, cy, mask, sdf) in enumerate(points, start=1):
        gt = _circle_point_in_mask(mask, cx, cy, radius)
        sdf_val = sample_sdf(sdf, cx, cy)
        pred_sdf = sdf_val < radius
        pred_aabb = aabb_collides_mask(mask, cx, cy, radius, radius)

        err_sdf = int(pred_sdf != gt)
        err_aabb = int(pred_aabb != gt)
        sdf_errors += err_sdf
        aabb_errors += err_aabb
        records.append(
            {
                "id": idx,
                "category": category,
                "x": round(cx, 3),
                "y": round(cy, 3),
                "sdf_value": round(sdf_val, 3),
                "ground_truth": int(gt),
                "pred_sdf": int(pred_sdf),
                "pred_aabb": int(pred_aabb),
                "err_sdf": err_sdf,
                "err_aabb": err_aabb,
            }
        )

    csv_path = out_dir / "contact_eval.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    # Ringkasan visual sederhana untuk lampiran report.pdf
    pygame.init()
    pygame.font.init()
    surf = pygame.Surface((960, 420))
    surf.fill((22, 28, 42))
    font_h = pygame.font.SysFont("menlo,consolas,monospace", 24, bold=True)
    font_b = pygame.font.SysFont("menlo,consolas,monospace", 18)
    surf.blit(font_h.render("Perbandingan Keputusan Kontak SDF vs AABB (30 Titik)", True, (244, 247, 252)), (36, 28))
    surf.blit(
        font_b.render(
            f"Radius={radius:.2f} sel | Salah SDF: {sdf_errors}/30 | Salah AABB: {aabb_errors}/30",
            True,
            (255, 224, 92),
        ),
        (36, 70),
    )

    cats = ("flat", "slope", "gap")
    bar_base_y = 330
    bar_max_h = 180
    for i, cat in enumerate(cats):
        sub = [r for r in records if r["category"] == cat]
        e_sdf = sum(r["err_sdf"] for r in sub)
        e_aabb = sum(r["err_aabb"] for r in sub)
        x0 = 120 + i * 270
        h_sdf = int(bar_max_h * (e_sdf / 10.0))
        h_aabb = int(bar_max_h * (e_aabb / 10.0))
        pygame.draw.rect(surf, (78, 212, 148), (x0, bar_base_y - h_sdf, 70, max(4, h_sdf)))
        pygame.draw.rect(surf, (238, 98, 92), (x0 + 88, bar_base_y - h_aabb, 70, max(4, h_aabb)))
        surf.blit(font_b.render(f"SDF:{e_sdf}", True, (168, 244, 204)), (x0, bar_base_y - h_sdf - 28))
        surf.blit(font_b.render(f"AABB:{e_aabb}", True, (255, 174, 170)), (x0 + 84, bar_base_y - h_aabb - 28))
        surf.blit(font_b.render(cat.upper(), True, (220, 228, 240)), (x0 + 48, bar_base_y + 16))
    pygame.draw.line(surf, (130, 148, 176), (70, bar_base_y), (890, bar_base_y), 2)
    pygame.image.save(surf, str(out_dir / "contact_eval_summary.png"))
    pygame.quit()

    print("=== WBS 6.3 | Evaluasi Kontak SDF vs AABB (30 titik) ===")
    print(f"  SDF  kesalahan: {sdf_errors}/30 ({100.0 * (30 - sdf_errors) / 30:.1f}% akurasi)")
    print(f"  AABB kesalahan: {aabb_errors}/30 ({100.0 * (30 - aabb_errors) / 30:.1f}% akurasi)")
    print(f"[OK] Tersimpan di {out_dir}")


if __name__ == "__main__":
    main()
