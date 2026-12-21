"""WBS 6.2 | Evaluasi visual: ukuran blok (4, 8, 16) dan palet (8, 16, 32).

Menggunakan satu rekaman `.npz` yang sama untuk setiap konfigurasi agar
perbandingan keterbacaan tepi dan waktu render rata-rata per frame adil.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pygame

from config import SCREEN_HEIGHT, SCREEN_WIDTH, grid_dims
from game import PlayerPhysics, make_arena_layout
from mock_data import generate_demo_recording, scene
from rendering import PixelShiftRenderer, downsample_to_grid, quantize_colors


def save_strip(panels: list[tuple[str, pygame.Surface]], out_path: Path) -> None:
    """Gabungkan beberapa panel hasil render secara berdampingan dengan label."""
    if not panels:
        return
    tile_w, tile_h = 640, 480
    header_h = 44
    strip = pygame.Surface((tile_w * len(panels), tile_h + header_h))
    strip.fill((16, 22, 34))
    font = pygame.font.SysFont("menlo,consolas,monospace", 20, bold=True)
    for i, (label, surf) in enumerate(panels):
        scaled = pygame.transform.scale(surf, (tile_w, tile_h))
        strip.blit(scaled, (i * tile_w, header_h))
        txt = font.render(label, True, (244, 247, 252))
        strip.blit(txt, (i * tile_w + 16, 10))
        if i > 0:
            pygame.draw.line(strip, (96, 118, 152), (i * tile_w, 0), (i * tile_w, tile_h + header_h), 2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pygame.image.save(strip, str(out_path))


def benchmark_config(
    renderer: PixelShiftRenderer,
    frames: np.ndarray,
    masks: np.ndarray,
    block_size: int,
    palette_size: int,
    method: str,
    sample_idx: int,
) -> tuple[dict[str, float | int | str], pygame.Surface]:
    rows, cols = grid_dims(block_size)
    layout = make_arena_layout(rows, cols)
    terrain = layout.build_terrain_mask()
    physics = PlayerPhysics(layout)
    player = physics.spawn_player()

    sample_times: list[float] = []
    quant_times: list[float] = []
    draw_times: list[float] = []
    active_counts: list[int] = []
    unique_color_counts: list[int] = []
    captured: pygame.Surface | None = None

    for i in range(len(frames)):
        f, m = frames[i], masks[i]
        t0 = time.perf_counter()
        pf, pm = downsample_to_grid(f, m, block_size=block_size)
        t1 = time.perf_counter()
        qf = quantize_colors(pf, pm, num_colors=palette_size, method=method)
        t2 = time.perf_counter()
        est_fps = 1000.0 / max(1e-3, (float(np.mean(sample_times)) + float(np.mean(quant_times)) + float(np.mean(draw_times)))) if sample_times else 60.0
        draw_ms = renderer.render(
            qf,
            pm,
            terrain,
            player,
            layout,
            stats={
                "mode": "eval",
                "block_size": block_size,
                "palette_size": palette_size,
                "fps": est_fps,
            },
            show_debug=False,
            status_text=f"blok={block_size}px | palet={palette_size}",
            tick_s=0.0,
            flip=False,
        )
        sample_times.append((t1 - t0) * 1000.0)
        quant_times.append((t2 - t1) * 1000.0)
        draw_times.append(draw_ms)
        active_counts.append(int(pm.sum()))
        if pm.any():
            unique_color_counts.append(int(len(np.unique(qf[pm], axis=0))))
        if i == sample_idx:
            captured = renderer.screen.copy()

    if captured is None:
        captured = renderer.screen.copy()

    avg_s = float(np.mean(sample_times))
    avg_q = float(np.mean(quant_times))
    avg_d = float(np.mean(draw_times))
    row = {
        "block_size": block_size,
        "palette_size": palette_size,
        "method": method,
        "frames": int(len(frames)),
        "avg_sample_ms": round(avg_s, 4),
        "avg_quantize_ms": round(avg_q, 4),
        "avg_draw_ms": round(avg_d, 4),
        "avg_total_render_ms": round(avg_s + avg_q + avg_d, 4),
        "avg_active_cells": round(float(np.mean(active_counts)), 1),
        "avg_unique_colors": round(float(np.mean(unique_color_counts)), 1) if unique_color_counts else 0.0,
    }
    return row, captured


def main() -> None:
    parser = argparse.ArgumentParser(description="WBS 6.2 Visual Quality & Timing Evaluation")
    parser.add_argument("--input", type=str, default=None, help="File rekaman .npz bersama")
    parser.add_argument("--method", choices=("median_cut", "uniform", "kmeans"), default="median_cut")
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "results" / "visual_eval"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.input:
        data = np.load(args.input)
        frames = np.asarray(data["frames"], dtype=np.uint8)
        masks = np.asarray(data["masks"], dtype=bool)
        source_label = Path(args.input).name
    else:
        rec_path = out_dir / "shared_demo_recording.npz"
        frames, masks = generate_demo_recording(num_frames=60)
        np.savez_compressed(rec_path, frames=frames, masks=masks)
        source_label = rec_path.name

    sample_idx = min(len(frames) - 1, len(frames) // 2)
    renderer = PixelShiftRenderer(SCREEN_WIDTH, SCREEN_HEIGHT, headless=True)
    rows_out: list[dict[str, float | int | str]] = []
    block_panels: list[tuple[str, pygame.Surface]] = []
    palette_panels: list[tuple[str, pygame.Surface]] = []

    print(f"=== WBS 6.2 | Evaluasi Visual (rekaman: {source_label}, {len(frames)} frame) ===")
    try:
        # 1. Variasi ukuran blok (4, 8, 16) dengan palet tetap 16 warna.
        for b in (4, 8, 16):
            row, surf = benchmark_config(renderer, frames, masks, b, 16, args.method, sample_idx)
            row["experiment"] = "block_sweep"
            rows_out.append(row)
            pygame.image.save(surf, str(out_dir / f"block_{b}_pal_16.png"))
            block_panels.append((f"Blok {b}px | Palet 16 ({row['avg_total_render_ms']:.2f} ms)", surf))
            print(
                f"  [blok={b:2d}, palet=16] sample={row['avg_sample_ms']:.2f}ms | "
                f"quant={row['avg_quantize_ms']:.2f}ms | draw={row['avg_draw_ms']:.2f}ms | "
                f"total={row['avg_total_render_ms']:.2f}ms"
            )

        # 2. Variasi palet (8, 16, 32) dengan blok tetap 8 px.
        # Simpan juga strip dari adegan gradasi kaya agar perbedaan palet sangat jelas terlihat.
        rich_f, rich_m = scene("palette_rich")
        rich_frames = np.repeat(rich_f[None, ...], 5, axis=0)
        rich_masks = np.repeat(rich_m[None, ...], 5, axis=0)
        rich_panels: list[tuple[str, pygame.Surface]] = []

        for p in (8, 16, 32):
            row, surf = benchmark_config(renderer, frames, masks, 8, p, args.method, sample_idx)
            row["experiment"] = "palette_sweep"
            rows_out.append(row)
            pygame.image.save(surf, str(out_dir / f"block_8_pal_{p}.png"))
            palette_panels.append((f"Blok 8px | Palet {p} ({row['avg_total_render_ms']:.2f} ms)", surf))
            print(
                f"  [blok= 8, palet={p:2d}] sample={row['avg_sample_ms']:.2f}ms | "
                f"quant={row['avg_quantize_ms']:.2f}ms | draw={row['avg_draw_ms']:.2f}ms | "
                f"total={row['avg_total_render_ms']:.2f}ms"
            )

            _, rsurf = benchmark_config(renderer, rich_frames, rich_masks, 8, p, args.method, 0)
            rich_panels.append((f"Gradasi | Blok 8px | Palet {p}", rsurf))

        save_strip(block_panels, out_dir / "compare_blocks_4_8_16.png")
        save_strip(palette_panels, out_dir / "compare_palettes_8_16_32.png")
        save_strip(rich_panels, out_dir / "compare_palettes_gradient.png")
    finally:
        renderer.close()

    csv_path = out_dir / "visual_eval.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys()))
        writer.writeheader()
        writer.writerows(rows_out)
    print(f"[OK] CSV & gambar pembanding tersimpan di {out_dir}")


if __name__ == "__main__":
    main()
