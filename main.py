"""WBS 5.1, 5.3, 5.4 | Aplikasi utama PixelShift.

Menghubungkan modul vision (P1), rendering (P2), serta arena/SDF/fisika (P3 & P4)
melalui satu antarmuka frame source yang identik untuk mode kamera, mock, dan replay.
"""
from __future__ import annotations

import argparse
from collections import deque
import csv
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pygame

from config import (
    BLOCK,
    DEFAULT_COVERAGE_THRESHOLD,
    DEFAULT_PALETTE_SIZE,
    DEFAULT_QUANTIZE_METHOD,
    SCREEN_HEIGHT,
    SCREEN_WIDTH,
    VALID_BLOCK_SIZES,
    VALID_PALETTE_SIZES,
    grid_dims,
)
from game import PlayerPhysics, compute_sdf, make_arena_layout, merge_masks
from rendering import PixelShiftRenderer, downsample_to_grid, quantize_colors
from vision import BaseFrameSource, CameraSource, MockSource, ReplaySource


def build_source(args: argparse.Namespace) -> BaseFrameSource:
    if args.mode == "camera":
        return CameraSource(index=args.camera_index, mirror=not args.no_mirror)
    if args.mode == "mock":
        return MockSource(initial_variant=args.mock_variant)
    if args.mode == "replay":
        if not args.input:
            raise SystemExit("Mode replay memerlukan --input <file.npz>.")
        return ReplaySource(args.input, loop=not args.no_loop)
    raise ValueError(f"Mode tidak dikenal: {args.mode}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PixelShift — Interactive Webcam Platformer")
    parser.add_argument("--mode", choices=("camera", "mock", "replay"), default="mock")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--no-mirror", action="store_true", help="Matikan flip horizontal kamera")
    parser.add_argument("--mock-variant", default="bridge", help="Varian awal mode mock")
    parser.add_argument("--input", type=str, default=None, help="File .npz untuk mode replay")
    parser.add_argument("--no-loop", action="store_true", help="Hentikan replay di frame terakhir")
    parser.add_argument("--block-size", type=int, choices=VALID_BLOCK_SIZES, default=BLOCK)
    parser.add_argument("--palette-size", type=int, choices=VALID_PALETTE_SIZES, default=DEFAULT_PALETTE_SIZE)
    parser.add_argument(
        "--quantize-method",
        choices=("median_cut", "uniform", "kmeans"),
        default=DEFAULT_QUANTIZE_METHOD,
    )
    parser.add_argument("--coverage", type=float, default=DEFAULT_COVERAGE_THRESHOLD)
    parser.add_argument("--debug", action="store_true", help="Aktifkan overlay grid dan SDF sejak awal")
    parser.add_argument("--record", type=str, default=None, help="Simpan frame & mask ke file .npz")
    parser.add_argument(
        "--max-record-frames",
        type=int,
        default=180,
        help="Batas frame terakhir yang disimpan agar file .npz ringan dan cepat ditulis (0 = tanpa batas)",
    )
    parser.add_argument("--log-csv", type=str, default=None, help="Catat metrik waktu per frame ke CSV")
    parser.add_argument("--benchmark-seconds", type=float, default=0.0, help="Berhenti otomatis setelah N detik")
    parser.add_argument("--max-frames", type=int, default=0, help="Berhenti otomatis setelah N frame")
    parser.add_argument("--headless", action="store_true", help="Jalankan tanpa membuka jendela GUI")
    parser.add_argument("--screenshot-dir", type=str, default="results/screenshots")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.headless:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

    block_size = args.block_size
    palette_size = args.palette_size
    show_debug = args.debug
    show_pip = args.mode == "camera"
    freeze_terrain = False
    frozen_frame: np.ndarray | None = None
    frozen_mask: np.ndarray | None = None
    last_frame: np.ndarray | None = None
    last_mask: np.ndarray | None = None

    rows, cols = grid_dims(block_size)
    layout = make_arena_layout(rows, cols)
    terrain_mask = layout.build_terrain_mask()
    physics = PlayerPhysics(layout)
    player = physics.spawn_player()

    source = build_source(args)
    renderer = PixelShiftRenderer(SCREEN_WIDTH, SCREEN_HEIGHT, headless=args.headless)
    clock = pygame.time.Clock()

    csv_file = None
    csv_writer = None
    if args.log_csv:
        csv_path = Path(args.log_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        csv_file = csv_path.open("w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(
            [
                "frame_idx",
                "elapsed_s",
                "mode",
                "block_size",
                "palette_size",
                "quantize_method",
                "vision_ms",
                "sample_ms",
                "quantize_ms",
                "sdf_ms",
                "physics_ms",
                "draw_ms",
                "total_ms",
                "fps",
                "active_cells",
                "grounded",
                "won",
            ]
        )

    rec_frames: deque[np.ndarray] = deque(maxlen=args.max_record_frames if args.max_record_frames > 0 else None)
    rec_masks: deque[np.ndarray] = deque(maxlen=args.max_record_frames if args.max_record_frames > 0 else None)
    shot_dir = Path(args.screenshot_dir)

    start_time = time.perf_counter()
    last_time = start_time
    frame_idx = 0
    fps_smooth = 0.0
    total_ms_samples: list[float] = []
    running = True

    def rebuild_grid(new_block: int) -> None:
        nonlocal block_size, rows, cols, layout, terrain_mask
        old_rx = player.x / layout.cols
        old_ry = player.y / layout.rows
        block_size = new_block
        rows, cols = grid_dims(block_size)
        layout = make_arena_layout(rows, cols)
        terrain_mask = layout.build_terrain_mask()
        physics.update_layout(layout)
        player.x = old_rx * layout.cols
        player.y = old_ry * layout.rows
        player.radius = layout.player_radius

    try:
        while running:
            now = time.perf_counter()
            dt = now - last_time
            last_time = now
            elapsed = now - start_time

            jump_pressed = False
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_ESCAPE, pygame.K_q):
                        running = False
                    elif event.key == pygame.K_SPACE:
                        jump_pressed = True
                    elif event.key == pygame.K_k:
                        freeze_terrain = False
                        frozen_frame = None
                        frozen_mask = None
                        if isinstance(source, CameraSource):
                            instant = bool(event.mod & pygame.KMOD_SHIFT)
                            source.calibrate(delay_s=0.0 if instant else 3.0)
                        else:
                            source.calibrate()
                    elif event.key == pygame.K_f:
                        if not freeze_terrain and last_frame is not None and last_mask is not None:
                            freeze_terrain = True
                            frozen_frame = last_frame.copy()
                            frozen_mask = last_mask.copy()
                            source.status_message = "FREEZE AKTIF — lepas benda & main! (F: live)"
                        elif freeze_terrain:
                            freeze_terrain = False
                            frozen_frame = None
                            frozen_mask = None
                            source.status_message = "Kembali ke mode LIVE kamera."
                    elif event.key == pygame.K_RETURN and source.error_message:
                        source.retry()
                    elif event.key == pygame.K_r:
                        physics.reset_player(player, keep_respawn_count=False)
                    elif event.key == pygame.K_g:
                        show_debug = not show_debug
                    elif event.key == pygame.K_v:
                        show_pip = not show_pip
                    elif event.key == pygame.K_MINUS and isinstance(source, CameraSource):
                        source.adjust_threshold(-5.0)
                    elif event.key == pygame.K_EQUALS and isinstance(source, CameraSource):
                        source.adjust_threshold(5.0)
                    elif event.key == pygame.K_b:
                        nxt = VALID_BLOCK_SIZES[(VALID_BLOCK_SIZES.index(block_size) + 1) % len(VALID_BLOCK_SIZES)]
                        rebuild_grid(nxt)
                    elif event.key == pygame.K_p:
                        nxt = VALID_PALETTE_SIZES[(VALID_PALETTE_SIZES.index(palette_size) + 1) % len(VALID_PALETTE_SIZES)]
                        palette_size = nxt
                    elif event.key == pygame.K_c:
                        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                        out_path = renderer.save_screenshot(shot_dir / f"pixelshift_{stamp}.png")
                        source.status_message = f"Tersimpan: {out_path.name}"
                    elif isinstance(source, MockSource):
                        if event.key == pygame.K_1:
                            source.set_variant("bridge")
                        elif event.key == pygame.K_2:
                            source.set_variant("empty")
                        elif event.key == pygame.K_3:
                            source.set_variant("flat")
                        elif event.key == pygame.K_4:
                            source.set_variant("slope")
                        elif event.key == pygame.K_5:
                            source.set_variant("palette_rich")
                        elif event.key == pygame.K_LEFTBRACKET:
                            source.shift_bridge(-16)
                        elif event.key == pygame.K_RIGHTBRACKET:
                            source.shift_bridge(16)

            keys = pygame.key.get_pressed()
            move_input = 0.0
            if keys[pygame.K_a] or keys[pygame.K_LEFT]:
                move_input -= 1.0
            if keys[pygame.K_d] or keys[pygame.K_RIGHT]:
                move_input += 1.0

            # --- P1: Vision (atau gunakan snapshot beku jika mode Freeze aktif) ---
            t_v0 = time.perf_counter()
            if freeze_terrain and frozen_frame is not None and frozen_mask is not None:
                frame = frozen_frame
                mask = frozen_mask
            else:
                frame, mask = source.read()
                last_frame = frame
                last_mask = mask
            vision_ms = (time.perf_counter() - t_v0) * 1000.0
            if args.record:
                rec_frames.append(frame.copy())
                rec_masks.append(mask.copy())

            # --- P2: Grid sampling & warna rata-rata objek saja ---
            t_s0 = time.perf_counter()
            pixel_frame, pixel_mask = downsample_to_grid(
                frame, mask, block_size=block_size, min_coverage=args.coverage
            )
            sample_ms = (time.perf_counter() - t_s0) * 1000.0

            # --- P2: Kuantisasi palet ---
            t_q0 = time.perf_counter()
            quant_frame = quantize_colors(
                pixel_frame, pixel_mask, num_colors=palette_size, method=args.quantize_method
            )
            quantize_ms = (time.perf_counter() - t_q0) * 1000.0

            # --- Gabungan grid tunggal untuk B & C ---
            combined_mask = merge_masks(pixel_mask, terrain_mask)

            # --- P3: SDF ---
            t_d0 = time.perf_counter()
            sdf = compute_sdf(combined_mask)
            sdf_ms = (time.perf_counter() - t_d0) * 1000.0

            # --- P3 & P4: Fisika ---
            t_p0 = time.perf_counter()
            physics.step(player, sdf, dt if not args.headless else 1.0 / 60.0, move_input, jump_pressed)
            physics_ms = (time.perf_counter() - t_p0) * 1000.0

            # --- P2: Render ---
            pipeline_ms = vision_ms + sample_ms + quantize_ms + sdf_ms + physics_ms
            inst_fps = 1000.0 / max(1e-3, pipeline_ms)
            fps_smooth = inst_fps if fps_smooth == 0.0 else (0.9 * fps_smooth + 0.1 * inst_fps)
            stats = {
                "mode": source.mode_name,
                "block_size": block_size,
                "palette_size": palette_size,
                "vision_ms": vision_ms,
                "sample_ms": sample_ms,
                "quantize_ms": quantize_ms,
                "sdf_ms": sdf_ms,
                "physics_ms": physics_ms,
                "draw_ms": 0.0,
                "fps": fps_smooth,
            }
            draw_ms = renderer.render(
                quant_frame,
                pixel_mask,
                terrain_mask,
                player,
                layout,
                stats=stats,
                show_debug=show_debug,
                status_text=source.status_message,
                error_text=source.error_message,
                tick_s=elapsed,
                flip=not args.headless,
                camera_frame=frame if source.mode_name == "camera" else None,
                show_full_preview=(source.mode_name == "camera" and not source.is_calibrated),
                show_pip_preview=(show_pip and source.mode_name == "camera" and source.is_calibrated),
            )
            stats["draw_ms"] = draw_ms
            total_ms = pipeline_ms + draw_ms
            real_fps = 1000.0 / max(1e-3, total_ms)
            total_ms_samples.append(total_ms)

            if csv_writer is not None:
                csv_writer.writerow(
                    [
                        frame_idx,
                        f"{elapsed:.4f}",
                        source.mode_name,
                        block_size,
                        palette_size,
                        args.quantize_method,
                        f"{vision_ms:.4f}",
                        f"{sample_ms:.4f}",
                        f"{quantize_ms:.4f}",
                        f"{sdf_ms:.4f}",
                        f"{physics_ms:.4f}",
                        f"{draw_ms:.4f}",
                        f"{total_ms:.4f}",
                        f"{real_fps:.2f}",
                        int(pixel_mask.sum()),
                        int(player.grounded),
                        int(player.won),
                    ]
                )

            frame_idx += 1
            if not args.headless:
                clock.tick(60)

            if isinstance(source, ReplaySource) and source.finished:
                running = False
            if args.benchmark_seconds > 0 and elapsed >= args.benchmark_seconds:
                running = False
            if args.max_frames > 0 and frame_idx >= args.max_frames:
                running = False
    finally:
        if csv_file is not None:
            csv_file.close()
        if args.record and rec_frames:
            rec_path = Path(args.record)
            rec_path.parent.mkdir(parents=True, exist_ok=True)
            print(f"[INFO] Menyimpan rekaman ({len(rec_frames)} frame) ke {rec_path}...")
            np.savez_compressed(
                rec_path,
                frames=np.stack(list(rec_frames), axis=0),
                masks=np.stack(list(rec_masks), axis=0),
            )
            print(f"[OK] Rekaman disimpan: {rec_path} ({len(rec_frames)} frame)")
        source.close()
        renderer.close()

    if total_ms_samples:
        avg_ms = float(np.mean(total_ms_samples))
        print(
            f"[OK] Selesai {frame_idx} frame | mode={args.mode} | block={block_size} | "
            f"palette={palette_size} | avg_total={avg_ms:.2f}ms | est_fps={1000.0 / max(1e-3, avg_ms):.1f}"
        )


if __name__ == "__main__":
    main()
