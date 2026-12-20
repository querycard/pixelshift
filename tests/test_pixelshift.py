"""Suite pengujian otomatis PixelShift (P1, P2, P3, P4)."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np

from config import BLOCK, GRID_COLS, GRID_ROWS, HEIGHT, WIDTH
from game import PlayerPhysics, compute_sdf, make_arena_layout, merge_masks, sample_sdf
from mock_data import DEFAULT_BG_RGB, create_mock_scene, scene
from rendering import PixelShiftRenderer, downsample_to_grid, quantize_colors
from vision import BackgroundSegmenter, compute_iou


class TestPixelShift(unittest.TestCase):
    def test_config_and_mock_contract(self) -> None:
        self.assertEqual((HEIGHT, WIDTH, BLOCK), (480, 640, 8))
        self.assertEqual((GRID_ROWS, GRID_COLS), (60, 80))
        frame, mask = create_mock_scene()
        self.assertEqual(frame.shape, (480, 640, 3))
        self.assertEqual(frame.dtype, np.uint8)
        self.assertEqual(mask.shape, (480, 640))
        self.assertEqual(mask.dtype, bool)

    def test_p1_segmentation_and_stabilization(self) -> None:
        bg = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)
        bg[:, :] = DEFAULT_BG_RGB
        frame, gt = create_mock_scene()

        seg = BackgroundSegmenter(color_threshold=32.0, temporal_window=3, activate_votes=2, release_votes=2)
        seg.capture_background(bg)
        pred = seg.process(frame, stabilize=True)
        self.assertGreater(compute_iou(pred, gt), 0.90)

        # Saat benda diangkat (kembali ke latar), mask harus hilang setelah stabilisasi.
        for _ in range(3):
            after = seg.process(bg, stabilize=True)
        self.assertFalse(after.any())

    def test_p2_background_does_not_leak_into_block_average(self) -> None:
        frame = np.zeros((16, 16, 3), dtype=np.uint8)
        frame[:, :] = (0, 0, 255)  # latar biru pekat
        mask = np.zeros((16, 16), dtype=bool)
        # Isi tepat 32 piksel (50% dari blok 8x8) dengan merah murni (255, 0, 0).
        frame[0:4, 0:8] = (255, 0, 0)
        mask[0:4, 0:8] = True

        pf, pm = downsample_to_grid(frame, mask, block_size=8, min_coverage=0.5)
        self.assertTrue(pm[0, 0])
        self.assertFalse(pm[0, 1])
        self.assertEqual(tuple(int(c) for c in pf[0, 0]), (255, 0, 0))

    def test_p2_palette_quantization_limits_colors(self) -> None:
        frame, mask = scene("palette_rich")
        pf, pm = downsample_to_grid(frame, mask, block_size=8)
        for k in (8, 16, 32):
            qf = quantize_colors(pf, pm, num_colors=k, method="median_cut")
            unique = np.unique(qf[pm], axis=0)
            self.assertLessEqual(len(unique), k)
            self.assertEqual(qf[~pm].sum(), 0)

    def test_p3_sdf_signs_and_empty_mask(self) -> None:
        empty = np.zeros((60, 80), dtype=bool)
        sdf_empty = compute_sdf(empty)
        self.assertTrue(np.all(sdf_empty > 0))

        solid = np.zeros((60, 80), dtype=bool)
        solid[42:, :] = True
        sdf = compute_sdf(solid)
        self.assertGreater(sample_sdf(sdf, 40.0, 30.0), 0.0)
        self.assertLess(sample_sdf(sdf, 40.0, 50.0), 0.0)

    def test_p3_rest_on_flat_5_seconds_and_drop_when_removed(self) -> None:
        layout = make_arena_layout(60, 80)
        terrain = layout.build_terrain_mask()
        physics = PlayerPhysics(layout)

        flat_f, flat_m = scene("flat")
        _, flat_pm = downsample_to_grid(flat_f, flat_m, block_size=8)
        sdf_flat = compute_sdf(merge_masks(flat_pm, terrain))

        player = physics.spawn_player()
        player.x = 40.0
        player.y = 35.0
        for _ in range(90):
            physics.step(player, sdf_flat, 1.0 / 60.0, 0.0, False)
        self.assertTrue(player.grounded)
        y_start = player.y
        # Diam 5 detik (300 frame @ 60 Hz) tanpa tenggelam.
        for _ in range(300):
            physics.step(player, sdf_flat, 1.0 / 60.0, 0.0, False)
        self.assertTrue(player.grounded)
        self.assertLess(abs(player.y - y_start), 0.2)

        # Angkat balok -> jurang kosong -> karakter harus langsung jatuh & respawn.
        sdf_empty = compute_sdf(terrain)
        respawn_before = player.respawn_count
        for _ in range(180):
            physics.step(player, sdf_empty, 1.0 / 60.0, 0.0, False)
        self.assertGreater(player.respawn_count, respawn_before)

    def test_p4_no_double_jump_and_bridge_reach_portal(self) -> None:
        layout = make_arena_layout(60, 80)
        terrain = layout.build_terrain_mask()
        physics = PlayerPhysics(layout)

        # Uji 1: tidak boleh double jump saat di udara.
        sdf_empty = compute_sdf(terrain)
        player = physics.spawn_player()
        for _ in range(60):
            physics.step(player, sdf_empty, 1.0 / 60.0, 0.0, False)
        self.assertTrue(player.grounded)
        physics.step(player, sdf_empty, 1.0 / 60.0, 0.0, True)
        self.assertFalse(player.grounded)
        vy_after_jump = player.vy
        physics.step(player, sdf_empty, 1.0 / 60.0, 0.0, True)
        self.assertGreater(player.vy, vy_after_jump)  # gravitasi tetap menarik turun

        # Uji 2: jurang kosong tidak bisa diseberangi tanpa benda.
        player_gap = physics.spawn_player()
        for _ in range(240):
            physics.step(player_gap, sdf_empty, 1.0 / 60.0, 1.0, player_gap.grounded)
        self.assertFalse(player_gap.won)
        self.assertGreater(player_gap.respawn_count, 0)

        # Uji 3: dengan jembatan datar (1 benda), karakter bisa berjalan/melompat mencapai portal.
        flat_f, flat_m = scene("flat")
        _, flat_pm = downsample_to_grid(flat_f, flat_m, block_size=8)
        sdf_bridge = compute_sdf(merge_masks(flat_pm, terrain))
        player_win = physics.spawn_player()
        for _ in range(360):
            physics.step(player_win, sdf_bridge, 1.0 / 60.0, 1.0, player_win.grounded)
            if player_win.won:
                break
        self.assertTrue(player_win.won)

    def test_p2_headless_render_smoke(self) -> None:
        layout = make_arena_layout(60, 80)
        terrain = layout.build_terrain_mask()
        physics = PlayerPhysics(layout)
        player = physics.spawn_player()
        frame, mask = create_mock_scene()
        pf, pm = downsample_to_grid(frame, mask, block_size=8)
        qf = quantize_colors(pf, pm, num_colors=16)

        renderer = PixelShiftRenderer(headless=True)
        try:
            draw_ms = renderer.render(qf, pm, terrain, player, layout, show_debug=True, flip=False)
            self.assertGreaterEqual(draw_ms, 0.0)
        finally:
            renderer.close()


if __name__ == "__main__":
    unittest.main()
