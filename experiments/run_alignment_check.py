"""WBS 5.2 | Uji keselarasan visual vs pijakan SDF untuk 3 posisi benda."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np

from config import BLOCK, DEFAULT_PALETTE_SIZE, SCREEN_HEIGHT, SCREEN_WIDTH, grid_dims
from game import PlayerPhysics, compute_sdf, make_arena_layout, merge_masks
from mock_data import scene
from rendering import PixelShiftRenderer, downsample_to_grid, quantize_colors


def main() -> None:
    out_dir = ROOT / "results" / "alignment"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, cols = grid_dims(BLOCK)
    layout = make_arena_layout(rows, cols)
    terrain = layout.build_terrain_mask()
    physics = PlayerPhysics(layout)
    renderer = PixelShiftRenderer(SCREEN_WIDTH, SCREEN_HEIGHT, headless=True)

    cases = [
        ("left_block", 28.0),
        ("center_block", 40.0),
        ("right_block", 52.0),
    ]
    print("=== WBS 5.2 | Uji Keselarasan Visual vs Batas Pijakan SDF ===")
    try:
        for idx, (variant, drop_x) in enumerate(cases, start=1):
            frame, mask = scene(variant)
            pframe, pmask = downsample_to_grid(frame, mask, block_size=BLOCK)
            qframe = quantize_colors(pframe, pmask, num_colors=DEFAULT_PALETTE_SIZE)
            combined = merge_masks(pmask, terrain)
            sdf = compute_sdf(combined)

            player = physics.spawn_player()
            player.x = drop_x
            player.y = 20.0
            for _ in range(180):
                physics.step(player, sdf, 1.0 / 60.0, 0.0, False)

            col_i = int(np.clip(round(player.x), 0, cols - 1))
            ys = np.nonzero(pmask[:, col_i])[0]
            assert len(ys) > 0, f"Tidak ada piksel objek pada kolom {col_i} untuk {variant}"
            visual_top_y = float(ys[0])
            physics_foot_y = player.y + player.radius
            err_cells = abs(physics_foot_y - visual_top_y)

            stats = {
                "mode": f"align-{variant}",
                "block_size": BLOCK,
                "palette_size": DEFAULT_PALETTE_SIZE,
                "fps": 60.0,
            }
            renderer.render(
                qframe,
                pmask,
                terrain,
                player,
                layout,
                stats=stats,
                show_debug=True,
                status_text=f"Uji {idx}/3: {variant} | selisih={err_cells:.3f} sel",
                tick_s=idx * 0.5,
                flip=False,
            )
            shot = renderer.save_screenshot(out_dir / f"alignment_{idx}_{variant}.png")
            status = "LULUS" if err_cells <= 1.0 else "GAGAL"
            print(
                f"[{status}] {variant:12s} | visual_top={visual_top_y:.2f} | "
                f"foot_y={physics_foot_y:.2f} | error={err_cells:.3f} sel | saved={shot.name}"
            )
            assert err_cells <= 1.0, f"Selisih keselarasan > 1 sel pada {variant}: {err_cells:.3f}"
    finally:
        renderer.close()


if __name__ == "__main__":
    main()
