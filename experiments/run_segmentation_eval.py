"""WBS 6.1 | Evaluasi segmentasi (IoU cahaya terang vs redup) dan FPS.

Mendukung dua mode:
1. --synthetic : validasi otomatis dengan 5 frame terang + 5 frame redup sintetis.
2. --npz FILE  : evaluasi pada rekaman nyata yang berisi `bg`, `frames`, `gt_masks`, dan `labels`.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from mock_data import DEFAULT_BG_RGB, create_mock_scene
from vision import BackgroundSegmenter, compute_iou


def make_synthetic_lighting_set() -> tuple[dict[str, np.ndarray], dict[str, list[tuple[np.ndarray, np.ndarray]]]]:
    rng = np.random.default_rng(123)
    bgs: dict[str, np.ndarray] = {}
    sets: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}

    for cond, gain, noise_std in (("bright", 1.15, 4.0), ("dim", 0.52, 6.0)):
        bg = np.clip(DEFAULT_BG_RGB.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        bg_frame = np.empty((480, 640, 3), dtype=np.uint8)
        bg_frame[:, :] = bg
        bgs[cond] = bg_frame

        items = []
        for i in range(5):
            base_f, gt_m = create_mock_scene(bridge_offset_x=(i - 2) * 16, include_bridge=True)
            lit = np.clip(base_f.astype(np.float32) * gain + rng.normal(0.0, noise_std, base_f.shape), 0, 255).astype(
                np.uint8
            )
            items.append((lit, gt_m))
        sets[cond] = items
    return bgs, sets


def main() -> None:
    parser = argparse.ArgumentParser(description="WBS 6.1 Segmentation IoU Evaluation")
    parser.add_argument("--npz", type=str, default=None, help="File .npz berlabel (bg, frames, gt_masks, labels)")
    parser.add_argument("--threshold", type=float, default=32.0)
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "results" / "segmentation_eval"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str | float | int]] = []

    if args.npz:
        data = np.load(args.npz)
        bg = np.asarray(data["bg"], dtype=np.uint8)
        frames = np.asarray(data["frames"], dtype=np.uint8)
        gt_masks = np.asarray(data["gt_masks"], dtype=bool)
        labels = [str(x) for x in data["labels"]] if "labels" in data else ["real"] * len(frames)

        seg = BackgroundSegmenter(color_threshold=args.threshold)
        seg.capture_background(bg)
        for i in range(len(frames)):
            t0 = time.perf_counter()
            pred = seg.process(frames[i], stabilize=False)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            score = compute_iou(pred, gt_masks[i])
            rows.append(
                {
                    "condition": labels[i],
                    "frame_idx": i,
                    "iou": round(score, 4),
                    "time_ms": round(dt_ms, 3),
                    "est_fps": round(1000.0 / max(1e-3, dt_ms), 1),
                    "data_source": Path(args.npz).name,
                }
            )
    else:
        bgs, sets = make_synthetic_lighting_set()
        for cond, items in sets.items():
            seg = BackgroundSegmenter(color_threshold=args.threshold)
            seg.capture_background(bgs[cond])
            for i, (f, gt) in enumerate(items):
                t0 = time.perf_counter()
                pred = seg.process(f, stabilize=False)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                score = compute_iou(pred, gt)
                rows.append(
                    {
                        "condition": cond,
                        "frame_idx": i,
                        "iou": round(score, 4),
                        "time_ms": round(dt_ms, 3),
                        "est_fps": round(1000.0 / max(1e-3, dt_ms), 1),
                        "data_source": "synthetic",
                    }
                )

    csv_path = out_dir / "segmentation_eval.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("=== WBS 6.1 | Evaluasi Segmentasi (IoU) ===")
    for cond in sorted({str(r["condition"]) for r in rows}):
        sub = [r for r in rows if r["condition"] == cond]
        mean_iou = float(np.mean([float(r["iou"]) for r in sub]))
        mean_ms = float(np.mean([float(r["time_ms"]) for r in sub]))
        print(f"  [{cond:6s}] n={len(sub)} | mean_IoU={mean_iou:.4f} | avg_seg={mean_ms:.2f}ms")
    print(f"[OK] Tersimpan di {csv_path}")


if __name__ == "__main__":
    main()
