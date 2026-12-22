"""P5 (WBS 5.4) | Perangkum log performa CSV per modul dan pembanding grid (block=8 vs 16)."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def summarize_csv(path: Path, min_active_cells: int = 0) -> dict[str, str | int | float]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)

    if not rows:
        raise ValueError(f"CSV kosong: {path}")

    active_rows = [r for r in rows if int(r["active_cells"]) >= min_active_cells]
    used = active_rows if active_rows else rows

    elapsed_s = float(rows[-1]["elapsed_s"]) - float(rows[0]["elapsed_s"])
    vision = np.array([float(r["vision_ms"]) for r in used], dtype=np.float64)
    sample = np.array([float(r["sample_ms"]) for r in used], dtype=np.float64)
    quant = np.array([float(r["quantize_ms"]) for r in used], dtype=np.float64)
    sdf = np.array([float(r["sdf_ms"]) for r in used], dtype=np.float64)
    phys = np.array([float(r["physics_ms"]) for r in used], dtype=np.float64)
    draw = np.array([float(r["draw_ms"]) for r in used], dtype=np.float64)
    total = np.array([float(r["total_ms"]) for r in used], dtype=np.float64)
    fps = np.array([float(r["fps"]) for r in used], dtype=np.float64)
    compute = sample + quant + sdf + phys + draw

    mean_total = float(np.mean(total))
    mean_compute = float(np.mean(compute))
    win_frames = sum(int(r.get("won", 0)) for r in rows)

    return {
        "file": path.name,
        "mode": rows[0]["mode"],
        "block": int(rows[0]["block_size"]),
        "palette": int(rows[0]["palette_size"]),
        "frames": len(rows),
        "used_frames": len(used),
        "duration_s": round(elapsed_s, 1),
        "vision_ms": round(float(np.mean(vision)), 2),
        "sample_ms": round(float(np.mean(sample)), 2),
        "quant_ms": round(float(np.mean(quant)), 2),
        "sdf_ms": round(float(np.mean(sdf)), 2),
        "phys_ms": round(float(np.mean(phys)), 2),
        "draw_ms": round(float(np.mean(draw)), 2),
        "compute_ms": round(mean_compute, 2),
        "compute_fps": round(1000.0 / max(1e-3, mean_compute), 1),
        "total_ms": round(mean_total, 2),
        "e2e_fps": round(1000.0 / max(1e-3, mean_total), 1),
        "peak_fps": round(float(np.percentile(fps, 95)), 1),
        "win_frames": win_frames,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Rangkum log CSV performa PixelShift (P5)")
    parser.add_argument(
        "csv_files",
        nargs="*",
        help="Daftar file CSV (default: semua results/perf_*.csv)",
    )
    parser.add_argument(
        "--min-active-cells",
        type=int,
        default=0,
        help="Filter hanya frame dengan active_cells >= N (mis. 50)",
    )
    args = parser.parse_args()

    if args.csv_files:
        paths = [Path(p) for p in args.csv_files]
    else:
        paths = sorted((ROOT / "results").glob("perf_*.csv"))

    if not paths:
        raise SystemExit("Tidak ada file perf_*.csv ditemukan.")

    summaries = [summarize_csv(p, min_active_cells=args.min_active_cells) for p in paths]

    header = (
        "| File | Mode | Blk | Pal | Dur (s) | Frames | Vision | Sample | Quant | SDF | Phys | Draw | "
        "Compute FPS | E2E FPS | P95 FPS | Win |"
    )
    sep = "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    print(header)
    print(sep)
    for s in summaries:
        print(
            f"| `{s['file']}` | {s['mode']} | {s['block']} | {s['palette']} | {s['duration_s']:.1f} | "
            f"{s['used_frames']}/{s['frames']} | {s['vision_ms']:.2f} | {s['sample_ms']:.2f} | "
            f"{s['quant_ms']:.2f} | {s['sdf_ms']:.2f} | {s['phys_ms']:.2f} | {s['draw_ms']:.2f} | "
            f"**{s['compute_fps']:.1f}** | **{s['e2e_fps']:.1f}** | {s['peak_fps']:.1f} | {s['win_frames']} |"
        )


if __name__ == "__main__":
    main()
