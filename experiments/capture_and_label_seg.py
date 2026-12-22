"""WBS 6.1 | Alat bantu capture & pelabelan manual 5 frame terang + 5 frame redup.

Alur kerja:
1. Untuk tiap kondisi cahaya (`bright`, lalu `dim`):
   - Kosongkan meja, tekan `B` untuk mengambil latar kosong (rata-rata 6 frame).
   - Susun buku/botol di 5 posisi berbeda, tekan `SPACE` setiap kali ingin menyimpan frame.
2. Setelah 10 frame terkumpul, jendela pelabelan poligon terbuka:
   - Klik kiri  : tambah titik poligon mengelilingi benda.
   - Klik kanan / `Enter` : tutup & isi poligon benda saat ini (bisa beberapa benda per frame).
   - `Z`        : batalkan titik terakhir.
   - `C`        : bersihkan mask frame ini.
   - `SPACE` / `N` : simpan mask frame ini & lanjut ke frame berikutnya.
   - `Q` / `ESC`: keluar tanpa menimpa output.
3. Hasil tersimpan sebagai `.npz` (`bg_bright`, `bg_dim`, `bgs`, `frames`, `gt_masks`, `labels`)
   yang langsung kompatibel dengan `experiments/run_segmentation_eval.py --npz <file.npz>`.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import HEIGHT, WIDTH


def _put_banner(img_bgr: np.ndarray, line1: str, line2: str = "") -> np.ndarray:
    import cv2

    vis = img_bgr.copy()
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 56 if line2 else 32), (18, 24, 36), -1)
    cv2.putText(vis, line1, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (245, 248, 252), 1, cv2.LINE_AA)
    if line2:
        cv2.putText(vis, line2, (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (120, 225, 255), 1, cv2.LINE_AA)
    return vis


def capture_condition(
    cap,
    condition: str,
    num_frames: int,
    mirror: bool,
    calib_frames: int = 6,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Ambil 1 latar kosong + `num_frames` frame benda untuk satu kondisi cahaya."""
    import cv2
    from vision.camera import resize_bgr_to_rgb

    bg_rgb: np.ndarray | None = None
    captured: list[np.ndarray] = []
    win = f"WBS 6.1 Capture [{condition.upper()}]"

    while len(captured) < num_frames:
        ok, raw = cap.read()
        if not ok or raw is None:
            raise RuntimeError("Frame kamera gagal dibaca saat capture.")
        rgb = resize_bgr_to_rgb(raw, mirror=mirror)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        if bg_rgb is None:
            line1 = f"[{condition.upper()}] Kosongkan area lalu tekan B untuk ambil latar ({calib_frames} frame)"
            line2 = "Tekan Q / ESC untuk batal"
        else:
            line1 = f"[{condition.upper()}] Latar OK | Frame terambil: {len(captured)}/{num_frames}"
            line2 = "Taruh buku/botol -> tekan SPACE untuk simpan frame | B: ulang latar | Q: batal"

        cv2.imshow(win, _put_banner(bgr, line1, line2))
        key = cv2.waitKey(15) & 0xFF
        if key in (27, ord("q"), ord("Q")):
            cv2.destroyWindow(win)
            raise SystemExit("Capture dibatalkan oleh pengguna.")
        if key in (ord("b"), ord("B")):
            samples = [rgb.astype(np.float32)]
            for _ in range(calib_frames - 1):
                ok2, raw2 = cap.read()
                if ok2 and raw2 is not None:
                    samples.append(resize_bgr_to_rgb(raw2, mirror=mirror).astype(np.float32))
            bg_rgb = np.round(np.mean(samples, axis=0)).clip(0, 255).astype(np.uint8)
            print(f"[OK] Latar kondisi '{condition}' tersimpan (rata-rata {len(samples)} frame).")
        elif key == 32 and bg_rgb is not None:  # SPACE
            captured.append(rgb.copy())
            print(f"[OK] Tersimpan {condition} frame {len(captured)}/{num_frames}")

    cv2.destroyWindow(win)
    assert bg_rgb is not None
    return bg_rgb, captured


def label_frame_polygon(frame_rgb: np.ndarray, title: str) -> np.ndarray:
    """Antarmuka pelabelan poligon manual; mengembalikan mask boolean (H, W)."""
    import cv2

    mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
    current_pts: list[tuple[int, int]] = []
    win = "WBS 6.1 Manual Ground-Truth Labeling"

    def finish_polygon() -> None:
        nonlocal current_pts
        if len(current_pts) >= 3:
            pts_arr = np.array(current_pts, dtype=np.int32)
            poly_img = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
            cv2.fillPoly(poly_img, [pts_arr], 1)
            mask[:] |= poly_img > 0
        current_pts = []

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            current_pts.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN:
            finish_polygon()

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)

    try:
        while True:
            bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            overlay = bgr.copy()
            overlay[mask] = (
                overlay[mask].astype(np.float32) * 0.45 + np.array([60, 235, 110], dtype=np.float32) * 0.55
            ).astype(np.uint8)

            if current_pts:
                pts_arr = np.array(current_pts, dtype=np.int32)
                cv2.polylines(overlay, [pts_arr], False, (0, 220, 255), 2, cv2.LINE_AA)
                for px, py in current_pts:
                    cv2.circle(overlay, (px, py), 4, (0, 220, 255), -1)

            line1 = f"{title} | piksel objek={int(mask.sum())}"
            line2 = "Klik kiri: titik | Klik kanan/Enter: isi poligon | Z: undo | C: clear | SPACE: lanjut"
            cv2.imshow(win, _put_banner(overlay, line1, line2))

            key = cv2.waitKey(20) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                raise SystemExit("Pelabelan dibatalkan oleh pengguna.")
            if key in (13, 10):  # Enter
                finish_polygon()
            elif key in (ord("z"), ord("Z")) and current_pts:
                current_pts.pop()
            elif key in (ord("c"), ord("C")):
                mask[:, :] = False
                current_pts = []
            elif key in (32, ord("n"), ord("N")):  # SPACE / N
                finish_polygon()
                return mask
    finally:
        cv2.destroyWindow(win)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="WBS 6.1 Capture & Manual Polygon Labeling Tool (5 bright + 5 dim frames)"
    )
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--no-mirror", action="store_true", help="Matikan flip horizontal kamera")
    parser.add_argument("--per-condition", type=int, default=5, help="Jumlah frame per kondisi cahaya (default: 5)")
    parser.add_argument(
        "--from-raw",
        type=str,
        default=None,
        help="Muat frame mentah dari file .npz sebelumnya untuk langsung dilabeli ulang tanpa buka kamera",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(ROOT / "results" / "segmentation_eval" / "real_lighting_5plus5.npz"),
        help="Lokasi file .npz hasil capture & pelabelan",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.from_raw:
        raw_data = np.load(args.from_raw)
        frames = np.asarray(raw_data["frames"], dtype=np.uint8)
        bgs = np.asarray(raw_data["bgs"], dtype=np.uint8)
        labels = [str(x) for x in raw_data["labels"]]
        bg_bright = np.asarray(raw_data["bg_bright"], dtype=np.uint8) if "bg_bright" in raw_data else bgs[0]
        bg_dim = np.asarray(raw_data["bg_dim"], dtype=np.uint8) if "bg_dim" in raw_data else bgs[-1]
    else:
        import cv2

        cap = cv2.VideoCapture(args.camera_index)
        if not cap.isOpened():
            raise SystemExit(
                f"Kamera index {args.camera_index} gagal dibuka. Coba --camera-index 1 atau periksa izin kamera."
            )
        try:
            print("=== TAHAP 1/2: KONDISI CAHAYA TERANG (bright) ===")
            bg_bright, bright_frames = capture_condition(
                cap, "bright", args.per_condition, mirror=not args.no_mirror
            )
            print("=== TAHAP 2/2: KONDISI CAHAYA REDUP (dim) ===")
            bg_dim, dim_frames = capture_condition(
                cap, "dim", args.per_condition, mirror=not args.no_mirror
            )
        finally:
            cap.release()
            cv2.destroyAllWindows()

        frames = np.stack(bright_frames + dim_frames, axis=0)
        bgs = np.stack([bg_bright] * len(bright_frames) + [bg_dim] * len(dim_frames), axis=0)
        labels = ["bright"] * len(bright_frames) + ["dim"] * len(dim_frames)

        raw_backup = out_path.with_name(out_path.stem + "_raw.npz")
        np.savez_compressed(
            raw_backup,
            bg_bright=bg_bright,
            bg_dim=bg_dim,
            bgs=bgs,
            frames=frames,
            labels=np.array(labels),
        )
        print(f"[INFO] Backup frame mentah tersimpan di {raw_backup}")

    gt_masks = np.zeros((len(frames), HEIGHT, WIDTH), dtype=bool)
    for i in range(len(frames)):
        gt_masks[i] = label_frame_polygon(
            frames[i],
            f"Frame {i + 1}/{len(frames)} [{labels[i].upper()}]",
        )

    np.savez_compressed(
        out_path,
        bg_bright=bg_bright,
        bg_dim=bg_dim,
        bgs=bgs,
        frames=frames,
        gt_masks=gt_masks,
        labels=np.array(labels),
    )
    print(f"[OK] Dataset berlabel tersimpan di {out_path} ({len(frames)} frame).")
    print("Langkah berikutnya:")
    print(f"  python experiments/run_segmentation_eval.py --npz {out_path}")


if __name__ == "__main__":
    main()
