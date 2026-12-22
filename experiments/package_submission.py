"""WBS 7.5 | Pembuat dan pemeriksa arsip pengumpulan final `<GROUP NAME>-FinalProject.zip`."""
from __future__ import annotations

import argparse
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

EXCLUDE_DIRS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".mypy_cache"}
EXCLUDE_FILES = {".DS_Store", "Thumbs.db"}
EXCLUDE_SUFFIXES = {".pyc", ".pyo"}

REQUIRED_PATHS = [
    "README.md",
    "requirements.txt",
    "main.py",
    "config.py",
    "report.pdf",
    "vision/camera.py",
    "vision/segmentation.py",
    "rendering/grid.py",
    "rendering/palette.py",
    "rendering/renderer.py",
    "game/arena.py",
    "game/sdf.py",
    "game/physics.py",
    "game/animation.py",
    "tests/test_pixelshift.py",
    "tests/test_physics.py",
    "results/alignment/alignment_1_left_block.png",
    "results/contact_eval/contact_eval.csv",
    "results/visual_eval/visual_eval.csv",
    "results/segmentation_eval/segmentation_eval.csv",
]


def should_include(rel_path: Path) -> bool:
    if any(part in EXCLUDE_DIRS for part in rel_path.parts):
        return False
    if rel_path.name in EXCLUDE_FILES or rel_path.suffix in EXCLUDE_SUFFIXES:
        return False
    if rel_path.name.endswith("-FinalProject.zip"):
        return False
    return True


def build_and_verify(group_name: str, out_dir: Path, video_path: Path | None, check_only: bool) -> int:
    missing = [p for p in REQUIRED_PATHS if not (ROOT / p).exists()]
    print("=== WBS 7.5 | Pemeriksaan Kelengkapan Paket Pengumpulan ===")
    if missing:
        print("[ERROR] File wajib berikut tidak ditemukan:")
        for m in missing:
            print(f"  - {m}")
        return 1
    print(f"[OK] Semua {len(REQUIRED_PATHS)} file wajib ditemukan.")

    # Peringatan jika segmentation_eval.csv masih sintetis.
    seg_csv = ROOT / "results" / "segmentation_eval" / "segmentation_eval.csv"
    if "synthetic" in seg_csv.read_text(encoding="utf-8"):
        print("[WARN] results/segmentation_eval/segmentation_eval.csv masih memakai data sintetis (WBS 6.1).")

    if video_path is None:
        print("[WARN] Video demo 10-15 menit belum disertakan (--video <file.mp4> atau tautan di README/report).")
    elif not video_path.exists():
        print(f"[ERROR] File video tidak ditemukan: {video_path}")
        return 1

    if check_only:
        print("[OK] Mode --check-only selesai.")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f"{group_name}-FinalProject.zip"
    top_folder = f"{group_name}-FinalProject"

    file_count = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(ROOT.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(ROOT)
            if not should_include(rel):
                continue
            zf.write(path, arcname=f"{top_folder}/{rel.as_posix()}")
            file_count += 1
        if video_path is not None:
            zf.write(video_path, arcname=f"{top_folder}/{video_path.name}")
            file_count += 1

    # Verifikasi integritas & uji ekstraksi bersih di direktori sementara.
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            print(f"[ERROR] Arsip rusak pada entry: {bad}")
            return 1
        with tempfile.TemporaryDirectory() as tmp:
            zf.extractall(tmp)
            extracted_root = Path(tmp) / top_folder
            for req in REQUIRED_PATHS:
                if not (extracted_root / req).exists():
                    print(f"[ERROR] File wajib hilang setelah ekstraksi: {req}")
                    return 1
            if video_path is not None and not (extracted_root / video_path.name).exists():
                print(f"[ERROR] Video hilang setelah ekstraksi: {video_path.name}")
                return 1

    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"[OK] Arsip terverifikasi: {zip_path} ({file_count} file, {size_mb:.2f} MB)")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="WBS 7.5 Builder & Verifier Arsip Final PixelShift")
    parser.add_argument("--group-name", type=str, default="PixelShift", help="Nama kelompok untuk prefix ZIP")
    parser.add_argument("--out-dir", type=str, default=str(ROOT.parent), help="Folder tujuan file ZIP")
    parser.add_argument("--video", type=str, default=None, help="Opsional: path file video 10-15 menit")
    parser.add_argument("--check-only", action="store_true", help="Hanya periksa kelengkapan tanpa membuat ZIP")
    args = parser.parse_args()

    code = build_and_verify(
        group_name=args.group_name,
        out_dir=Path(args.out_dir),
        video_path=Path(args.video) if args.video else None,
        check_only=args.check_only,
    )
    raise SystemExit(code)


if __name__ == "__main__":
    main()
