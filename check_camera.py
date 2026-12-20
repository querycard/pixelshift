"""WBS 1.1 | Pratinjau lokal. Kamera tidak direkam."""
import argparse
import cv2
import numpy as np
from config import WIDTH, HEIGHT


def to_rgb(raw):
    return cv2.cvtColor(cv2.resize(raw, (WIDTH, HEIGHT)), cv2.COLOR_BGR2RGB)


def preview(index):
    camera = cv2.VideoCapture(index)
    try:
        if not camera.isOpened():
            raise RuntimeError("Kamera tidak terbuka. Periksa izin atau coba --index 1.")
        first = True
        while True:
            ok, raw = camera.read()
            if not ok or raw is None:
                raise RuntimeError("Frame gagal dibaca. Tutup aplikasi kamera lain.")
            frame = to_rgb(raw)
            if first:
                print("[OK] RGB", frame.shape, frame.dtype)
                first = False
            cv2.imshow("PixelShift | Q untuk keluar", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            if cv2.waitKey(15) & 255 in (27, ord('q'), ord('Q')):
                break
            if cv2.getWindowProperty("PixelShift | Q untuk keluar", cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--index', type=int, default=0)
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    if args.offline:
        frame = to_rgb(np.full((32,32,3), (1,2,3), np.uint8))
        assert frame.shape == (480,640,3) and (frame[0,0] == [3,2,1]).all()
        print("[OK] Konversi gambar sintetis. Kamera fisik belum diuji.")
    else:
        try:
            preview(args.index)
        except RuntimeError as exc:
            raise SystemExit(str(exc))
