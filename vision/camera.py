"""P1 (WBS 2.1 & 5.1) | Sumber frame terpadu untuk webcam, mock, dan replay."""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from config import HEIGHT, WIDTH
from mock_data import create_mock_scene, scene
from vision.segmentation import BackgroundSegmenter


def resize_bgr_to_rgb(raw: np.ndarray, mirror: bool = True) -> np.ndarray:
    """Resize citra kamera OpenCV (BGR) ke (HEIGHT, WIDTH, 3) uint8 RGB."""
    resized = cv2.resize(raw, (WIDTH, HEIGHT))
    if mirror:
        resized = cv2.flip(resized, 1)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)


class BaseFrameSource:
    """Antarmuka umum agar main.py memakai kode identik untuk kamera/mock/replay."""

    mode_name: str = "base"

    def __init__(self) -> None:
        self.error_message: str | None = None
        self.status_message: str = ""

    @property
    def is_calibrated(self) -> bool:
        return True

    def read(self) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def calibrate(self) -> None:
        pass

    def retry(self) -> bool:
        return True

    def close(self) -> None:
        pass


class CameraSource(BaseFrameSource):
    """Sumber webcam lokal dengan kalibrasi latar (K) dan pemulihan saat gagal."""

    mode_name = "camera"

    def __init__(
        self,
        index: int = 0,
        mirror: bool = True,
        segmenter: BackgroundSegmenter | None = None,
        calib_frames: int = 6,
    ) -> None:
        super().__init__()
        self.index = index
        self.mirror = mirror
        self.segmenter = segmenter or BackgroundSegmenter()
        self.calib_frames = calib_frames
        self._calibrating = False
        self._calib_count = 0
        self._calib_ready_at: float | None = None
        self._last_frame: np.ndarray = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        self._cap: cv2.VideoCapture | None = None
        self.retry()

    @property
    def is_calibrated(self) -> bool:
        return self.segmenter.is_calibrated and not self._calibrating

    def retry(self) -> bool:
        """Coba buka ulang webcam jika gagal atau terputus."""
        self.close()
        cap = cv2.VideoCapture(self.index)
        if not cap.isOpened():
            cap.release()
            self._cap = None
            self.error_message = (
                f"Kamera index {self.index} gagal dibuka. "
                "Periksa izin kamera atau tekan Enter/K untuk coba lagi."
            )
            return False
        self._cap = cap
        self.error_message = None
        if not self.segmenter.is_calibrated:
            self.status_message = "Jauhkan tubuh/benda dari kamera lalu tekan K."
        return True

    def adjust_threshold(self, delta: float) -> float:
        """Sesuaikan sensitivitas selisih warna saat cahaya berubah (+/-)."""
        new_val = max(12.0, min(140.0, self.segmenter.color_threshold + delta))
        self.segmenter.color_threshold = new_val
        self.status_message = f"Ambang segmentasi: {new_val:.0f} (- / = untuk ubah)"
        return new_val

    def calibrate(self, delay_s: float = 3.0) -> None:
        """Mulai kalibrasi ulang latar (opsional countdown agar sempat geser badan)."""
        if self._cap is None or not self._cap.isOpened():
            self.retry()
            return
        self._calibrating = True
        self._calib_count = 0
        self.segmenter._calib_frames.clear()
        if delay_s > 0:
            self._calib_ready_at = time.perf_counter() + delay_s
            self.status_message = f"Geser badan/benda! Kalibrasi dalam {delay_s:.0f} dtk..."
        else:
            self._calib_ready_at = None
            self.status_message = f"Kalibrasi latar 0/{self.calib_frames}..."

    def read(self) -> tuple[np.ndarray, np.ndarray]:
        if self._cap is None or not self._cap.isOpened():
            return self._last_frame, np.zeros((HEIGHT, WIDTH), dtype=bool)
        ok, raw = self._cap.read()
        if not ok or raw is None:
            self.error_message = "Frame kamera gagal dibaca. Tutup aplikasi lain lalu tekan Enter untuk coba lagi."
            return self._last_frame, np.zeros((HEIGHT, WIDTH), dtype=bool)

        frame = resize_bgr_to_rgb(raw, mirror=self.mirror)
        self._last_frame = frame
        self.error_message = None

        if self._calibrating:
            if self._calib_ready_at is not None:
                rem = self._calib_ready_at - time.perf_counter()
                if rem > 0:
                    self.status_message = f"Geser badan/benda! Kalibrasi dalam {rem:.1f} dtk..."
                    return frame, np.zeros((HEIGHT, WIDTH), dtype=bool)
                self._calib_ready_at = None
            done = self.segmenter.add_calibration_frame(frame, target_frames=self.calib_frames)
            self._calib_count += 1
            if done:
                self._calibrating = False
                self.status_message = "Kalibrasi selesai! Taruh benda (F: bekukan pijakan)."
            else:
                self.status_message = f"Kalibrasi latar {self._calib_count}/{self.calib_frames}..."
            return frame, np.zeros((HEIGHT, WIDTH), dtype=bool)

        if not self.segmenter.is_calibrated:
            return frame, np.zeros((HEIGHT, WIDTH), dtype=bool)

        mask = self.segmenter.process(frame, stabilize=True)
        return frame, mask

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class MockSource(BaseFrameSource):
    """Sumber data sintetis interaktif (tanpa webcam) menggunakan mock_data.py."""

    mode_name = "mock"

    def __init__(self, initial_variant: str = "bridge") -> None:
        super().__init__()
        self.variant = initial_variant
        self.bridge_offset_x = 0
        self.status_message = "Mode MOCK | 1:Bridge 2:Kosong 3:Flat 4:Slope 5:Gradasi [ / ] geser"
        self._update_cache()

    def _update_cache(self) -> None:
        if self.variant == "bridge":
            self._frame, self._mask = create_mock_scene(
                bridge_offset_x=self.bridge_offset_x, include_bridge=True
            )
        else:
            self._frame, self._mask = scene(self.variant)

    def set_variant(self, variant: str) -> None:
        self.variant = variant
        if variant == "bridge":
            self.bridge_offset_x = 0
        self._update_cache()

    def shift_bridge(self, dx: int) -> None:
        if self.variant != "bridge":
            self.variant = "bridge"
        self.bridge_offset_x = max(-96, min(96, self.bridge_offset_x + dx))
        self._update_cache()

    def calibrate(self) -> None:
        self.status_message = "Kalibrasi simulasi OK (mode MOCK)."

    def read(self) -> tuple[np.ndarray, np.ndarray]:
        return self._frame.copy(), self._mask.copy()


class ReplaySource(BaseFrameSource):
    """Memutar ulang rekaman `.npz` (frames + optional masks) secara deterministik."""

    mode_name = "replay"

    def __init__(self, path: str | Path, loop: bool = True) -> None:
        super().__init__()
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"File rekaman tidak ditemukan: {self.path}")
        data = np.load(self.path)
        self.frames = np.asarray(data["frames"], dtype=np.uint8)
        self.masks = np.asarray(data["masks"], dtype=bool) if "masks" in data else None
        self.loop = loop
        self.index = 0
        self.finished = False
        self.status_message = f"Replay: {self.path.name} ({len(self.frames)} frame)"

    def __len__(self) -> int:
        return int(len(self.frames))

    def read(self) -> tuple[np.ndarray, np.ndarray]:
        if len(self.frames) == 0:
            return np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8), np.zeros((HEIGHT, WIDTH), dtype=bool)
        if self.index >= len(self.frames):
            if self.loop:
                self.index = 0
            else:
                self.finished = True
                self.index = len(self.frames) - 1
        frame = self.frames[self.index]
        mask = (
            self.masks[self.index]
            if self.masks is not None
            else np.zeros((HEIGHT, WIDTH), dtype=bool)
        )
        self.index += 1
        return frame.copy(), mask.copy()
