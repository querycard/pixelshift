"""P1 (WBS 2.1–2.3) | Segmentasi objek dari latar, pembersihan noise, dan stabilisasi mask.

Seluruh inti algoritma ditulis sendiri menggunakan NumPy agar transparan,
mudah direproduksi, dan sesuai ketentuan kontribusi teknis di PRD.
"""
from __future__ import annotations

from collections import deque

import numpy as np


def _dilate_3x3(mask: np.ndarray) -> np.ndarray:
    """Dilasi biner 3x3 separable (horizontal lalu vertikal) murni NumPy."""
    h, w = mask.shape
    horiz = mask.copy()
    horiz[:, 1:] |= mask[:, :-1]
    horiz[:, :-1] |= mask[:, 1:]
    out = horiz.copy()
    out[1:, :] |= horiz[:-1, :]
    out[:-1, :] |= horiz[1:, :]
    return out


def _erode_3x3(mask: np.ndarray) -> np.ndarray:
    """Erosi biner 3x3 separable (horizontal lalu vertikal) murni NumPy."""
    h, w = mask.shape
    horiz = mask.copy()
    horiz[:, 0] = False
    horiz[:, -1] = False
    horiz[:, 1:-1] &= mask[:, :-2] & mask[:, 2:]
    out = horiz.copy()
    out[0, :] = False
    out[-1, :] = False
    out[1:-1, :] &= horiz[:-2, :] & horiz[2:, :]
    return out


def morph_open(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    """Erosi diikuti dilasi untuk menghapus bintik noise kecil."""
    out = mask
    for _ in range(iterations):
        out = _erode_3x3(out)
    for _ in range(iterations):
        out = _dilate_3x3(out)
    return out


def morph_close(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    """Dilasi diikuti erosi untuk menutup lubang kecil di dalam siluet objek."""
    out = mask
    for _ in range(iterations):
        out = _dilate_3x3(out)
    for _ in range(iterations):
        out = _erode_3x3(out)
    return out


def compute_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """Menghitung Intersection over Union (IoU) antara mask prediksi dan acuan."""
    pred = np.asarray(pred_mask, dtype=bool)
    gt = np.asarray(gt_mask, dtype=bool)
    if pred.shape != gt.shape:
        raise ValueError(f"Ukuran mask berbeda: pred={pred.shape}, gt={gt.shape}")
    union = int(np.logical_or(pred, gt).sum())
    if union == 0:
        return 1.0
    intersection = int(np.logical_and(pred, gt).sum())
    return intersection / union


class BackgroundSegmenter:
    """Segmentasi berbasis selisih warna latar + morfologi + stabilisasi antarframe.

    Kalibrasi dapat dilakukan dengan satu frame (`capture_background`) atau rata-rata
    beberapa frame (`add_calibration_frame` -> `finish_calibration`) untuk meredam
    noise sensor webcam.
    """

    def __init__(
        self,
        color_threshold: float = 52.0,
        open_iters: int = 1,
        close_iters: int = 2,
        temporal_window: int = 5,
        activate_votes: int = 3,
        release_votes: int = 2,
    ) -> None:
        self.color_threshold = float(color_threshold)
        self.open_iters = int(open_iters)
        self.close_iters = int(close_iters)
        self.temporal_window = max(1, int(temporal_window))
        self.activate_votes = max(1, min(int(activate_votes), self.temporal_window))
        self.release_votes = max(1, min(int(release_votes), self.activate_votes))

        self.background: np.ndarray | None = None
        self._calib_frames: list[np.ndarray] = []
        self._history: deque[np.ndarray] = deque(maxlen=self.temporal_window)
        self._stable_mask: np.ndarray | None = None

    @property
    def is_calibrated(self) -> bool:
        return self.background is not None

    def reset_temporal(self) -> None:
        self._history.clear()
        self._stable_mask = None

    def capture_background(self, frame: np.ndarray) -> None:
        """Simpan satu citra latar kosong (RGB uint8) dan reset histori stabilisasi."""
        self.background = frame.astype(np.float32, copy=True)
        self._calib_frames.clear()
        self.reset_temporal()

    def add_calibration_frame(self, frame: np.ndarray, target_frames: int = 8) -> bool:
        """Kumpulkan beberapa frame latar; mengembalikan True saat kalibrasi selesai."""
        self._calib_frames.append(frame.astype(np.float32, copy=True))
        if len(self._calib_frames) >= target_frames:
            self.background = np.mean(self._calib_frames, axis=0)
            self._calib_frames.clear()
            self.reset_temporal()
            return True
        return False

    def segment_raw(self, frame: np.ndarray) -> np.ndarray:
        """Hitung mask mentah berdasarkan jarak warna berbobot terhadap latar."""
        if self.background is None:
            return np.zeros(frame.shape[:2], dtype=bool)
        diff = frame.astype(np.float32) - self.background
        # Jarak warna RGB berbobot (sedikit lebih peka pada kanal hijau/luminansi
        # agar benda kontras terbaca baik tanpa terlalu sensitif pada noise kanal biru).
        dist_sq = (
            0.30 * diff[:, :, 0] * diff[:, :, 0]
            + 0.50 * diff[:, :, 1] * diff[:, :, 1]
            + 0.20 * diff[:, :, 2] * diff[:, :, 2]
        )
        # Skala kembali agar ambang tetap intuitif (sekitar selisih 0..255).
        raw_mask = dist_sq >= (self.color_threshold * self.color_threshold)
        return raw_mask

    def clean_mask(self, raw_mask: np.ndarray) -> np.ndarray:
        """Hapus bintik noise dan tutup lubang kecil pada siluet objek."""
        cleaned = morph_open(raw_mask, iterations=self.open_iters) if self.open_iters > 0 else raw_mask
        cleaned = morph_close(cleaned, iterations=self.close_iters) if self.close_iters > 0 else cleaned
        return cleaned

    def stabilize_mask(self, mask: np.ndarray) -> np.ndarray:
        """Stabilisasi antarframe dengan pemungutan suara dan histeresis."""
        if self.temporal_window <= 1:
            self._stable_mask = mask.copy()
            return self._stable_mask

        self._history.append(mask.astype(np.uint8))
        votes = np.sum(self._history, axis=0)
        # Sebelum buffer penuh, gunakan ambang proporsional agar respons awal tidak tertahan.
        ratio = len(self._history) / self.temporal_window
        act_req = max(1, int(round(self.activate_votes * ratio)))
        rel_req = max(1, int(round(self.release_votes * ratio)))

        if self._stable_mask is None or self._stable_mask.shape != mask.shape:
            self._stable_mask = votes >= act_req
        else:
            turn_on = votes >= act_req
            stay_on = self._stable_mask & (votes >= rel_req)
            self._stable_mask = turn_on | stay_on
        return self._stable_mask.copy()

    def process(self, frame: np.ndarray, stabilize: bool = True) -> np.ndarray:
        """Pipeline lengkap P1: segmentasi -> bersihkan noise -> stabilisasi."""
        if self.background is None:
            return np.zeros(frame.shape[:2], dtype=bool)
        raw = self.segment_raw(frame)
        cleaned = self.clean_mask(raw)
        if stabilize:
            return self.stabilize_mask(cleaned)
        return cleaned
