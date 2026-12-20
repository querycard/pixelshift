"""WBS 1.2 & 1.3 | Generator data sintetis dan skenario uji PixelShift.

Seluruh fungsi menghasilkan pasangan:
- frame: numpy.ndarray shape (480, 640, 3), dtype uint8, format RGB
- mask:  numpy.ndarray shape (480, 640), dtype bool (True = objek padat)

Indeks memakai [y, x] dengan titik asal (0, 0) di kiri atas.
"""
from __future__ import annotations

import numpy as np

from config import HEIGHT, WIDTH

# Warna latar sintetis yang sengaja kontras dengan objek (untuk uji kebocoran warna latar).
DEFAULT_BG_RGB = np.array([34, 48, 72], dtype=np.uint8)


def _blank_scene(bg_rgb: tuple[int, int, int] | np.ndarray = DEFAULT_BG_RGB) -> tuple[np.ndarray, np.ndarray]:
    frame = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)
    frame[:, :] = np.asarray(bg_rgb, dtype=np.uint8)
    mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
    return frame, mask


def _add_rect(
    frame: np.ndarray,
    mask: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    color: tuple[int, int, int],
    stripe_color: tuple[int, int, int] | None = None,
) -> None:
    """Gambar persegi panjang objek [y:y+h, x:x+w] ke frame dan mask secara identik."""
    x0, x1 = max(0, x), min(WIDTH, x + w)
    y0, y1 = max(0, y), min(HEIGHT, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    frame[y0:y1, x0:x1] = np.asarray(color, dtype=np.uint8)
    if stripe_color is not None and (y1 - y0) > 12:
        band = max(4, (y1 - y0) // 6)
        mid = (y0 + y1) // 2
        frame[mid - band // 2 : mid + band // 2, x0:x1] = np.asarray(stripe_color, dtype=np.uint8)
    mask[y0:y1, x0:x1] = True


def _add_slope(
    frame: np.ndarray,
    mask: np.ndarray,
    x: int,
    y_bottom: int,
    w: int,
    h: int,
    color: tuple[int, int, int],
    ascending_right: bool = True,
) -> None:
    """Gambar lereng segitiga (baji) untuk menguji SDF dan pergerakan di bidang miring."""
    for dx in range(w):
        px = x + dx
        if not (0 <= px < WIDTH):
            continue
        t = (dx + 1) / max(1, w)
        col_h = int(round(h * (t if ascending_right else (1.0 - t))))
        y0 = max(0, y_bottom - col_h)
        y1 = min(HEIGHT, y_bottom)
        if y1 > y0:
            frame[y0:y1, px] = np.asarray(color, dtype=np.uint8)
            mask[y0:y1, px] = True


def _add_bottle(
    frame: np.ndarray,
    mask: np.ndarray,
    cx: int,
    y_bottom: int,
    body_w: int = 56,
    body_h: int = 112,
    neck_w: int = 24,
    neck_h: int = 34,
    body_color: tuple[int, int, int] = (46, 175, 232),
    cap_color: tuple[int, int, int] = (242, 201, 76),
) -> None:
    """Gambar siluet botol (badan + leher + tutup) untuk uji bentuk non-kotak."""
    _add_rect(frame, mask, cx - body_w // 2, y_bottom - body_h, body_w, body_h, body_color, (118, 214, 250))
    _add_rect(frame, mask, cx - neck_w // 2, y_bottom - body_h - neck_h, neck_w, neck_h, body_color)
    _add_rect(frame, mask, cx - neck_w // 2 - 2, y_bottom - body_h - neck_h - 10, neck_w + 4, 10, cap_color)


def create_mock_scene(bridge_offset_x: int = 0, include_bridge: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """WBS 1.2 | Menghasilkan tiga objek berwarna sesuai kontrak data tim.

    Tiga objek:
    1. Buku merah (jembatan utama di tengah jurang)
    2. Botol biru dengan tutup kuning (di sisi kiri-tengah / hiasan berdiri)
    3. Kotak/baji hijau (lereng di sisi kanan jurang)
    """
    frame, mask = _blank_scene()

    # 1. Buku merah (jembatan melintasi jurang x ~ 160..480, permukaan atas di y=336)
    if include_bridge:
        _add_rect(
            frame,
            mask,
            160 + bridge_offset_x,
            336,
            320,
            56,
            (208, 48, 52),
            stripe_color=(244, 224, 180),
        )
        # 2. Botol biru kecil di atas buku (atau berdiri di tengah jurang) untuk variasi warna & palet
        _add_bottle(frame, mask, 240 + bridge_offset_x, 336, body_w=40, body_h=64, neck_w=16, neck_h=20)
        # 3. Kotak/baji hijau sebagai objek ketiga (lereng kecil)
        _add_slope(frame, mask, 392 + bridge_offset_x, 336, 72, 48, (64, 184, 96), ascending_right=True)
    return frame, mask


def scene(variant: str = "bridge") -> tuple[np.ndarray, np.ndarray]:
    """Antarmuka ringkas untuk berbagai skenario demo & pengujian offline.

    variant:
      - "bridge"        : buku merah + botol biru + baji hijau (3 objek)
      - "empty"         : tanpa benda (hanya tepian tetap arena -> uji jurang kosong)
      - "left_block"    : posisi benda 1 (geser kiri)
      - "center_block"  : posisi benda 2 (tengah)
      - "right_block"   : posisi benda 3 (geser kanan)
      - "slope"         : bidang miring penuh di tengah jurang
      - "flat"          : balok datar sederhana untuk uji diam 5 detik
    """
    if variant == "empty":
        return _blank_scene()
    if variant == "bridge":
        return create_mock_scene(bridge_offset_x=0, include_bridge=True)
    if variant == "left_block":
        frame, mask = _blank_scene()
        _add_rect(frame, mask, 128, 336, 224, 48, (214, 58, 52), (246, 220, 178))
        return frame, mask
    if variant == "center_block":
        frame, mask = _blank_scene()
        _add_rect(frame, mask, 208, 320, 224, 56, (66, 152, 232), (186, 224, 250))
        return frame, mask
    if variant == "right_block":
        frame, mask = _blank_scene()
        _add_rect(frame, mask, 296, 336, 224, 48, (72, 186, 102), (218, 244, 166))
        return frame, mask
    if variant == "slope":
        frame, mask = _blank_scene()
        # Dasar datar + lereng naik + pijakan kanan agar karakter dapat berjalan di lereng.
        _add_rect(frame, mask, 152, 344, 336, 56, (194, 72, 58))
        _add_slope(frame, mask, 184, 344, 168, 72, (232, 164, 58), ascending_right=True)
        _add_rect(frame, mask, 352, 272, 136, 72, (74, 168, 224))
        return frame, mask
    if variant == "flat":
        frame, mask = _blank_scene()
        _add_rect(frame, mask, 144, 336, 352, 48, (204, 60, 56), (244, 228, 194))
        return frame, mask
    if variant == "palette_rich":
        # Adegan dengan banyak variasi gradasi warna untuk menguji perbedaan palet 8 / 16 / 32 warna.
        frame, mask = _blank_scene()
        # Buku merah bergradasi
        x0, x1, y0, y1 = 152, 488, 328, 392
        xs = np.linspace(0.0, 1.0, x1 - x0, dtype=np.float32)
        ys = np.linspace(0.0, 1.0, y1 - y0, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys)
        frame[y0:y1, x0:x1, 0] = np.clip(180 + 70 * gx - 30 * gy, 0, 255).astype(np.uint8)
        frame[y0:y1, x0:x1, 1] = np.clip(45 + 90 * (1 - gx) + 40 * gy, 0, 255).astype(np.uint8)
        frame[y0:y1, x0:x1, 2] = np.clip(40 + 120 * gy, 0, 255).astype(np.uint8)
        mask[y0:y1, x0:x1] = True
        # Botol biru-toska bergradasi
        bx0, bx1, by0, by1 = 200, 264, 216, 328
        bxs = np.linspace(0.0, 1.0, bx1 - bx0, dtype=np.float32)
        bys = np.linspace(0.0, 1.0, by1 - by0, dtype=np.float32)
        bgx, bgy = np.meshgrid(bxs, bys)
        frame[by0:by1, bx0:bx1, 0] = np.clip(25 + 60 * bgx, 0, 255).astype(np.uint8)
        frame[by0:by1, bx0:bx1, 1] = np.clip(110 + 120 * (1 - bgy), 0, 255).astype(np.uint8)
        frame[by0:by1, bx0:bx1, 2] = np.clip(180 + 75 * bgy, 0, 255).astype(np.uint8)
        mask[by0:by1, bx0:bx1] = True
        # Blok kuning-oranye & lereng hijau-ungu
        _add_rect(frame, mask, 288, 264, 80, 64, (242, 188, 52), (255, 118, 48))
        _add_slope(frame, mask, 384, 328, 96, 80, (66, 196, 112), ascending_right=True)
        _add_rect(frame, mask, 408, 192, 56, 48, (166, 88, 214), (242, 134, 192))
        return frame, mask
    raise ValueError(f"Varian mock scene tidak dikenal: {variant!r}")


def generate_demo_recording(num_frames: int = 120) -> tuple[np.ndarray, np.ndarray]:
    """Membuat rekaman sintetis (frames, masks) untuk replay & eksperimen berulang."""
    frames = np.empty((num_frames, HEIGHT, WIDTH, 3), dtype=np.uint8)
    masks = np.empty((num_frames, HEIGHT, WIDTH), dtype=bool)
    for i in range(num_frames):
        phase = i / max(1, num_frames - 1)
        if phase < 0.15:
            f, m = scene("empty")
        elif phase < 0.70:
            offset = int(round(np.sin(phase * np.pi * 2.0) * 16))
            f, m = create_mock_scene(bridge_offset_x=offset, include_bridge=True)
        else:
            f, m = scene("slope")
        frames[i] = f
        masks[i] = m
    return frames, masks


def create_reference_masks() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """WBS 1.3 | Mask referensi bidang datar, miring, dan celah (resolusi kamera 480x640)."""
    return {
        "flat": scene("flat"),
        "slope": scene("slope"),
        "empty": scene("empty"),
        "bridge": scene("bridge"),
    }
