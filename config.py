"""WBS 1.2 | Konfigurasi bersama PixelShift.

Semua ukuran citra kamera dan layar dalam piksel; ukuran tata letak arena
dinyatakan dalam koordinat grid referensi (80 kolom x 60 baris) agar konsisten
saat ukuran blok diubah pada eksperimen P5 (4, 8, atau 16 piksel).
"""
from __future__ import annotations

# Resolusi standar kontrak data antarmodul (A -> B).
WIDTH: int = 640
HEIGHT: int = 480
BLOCK: int = 8

# TODO 1.2a selesai: pembagian bulat menghasilkan 80 kolom x 60 baris.
GRID_COLS: int = WIDTH // BLOCK
GRID_ROWS: int = HEIGHT // BLOCK

# Resolusi tampilan jendela Pygame (rasio 4:3, 1 sel 8x8 -> 16x16 px layar).
SCREEN_WIDTH: int = 1280
SCREEN_HEIGHT: int = 960

# Parameter default pipeline visual (P2) dan variasi eksperimen (WBS 6.2).
DEFAULT_COVERAGE_THRESHOLD: float = 0.5  # 32 piksel objek untuk blok 8x8
DEFAULT_PALETTE_SIZE: int = 16
DEFAULT_QUANTIZE_METHOD: str = "median_cut"  # median_cut | uniform | kmeans
VALID_BLOCK_SIZES: tuple[int, ...] = (4, 8, 16)
VALID_PALETTE_SIZES: tuple[int, ...] = (8, 16, 32)

# Target kinerja (P5).
TARGET_FPS: int = 30
MAX_DT: float = 0.05

# Tata letak arena dalam koordinat grid referensi (80 x 60).
# Jurang selebar 36 sel (x: 22..58) sengaja terlalu lebar untuk lompatan langsung,
# tetapi mudah diseberangi dengan satu benda fisik (mis. buku/kotak).
REF_GRID_COLS: int = 80
REF_GRID_ROWS: int = 60

LEFT_LEDGE_END: int = 22      # kolom eksklusif [0, 22)
RIGHT_LEDGE_START: int = 58   # kolom inklusif [58, 80)
LEDGE_TOP_ROW: int = 42       # baris permukaan atas tepian tetap [42, 60)

PLAYER_SPAWN_REF: tuple[float, float] = (10.0, 40.5)
PLAYER_RADIUS_REF: float = 1.5
PORTAL_CENTER_REF: tuple[float, float] = (70.0, 38.5)
PORTAL_SIZE_REF: tuple[float, float] = (4.0, 7.0)

# Parameter fisika dalam satuan sel grid referensi per detik.
GRAVITY_REF: float = 55.0
MOVE_SPEED_REF: float = 16.0
JUMP_SPEED_REF: float = 25.0


def grid_dims(block_size: int = BLOCK) -> tuple[int, int]:
    """Mengembalikan (rows, cols) untuk block_size yang membagi habis HEIGHT dan WIDTH."""
    if block_size <= 0 or HEIGHT % block_size != 0 or WIDTH % block_size != 0:
        raise ValueError(
            f"block_size={block_size} harus positif dan membagi habis {WIDTH}x{HEIGHT}."
        )
    return HEIGHT // block_size, WIDTH // block_size


def coverage_pixels(block_size: int = BLOCK, min_coverage: float = DEFAULT_COVERAGE_THRESHOLD) -> int:
    """Jumlah minimum piksel objek agar satu sel grid dianggap padat."""
    return int(round(block_size * block_size * min_coverage))
