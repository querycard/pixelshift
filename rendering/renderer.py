"""P2 (WBS 3.3) | Renderer pixel art 1280x960 (4:3) tanpa penghalusan.

Seluruh elemen (latar, tepian tetap, blok objek fisik, karakter, portal, dan
overlay debug) memakai satu sistem koordinat grid yang sama dengan fisika SDF.
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pygame

from config import SCREEN_HEIGHT, SCREEN_WIDTH
from game.arena import ArenaLayout
from game.physics import Player
from game.animation import pose

# Palet UI dan latar digital yang sengaja tenang agar benda fisik kontras.
SKY_TOP = (24, 32, 54)
SKY_BOTTOM = (44, 62, 92)
TERRAIN_FILL = (78, 88, 108)
TERRAIN_TOP = (118, 134, 158)
TERRAIN_DARK = (50, 58, 74)
GRID_LINE = (255, 255, 255, 42)
CONTACT_COLOR = (255, 232, 74)
NORMAL_COLOR = (86, 240, 255)
TEXT_COLOR = (244, 247, 252)
MUTED_TEXT = (198, 210, 228)
BANNER_BG = (16, 22, 36, 215)
WARN_COLOR = (255, 198, 92)
WIN_COLOR = (102, 236, 152)
ERR_COLOR = (255, 112, 112)


class PixelShiftRenderer:
    """Menggambar dunia PixelShift dengan nearest-neighbor scaling murni."""

    def __init__(
        self,
        width: int = SCREEN_WIDTH,
        height: int = SCREEN_HEIGHT,
        title: str = "PixelShift",
        headless: bool = False,
    ) -> None:
        self.width = width
        self.height = height
        self.headless = headless

        pygame.init()
        pygame.font.init()
        flags = 0
        if headless:
            self.screen = pygame.Surface((width, height))
        else:
            # Sesuaikan ukuran jendela 4:3 agar tidak terpotong Dock/menu bar pada laptop berlayar kecil.
            info = pygame.display.Info()
            max_h = max(480, info.current_h - 110) if info.current_h > 0 else height
            max_w = max(640, info.current_w - 40) if info.current_w > 0 else width
            if width > max_w or height > max_h:
                scale = min(max_w / width, max_h / height)
                win_w = max(640, int(width * scale) // 4 * 4)
                win_h = int(win_w * 3 // 4)
                self.width, self.height = win_w, win_h
            self.screen = pygame.display.set_mode((self.width, self.height), flags)
            pygame.display.set_caption(title)

        self.font_sm = pygame.font.SysFont("menlo,consolas,monospace", 16)
        self.font_md = pygame.font.SysFont("menlo,consolas,monospace", 22, bold=True)
        self.font_lg = pygame.font.SysFont("menlo,consolas,monospace", 40, bold=True)

        self._bg_surface = self._build_backdrop()
        self._grid_cache: dict[tuple[int, int], pygame.Surface] = {}
        self._top_bar = pygame.Surface((self.width, 50), pygame.SRCALPHA)
        self._top_bar.fill(BANNER_BG)
        self._bot_bar = pygame.Surface((self.width, 32), pygame.SRCALPHA)
        self._bot_bar.fill(BANNER_BG)
        hint_font = self.font_sm if self.width >= 1100 else pygame.font.SysFont("menlo,consolas,monospace", 13)
        hint = "A/D:Gerak Spasi:Lompat K:Kalib F:Freeze R:Ulang G:Grid V:PiP -/=:Ambang B:Blok P:Palet C:Shot Q:Keluar"
        self._bot_bar.blit(self._fit_line(hint, MUTED_TEXT, hint_font), (14, 8))
        self._debug_box = pygame.Surface((self.width - 24, 72), pygame.SRCALPHA)
        self._debug_box.fill(BANNER_BG)

    def _build_backdrop(self) -> pygame.Surface:
        """Latar digital bertingkat dengan nuansa retro pixel art (tanpa gradien halus)."""
        surf = pygame.Surface((self.width, self.height))
        bands = 12
        band_h = self.height // bands
        for i in range(bands):
            t = i / max(1, bands - 1)
            r = int(SKY_TOP[0] + (SKY_BOTTOM[0] - SKY_TOP[0]) * t)
            g = int(SKY_TOP[1] + (SKY_BOTTOM[1] - SKY_TOP[1]) * t)
            b = int(SKY_TOP[2] + (SKY_BOTTOM[2] - SKY_TOP[2]) * t)
            pygame.draw.rect(surf, (r, g, b), (0, i * band_h, self.width, band_h + 2))

        # Bintang / titik dekorasi kecil yang statis agar terasa hidup tetapi tidak mengganggu mask.
        rng = np.random.default_rng(7)
        for _ in range(42):
            sx = int(rng.integers(0, self.width // 8)) * 8
            sy = int(rng.integers(0, (self.height * 2 // 3) // 8)) * 8
            size = 4 if rng.random() > 0.7 else 2
            pygame.draw.rect(surf, (92, 114, 148), (sx, sy, size, size))
        return surf

    def _get_grid_overlay(self, rows: int, cols: int) -> pygame.Surface:
        key = (rows, cols)
        if key not in self._grid_cache:
            surf = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
            cw = self.width / cols
            ch = self.height / rows
            for c in range(1, cols):
                x = int(round(c * cw))
                pygame.draw.line(surf, GRID_LINE, (x, 0), (x, self.height), 1)
            for r in range(1, rows):
                y = int(round(r * ch))
                pygame.draw.line(surf, GRID_LINE, (0, y), (self.width, y), 1)
            self._grid_cache[key] = surf
        return self._grid_cache[key]

    def _draw_world_blocks(
        self,
        pixel_frame: np.ndarray,
        pixel_mask: np.ndarray,
        terrain_mask: np.ndarray,
    ) -> None:
        """Gambar objek fisik terkuantisasi + tepian tetap dengan nearest-neighbor."""
        rows, cols = pixel_mask.shape
        # Bangun canvas RGB dengan colorkey (1, 0, 1) agar blit 1280x960 jauh lebih cepat daripada RGBA.
        colorkey = (1, 0, 1)
        canvas = np.empty((rows, cols, 3), dtype=np.uint8)
        canvas[:, :] = colorkey

        # Layer 1: tepian tetap arena
        tmask = np.asarray(terrain_mask, dtype=bool)
        canvas[tmask] = TERRAIN_FILL
        # Beri garis atas terang pada permukaan tepian agar jelas terbaca sebagai pijakan.
        top_edge = tmask.copy()
        top_edge[1:, :] &= ~tmask[:-1, :]
        canvas[top_edge] = TERRAIN_TOP

        # Layer 2: objek fisik dari kamera (hanya piksel True yang digambar)
        omask = np.asarray(pixel_mask, dtype=bool)
        canvas[omask] = pixel_frame[omask]

        # Highlight tepi atas objek langsung di canvas NumPy (jauh lebih cepat daripada loop rect).
        obj_top = omask.copy()
        obj_top[1:, :] &= ~omask[:-1, :]
        if np.any(obj_top):
            canvas[obj_top] = np.minimum(255, pixel_frame[obj_top].astype(np.uint16) + 38).astype(np.uint8)

        # Buat Surface dari buffer [row, col] tanpa transpose agar orientasi selalu tepat.
        grid_surf = pygame.image.frombuffer(canvas.tobytes(), (cols, rows), "RGB")
        grid_surf.set_colorkey(colorkey)
        # Wajib scale (nearest-neighbor), BUKAN smoothscale.
        scaled = pygame.transform.scale(grid_surf, (self.width, self.height))
        scaled.set_colorkey(colorkey)
        self.screen.blit(scaled, (0, 0))

    def _draw_portal(self, layout: ArenaLayout, tick_s: float) -> None:
        cw = self.width / layout.cols
        ch = self.height / layout.rows
        px, py = layout.portal_center
        pw, ph = layout.portal_size
        rect = pygame.Rect(
            int(round((px - pw / 2) * cw)),
            int(round((py - ph / 2) * ch)),
            int(round(pw * cw)),
            int(round(ph * ch)),
        )
        pulse = 0.5 + 0.5 * math.sin(tick_s * 5.0)
        outer = (44, int(170 + 60 * pulse), int(210 + 40 * pulse))
        inner = (180, 250, 255)
        pygame.draw.rect(self.screen, (26, 36, 54), rect.inflate(8, 8))
        pygame.draw.rect(self.screen, outer, rect)
        pygame.draw.rect(self.screen, inner, rect.inflate(-max(8, int(cw)), -max(8, int(ch))))

    def _draw_player(self, player: Player, layout: ArenaLayout, tick_s: float) -> None:
        cw = self.width / layout.cols
        ch = self.height / layout.rows
        cx = player.x * cw
        cy = player.y * ch
        rad_x = max(8, int(round(player.radius * cw)))
        rad_y = max(8, int(round(player.radius * ch)))

        # Animasi squash/stretch ringan sesuai status gerak.
        scale_x, scale_y = pose(player.anim_state, tick_s, player.landing, player.won)
        body_rect = pygame.Rect(0, 0, round(2 * rad_x * scale_x), round(2 * rad_y * scale_y))
        body_rect.midbottom = (round(cx), round(cy + rad_y))
        # Badan pixel-art sederhana dengan outline gelap agar kontras terhadap objek apapun.
        pygame.draw.rect(self.screen, (24, 24, 34), body_rect.inflate(4, 4))
        body_color = (255, 224, 84) if not player.won else WIN_COLOR
        pygame.draw.rect(self.screen, body_color, body_rect)
        # Kaki bergerak saat berlari.
        leg_shift = int(round(math.sin(tick_s * 18.0) * (rad_x * 0.35))) if player.anim_state == "run" else 0
        leg_w = max(4, rad_x // 2)
        leg_h = max(4, rad_y // 3)
        pygame.draw.rect(self.screen, (214, 128, 36), (int(cx - leg_w - 2 + leg_shift), body_rect.bottom - leg_h, leg_w, leg_h))
        pygame.draw.rect(self.screen, (214, 128, 36), (int(cx + 2 - leg_shift), body_rect.bottom - leg_h, leg_w, leg_h))
        # Mata menghadap arah gerak.
        eye_dir = 1 if player.facing >= 0 else -1
        eye_x = int(cx + eye_dir * (rad_x * 0.35))
        eye_y = body_rect.top + round(body_rect.height * 0.38)
        pygame.draw.rect(self.screen, (24, 24, 34), (eye_x - 3, eye_y - 3, 6, 6))

    def _draw_debug_overlay(
        self,
        player: Player,
        layout: ArenaLayout,
        stats: dict[str, Any],
    ) -> None:
        self.screen.blit(self._get_grid_overlay(layout.rows, layout.cols), (0, 0))
        cw = self.width / layout.cols
        ch = self.height / layout.rows

        # Lingkaran kolider SDF karakter.
        pygame.draw.circle(
            self.screen,
            CONTACT_COLOR,
            (int(round(player.x * cw)), int(round(player.y * ch))),
            int(round(player.radius * cw)),
            2,
        )
        # Titik kontak & vektor normal SDF terakhir.
        if player.last_contact_point is not None:
            px, py = player.last_contact_point
            nx, ny = player.last_contact_normal
            sp = (int(round(px * cw)), int(round(py * ch)))
            ep = (int(round((px + nx * 2.5) * cw)), int(round((py + ny * 2.5) * ch)))
            pygame.draw.circle(self.screen, CONTACT_COLOR, sp, 5)
            pygame.draw.line(self.screen, NORMAL_COLOR, sp, ep, 3)

        # Panel metrik kecil.
        lines = [
            f"DEBUG | Grid {layout.rows}x{layout.cols} (block={stats.get('block_size', 8)}) | Palet={stats.get('palette_size', 16)}",
            (
                f"FPS {stats.get('fps', 0.0):5.1f} | "
                f"vision {stats.get('vision_ms', 0.0):.2f}ms | "
                f"sample {stats.get('sample_ms', 0.0):.2f}ms | "
                f"quant {stats.get('quantize_ms', 0.0):.2f}ms | "
                f"sdf {stats.get('sdf_ms', 0.0):.2f}ms | "
                f"phys {stats.get('physics_ms', 0.0):.2f}ms | "
                f"draw {stats.get('draw_ms', 0.0):.2f}ms"
            ),
            f"Player ({player.x:.2f}, {player.y:.2f}) grounded={player.grounded} respawn={player.respawn_count}",
        ]
        self.screen.blit(self._debug_box, (12, 52))
        for i, line in enumerate(lines):
            self.screen.blit(self._fit_line(line, CONTACT_COLOR if i == 0 else TEXT_COLOR), (22, 58 + i * 21))

    def _fit_line(self, text, color, font=None):
        line = (font or self.font_sm).render(text, True, color)
        width = self.width - 40
        scale = min(1.0, width / max(1, line.get_width()), 21 / line.get_height())
        if scale < 1:
            return pygame.transform.smoothscale(line, (max(1, int(line.get_width() * scale)),
                                                       max(1, int(line.get_height() * scale))))
        return line

    def _draw_hud(self, player: Player, stats: dict[str, Any], status_text: str, error_text: str | None) -> None:
        # Bar atas & bawah ringkas (di-cache agar render cepat >= 30 FPS).
        self.screen.blit(self._top_bar, (0, 0))
        mode = stats.get("mode", "mock").upper()
        title = (
            f"PixelShift [{mode}]  |  "
            f"Blok: {stats.get('block_size', 8)}px  Palet: {stats.get('palette_size', 16)}  |  "
            f"FPS: {stats.get('fps', 0.0):.0f}"
        )
        self.screen.blit(self._fit_line(title, TEXT_COLOR), (16, 3 if status_text else 14))
        if status_text:
            self.screen.blit(self._fit_line(status_text, WARN_COLOR), (16, 26))

        self.screen.blit(self._bot_bar, (0, self.height - 32))

        if error_text:
            overlay = pygame.Surface((self.width - 160, 120), pygame.SRCALPHA)
            overlay.fill((64, 18, 18, 235))
            self.screen.blit(overlay, (80, self.height // 2 - 60))
            msg = self.font_md.render("KENDALA KAMERA", True, ERR_COLOR)
            sub = self.font_sm.render(error_text, True, TEXT_COLOR)
            self.screen.blit(msg, (self.width // 2 - msg.get_width() // 2, self.height // 2 - 36))
            self.screen.blit(sub, (self.width // 2 - sub.get_width() // 2, self.height // 2 + 6))
        elif player.won:
            overlay = pygame.Surface((560, 140), pygame.SRCALPHA)
            overlay.fill((14, 48, 30, 235))
            self.screen.blit(overlay, (self.width // 2 - 280, self.height // 2 - 70))
            msg = self.font_lg.render("MENANG!", True, WIN_COLOR)
            sub = self.font_md.render("Tekan R untuk mengulang level", True, TEXT_COLOR)
            self.screen.blit(msg, (self.width // 2 - msg.get_width() // 2, self.height // 2 - 50))
            self.screen.blit(sub, (self.width // 2 - sub.get_width() // 2, self.height // 2 + 12))

    def _draw_camera_preview(
        self,
        camera_frame: np.ndarray,
        full: bool = False,
        top_offset: int = 56,
    ) -> None:
        """Pratinjau kamera (penuh saat belum kalibrasi, atau PiP kecil di pojok)."""
        h, w = camera_frame.shape[:2]
        cam_surf = pygame.image.frombuffer(camera_frame.tobytes(), (w, h), "RGB")
        if full:
            scaled = pygame.transform.scale(cam_surf, (self.width, self.height))
            self.screen.blit(scaled, (0, 0))
            dim = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
            dim.fill((18, 24, 38, 120))
            self.screen.blit(dim, (0, 0))
        else:
            pip_w = max(160, self.width // 6)
            pip_h = int(pip_w * 3 // 4)
            pip = pygame.transform.scale(cam_surf, (pip_w, pip_h))
            x = self.width - pip_w - 14
            y = top_offset
            pygame.draw.rect(self.screen, (240, 244, 250), (x - 2, y - 2, pip_w + 4, pip_h + 4))
            self.screen.blit(pip, (x, y))

    def render(
        self,
        pixel_frame: np.ndarray,
        pixel_mask: np.ndarray,
        terrain_mask: np.ndarray,
        player: Player,
        layout: ArenaLayout,
        stats: dict[str, Any] | None = None,
        show_debug: bool = False,
        status_text: str = "",
        error_text: str | None = None,
        tick_s: float | None = None,
        flip: bool = True,
        camera_frame: np.ndarray | None = None,
        show_full_preview: bool = False,
        show_pip_preview: bool = False,
    ) -> float:
        """Render satu frame lengkap dan kembalikan waktu draw dalam milidetik."""
        t0 = time.perf_counter()
        stats = stats or {}
        now = time.perf_counter() if tick_s is None else tick_s

        if show_full_preview and camera_frame is not None:
            self._draw_camera_preview(camera_frame, full=True)
        else:
            self.screen.blit(self._bg_surface, (0, 0))
        self._draw_world_blocks(pixel_frame, pixel_mask, terrain_mask)
        self._draw_portal(layout, now)
        self._draw_player(player, layout, now)
        if show_pip_preview and not show_full_preview and camera_frame is not None:
            # Geser PiP ke bawah debug_box saat overlay debug (G) aktif agar tidak tertutup.
            self._draw_camera_preview(camera_frame, full=False, top_offset=132 if show_debug else 56)
        if show_debug:
            self._draw_debug_overlay(player, layout, stats)
        self._draw_hud(player, stats, status_text, error_text)

        if flip and not self.headless:
            pygame.display.flip()
        return (time.perf_counter() - t0) * 1000.0

    def save_screenshot(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        pygame.image.save(self.screen, str(out))
        return out

    def close(self) -> None:
        pygame.quit()
