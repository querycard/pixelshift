"""P3 & P4 (WBS 4.2, 4.3, 5.3) | Fisika karakter, kontak SDF, lompatan, portal, dan respawn."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config import (
    GRAVITY_REF,
    JUMP_SPEED_REF,
    MAX_DT,
    MOVE_SPEED_REF,
    REF_GRID_COLS,
    REF_GRID_ROWS,
)
from game.arena import ArenaLayout
from game.sdf import sample_gradient, sample_sdf


@dataclass
class Player:
    """Status karakter dalam satuan sel grid aktif."""

    x: float
    y: float
    radius: float
    vx: float = 0.0
    vy: float = 0.0
    grounded: bool = False
    facing: int = 1
    anim_state: str = "idle"
    won: bool = False
    respawn_count: int = 0
    last_contact_point: tuple[float, float] | None = None
    last_contact_normal: tuple[float, float] = (0.0, -1.0)
    landing: float = 0.0
    jump_buffer: float = 0.0


class PlayerPhysics:
    """Solver gerak dan respons kontak berbasis SDF 2D."""

    def __init__(self, layout: ArenaLayout) -> None:
        self.layout = layout
        self.sx = layout.cols / REF_GRID_COLS
        self.sy = layout.rows / REF_GRID_ROWS
        self.gravity = GRAVITY_REF * self.sy
        self.move_speed = MOVE_SPEED_REF * self.sx
        self.jump_speed = JUMP_SPEED_REF * self.sy

    def update_layout(self, layout: ArenaLayout) -> None:
        self.layout = layout
        self.sx = layout.cols / REF_GRID_COLS
        self.sy = layout.rows / REF_GRID_ROWS
        self.gravity = GRAVITY_REF * self.sy
        self.move_speed = MOVE_SPEED_REF * self.sx
        self.jump_speed = JUMP_SPEED_REF * self.sy

    def spawn_player(self, respawn_count: int = 0) -> Player:
        x, y = self.layout.spawn_pos
        return Player(
            x=x,
            y=y,
            radius=self.layout.player_radius,
            respawn_count=respawn_count,
        )

    def reset_player(self, player: Player, keep_respawn_count: bool = False) -> None:
        x, y = self.layout.spawn_pos
        player.x = x
        player.y = y
        player.radius = self.layout.player_radius
        player.vx = 0.0
        player.vy = 0.0
        player.grounded = False
        player.facing = 1
        player.anim_state = "idle"
        player.won = False
        player.landing = player.jump_buffer = 0.0
        player.last_contact_point = None
        player.last_contact_normal = (0.0, -1.0)
        if not keep_respawn_count:
            player.respawn_count = 0

    def step(
        self,
        player: Player,
        sdf: np.ndarray,
        dt: float,
        move_input: float,
        jump_pressed: bool,
    ) -> None:
        """Majukan simulasi satu frame dengan sub-stepping dan koreksi penetrasi SDF."""
        if player.won:
            player.anim_state = "idle"
            return

        dt = max(0.0, min(MAX_DT, float(dt)))
        if dt == 0.0:
            return

        # Input horizontal.
        player.vx = float(move_input) * self.move_speed
        if move_input > 0:
            player.facing = 1
        elif move_input < 0:
            player.facing = -1

        # Lompatan hanya aktif saat berpijak (tidak ada double jump di udara).
        was_grounded = player.grounded
        impact_speed = player.vy
        player.landing = max(0.0, player.landing - dt)
        if jump_pressed:
            player.jump_buffer = 0.10
        if player.jump_buffer > 0 and player.grounded:
            player.jump_buffer = player.landing = 0.0
            player.vy = -self.jump_speed
            player.grounded = False

        # Sub-stepping menjaga tidak tembus saat jatuh cepat atau blok tipis (block=16).
        player.jump_buffer = max(0.0, player.jump_buffer - dt)
        substeps = 4
        sub_dt = dt / substeps
        contact_found = False
        player.last_contact_point = None

        for _ in range(substeps):
            # Only the final substep determines support after leaving a ledge.
            contact_found = False
            player.last_contact_point = None
            player.vy = min(self.gravity * 1.4, player.vy + self.gravity * sub_dt)
            player.x += player.vx * sub_dt
            player.y += player.vy * sub_dt

            # Jaga batas kiri & kanan layar.
            player.x = max(player.radius, min(self.layout.cols - player.radius, player.x))

            # Koreksi penetrasi SDF iteratif sepanjang gradien menuju ruang kosong.
            for _it in range(4):
                dist = sample_sdf(sdf, player.x, player.y)
                if dist < player.radius:
                    nx, ny = sample_gradient(sdf, player.x, player.y)
                    pen = player.radius - dist
                    player.x += nx * pen
                    player.y += ny * pen
                    vn = player.vx * nx + player.vy * ny
                    if vn < 0.0:
                        player.vx -= vn * nx
                        player.vy -= vn * ny
                    player.last_contact_point = (player.x - nx * player.radius, player.y - ny * player.radius)
                    player.last_contact_normal = (nx, ny)
                    if ny < -0.45:
                        contact_found = True
                        # Redam kecepatan vertikal mikro agar diam 5 detik stabil tanpa jitter.
                        if player.vy > 0.0 and ny < -0.98:
                            player.vy = 0.0
                else:
                    break

        # Probe tipis tepat di bawah kaki agar status grounded tidak berkedip saat diam di alas datar.
        if not contact_found and player.vy >= 0.0:
            probe_y = player.y + 0.14 * self.sy
            probe_dist = sample_sdf(sdf, player.x, probe_y)
            if probe_dist < player.radius:
                nx, ny = sample_gradient(sdf, player.x, probe_y)
                if ny < -0.45:
                    contact_found = True
                    player.last_contact_point = (player.x - nx * player.radius, player.y - ny * player.radius)
                    player.last_contact_normal = (nx, ny)

        player.grounded = contact_found
        if contact_found and not was_grounded and impact_speed > 3 * self.sy:
            player.landing = 0.14

        # Status animasi sederhana.
        if not player.grounded:
            player.anim_state = "jump" if player.vy < 0 else "fall"
        elif abs(player.vx) > 0.5:
            player.anim_state = "run"
        else:
            player.anim_state = "idle"

        # Cek portal kemenangan.
        if self.layout.portal_overlaps(player.x, player.y, player.radius):
            player.won = True
            player.vx = 0.0
            player.vy = 0.0
            player.anim_state = "idle"
            return

        # Cek jatuh keluar layar -> respawn ke titik awal.
        if player.y > self.layout.rows + player.radius * 2.5:
            player.respawn_count += 1
            self.reset_player(player, keep_respawn_count=True)
