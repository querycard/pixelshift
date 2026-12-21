"""Pose visual relatif terhadap hitbox. Waktu dalam detik."""
from math import sin


def pose(state: str, t: float, landing: float, won: bool) -> tuple[float, float]:
    """Return horizontal and vertical scale without changing collision radius."""
    if won:
        return 1.0, 1.05 + 0.06 * sin(10 * t)
    if state == "jump":
        return 0.88, 1.14
    if state == "fall":
        return 1.07, 0.94
    if landing > 0:
        squash = 0.22 * min(1.0, landing / 0.14) ** 2
        return 1 + squash, 1 - squash
    if state == "run":
        return 1.0, 1 + 0.055 * sin(18 * t)
    return 1.0, 1 + 0.035 * sin(4 * t)
