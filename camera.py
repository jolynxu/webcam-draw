"""A gently moving camera looking slightly down on the scene.

World units: 1 unit = one character row (14 px). Characters are 8 px wide, so one unit
across is 1.75 columns. y is up, the tree stands on the axis at the origin, and +z points
away from the viewer.

The camera orbits the tree's axis. Moving a hand towards an edge of the webcam picture
sets a target, and the camera eases there on a critically damped spring, so it never jerks.
"""

from __future__ import annotations

import math

import numpy as np

COL_PER_UNIT = 1.75


def _smoothstep(a: float, b: float, x: float) -> float:
    t = min(1.0, max(0.0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)


class Camera:
    BASE_PITCH = 0.40          # radians looking down: a slightly overhead view
    YAW_RANGE = 0.24           # how far it orbits with a hand right at the edge
    PITCH_RANGE = 0.07
    STIFFNESS = 6.5            # spring rate (1/s): ~0.5 s to settle
    SKY_SHIFT = 46.0           # px the far backdrop slides at full yaw
    SKY_LIFT = 16.0            # px it slides up/down at full pitch

    def __init__(self, anchor: tuple[float, float], scale: float = 1.0, distance: float = 150.0,
                 look_y: float = 17.0):
        self.anchor = anchor               # (col, row) where the world origin appears
        self.scale = scale
        self.D = distance
        self.look_y = look_y
        self.yaw = self.pitch_off = 0.0
        self.vyaw = self.vpitch = 0.0
        self.tx = self.ty = 0.0
        self.version = 0
        self._last = (0.0, 0.0)
        self._t = 0.0
        # Screen position of the look-at point, fixed so the camera orbits around it.
        self.ct, self.rt = 0.0, 0.0
        c0, r0, _ = self.project(np.zeros((1, 3), np.float32))
        self.ct, self.rt = anchor[0] - float(c0[0]), anchor[1] - float(r0[0])
        # Which way the backdrop slides for +yaw: opposite to the front of the tree.
        front = np.array([[0.0, look_y, -10.0]], np.float32)
        a = self.project(front, yaw=0.05)[0][0] - self.project(front, yaw=0.0)[0][0]
        self.sky_dir = 1.0 if a < 0 else -1.0

    @property
    def pitch(self) -> float:
        return self.BASE_PITCH + self.pitch_off

    def set_target(self, ex: float, ey: float) -> None:
        """ex, ey in -1..1: where the hand is pushing (0 = centre)."""
        self.tx = max(-1.0, min(1.0, ex))
        self.ty = max(-1.0, min(1.0, ey))

    def recenter(self) -> None:
        self.tx = self.ty = 0.0

    def update(self, t: float, dt: float) -> None:
        self._t = t
        # A tiny idle drift keeps the view alive even when nobody is steering.
        gy = self.tx * self.YAW_RANGE + 0.012 * math.sin(t * 0.23)
        gp = self.ty * self.PITCH_RANGE + 0.007 * math.sin(t * 0.17 + 1.0)
        w = self.STIFFNESS
        for _ in range(2):                                 # two half steps: stable at low fps
            h = dt / 2
            self.vyaw += (w * w * (gy - self.yaw) - 2 * w * self.vyaw) * h
            self.vpitch += (w * w * (gp - self.pitch_off) - 2 * w * self.vpitch) * h
            self.yaw += self.vyaw * h
            self.pitch_off += self.vpitch * h
        if abs(self.yaw - self._last[0]) > 1e-3 or abs(self.pitch_off - self._last[1]) > 1e-3:
            self._last = (self.yaw, self.pitch_off)
            self.version += 1

    def project(self, P: np.ndarray, yaw: float | None = None, pitch: float | None = None):
        """World points (n, 3) -> (col, row, depth) float arrays."""
        yaw = self._last[0] if yaw is None else yaw
        p = (self.BASE_PITCH + self._last[1]) if pitch is None else pitch
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(p), math.sin(p)
        qx, qy, qz = P[:, 0], P[:, 1] - self.look_y, P[:, 2]
        x1 = cy * qx - sy * qz
        z1 = sy * qx + cy * qz
        depth = self.D - qy * sp + z1 * cp
        up = qy * cp + z1 * sp
        f = self.D * self.scale / depth
        return self.ct + COL_PER_UNIT * x1 * f, self.rt - up * f, depth

    # ------------------------------------------------------------ backdrop parallax

    def yaw_n(self) -> float:
        return self._last[0] / self.YAW_RANGE

    def pitch_n(self) -> float:
        return self._last[1] / self.PITCH_RANGE

    def sky_offset(self) -> tuple[float, float]:
        """Pixel offset of far things (sky, mountains) right now."""
        return self.sky_dir * self.SKY_SHIFT * self.yaw_n(), -self.SKY_LIFT * self.pitch_n()

    def row_shift(self, height_px: int, horizon_px: float, base_px: float, cell_h: int):
        """Per pixel row (dx, dy) for the backdrop: the sky and horizon slide by the full
        far offset, the ground plane less and less towards the tree's foot (which the
        camera orbits around, so it stays put) and the opposite way in front of it."""
        y = np.arange(height_px, dtype=np.float32)
        k = np.clip(1.0 - (y - horizon_px) / max(1.0, base_px - horizon_px), -1.5, 1.0)
        sx, sy = self.sky_offset()
        # The tree's foot does move up/down as the camera tilts; the ground goes with it.
        _, r0, _ = self.project(np.zeros((1, 3), np.float32))
        base_dy = (float(r0[0]) - self.anchor[1]) * cell_h
        dx = sx * k
        dy = sy * k + base_dy * (1.0 - k)
        return dx.astype(np.float32), dy.astype(np.float32)


def edge_target(points: list[tuple[float, float]], w: int, h: int) -> tuple[float, float]:
    """Mean hand position -> camera target. Only the outer part of the picture steers:
    the middle is a dead zone, so twirling and snapping don't wobble the view."""
    if not points:
        return 0.0, 0.0
    x = sum(p[0] for p in points) / len(points) / w * 2 - 1
    y = sum(p[1] for p in points) / len(points) / h * 2 - 1
    ex = math.copysign(_smoothstep(0.38, 0.9, abs(x)), x)
    ey = math.copysign(_smoothstep(0.42, 0.92, abs(y)), y)
    return ex, ey
