"""The ASCII Christmas scene: night scenery, tree, lights, ornaments, star, presents
(delivered by Santa's sleigh), snow.

Seen from slightly above: the tree is a 3D model (tree3d.py) drawn through a gently
orbiting camera (camera.py), standing on a snowy plain that stretches to the mountains.
The plain, mountains and sky are a pre-rendered backdrop that slides with parallax as
the camera moves.

It starts black. Twirling grows the tree: its characters swirl in on a vortex and land
from the ground up, the night fades in, and further twirling lights it from the top down.
The tree turns slowly on its own like a turntable; twirling spins it faster, in the
twirl's direction, and it coasts back down.

Most things live on a character grid (rows x cols): `Scene.update(t)` advances the
animation and `Scene.draw(grid)` paints the grid. Things in motion (the flying tree
characters, the vortex, sparks) are free-moving sprites from `Scene.sprites()`, so they
glide pixel by pixel instead of hopping cell to cell. Gestures call `add_twirl`,
`pop_star`, `spawn_present`, `snow` and `dismantle`. Moments worth a sound effect are
queued as events; the main loop collects them with `drain_events()`.
"""

from __future__ import annotations

import colorsys
import math
import random
from dataclasses import dataclass, field

import cv2
import numpy as np

from ascii_render import FIRST, N_GLYPHS, Grid, Sprites, _add_glow, shift_rows
from camera import COL_PER_UNIT, Camera
from tree3d import K_HEM, K_RIM, K_SOIL, SX, SY, TreeModel, line_glyphs, visible


def rgb(r: float, g: float, b: float) -> tuple[float, float, float]:
    """Colours are written as RGB for readability but stored BGR for OpenCV."""
    return (float(b), float(g), float(r))


def scale(color, k: float):
    return (color[0] * k, color[1] * k, color[2] * k)


def mix(a, b, k: float):
    return (a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k, a[2] + (b[2] - a[2]) * k)


def _smootherstep(x):
    return x * x * x * (x * (x * 6 - 15) + 10)


def _gidx(chars: str) -> np.ndarray:
    return np.array([ord(ch) - FIRST for ch in chars], np.intp)


def _line_glyph(deg: float) -> str:
    """The ASCII character closest to a line at `deg` degrees (screen coords, y down)."""
    d = deg % 180
    if d < 22.5 or d >= 157.5:
        return "-"
    if d < 67.5:
        return "\\"
    if d < 112.5:
        return "|"
    return "/"


def _hash01(*xs: int) -> float:
    """Cheap deterministic pseudo-random number in [0, 1) for per-cell effects."""
    h = 2166136261
    for x in xs:
        h = ((h ^ (x & 0xFFFFFFFF)) * 16777619) & 0xFFFFFFFF
    return h / 2 ** 32


# ---------------------------------------------------------------- palette
GREENS = [rgb(10, 54, 42), rgb(18, 84, 48), rgb(30, 120, 56), rgb(46, 156, 62),
          rgb(80, 192, 72), rgb(164, 228, 104)]
BARK = [rgb(70, 40, 18), rgb(112, 70, 34), rgb(152, 100, 54)]
WOOD = [rgb(110, 62, 28), rgb(160, 100, 52), rgb(200, 140, 80)]
METAL = rgb(150, 158, 172)
GOLD = rgb(255, 196, 60)
GOLD_DIM = rgb(190, 128, 32)
STAR_CORE = rgb(255, 248, 210)
WHITE = rgb(255, 250, 240)
SNOW = rgb(232, 240, 255)
RED = rgb(232, 40, 52)
WIRE = rgb(34, 64, 44)
LIGHT_COLORS = [rgb(255, 54, 54), rgb(255, 190, 30), rgb(60, 140, 255),
                rgb(255, 80, 214), rgb(40, 230, 230), rgb(110, 255, 100)]
BAUBLE_COLORS = [rgb(226, 36, 48), rgb(56, 108, 244), rgb(192, 72, 226),
                 rgb(222, 226, 242), rgb(255, 186, 44), rgb(36, 196, 176)]
SKY_STAR = rgb(200, 215, 255)
MOON = rgb(255, 240, 196)
HILL_FAR = rgb(58, 70, 104)
HILL_MID = rgb(104, 120, 156)
GROUND = rgb(170, 186, 214)
PINE_FAR = rgb(30, 60, 70)
PINE_MID = rgb(36, 82, 78)
SNOWFIELD = rgb(150, 178, 235)

MINT = rgb(150, 255, 200)
SPARK_COLORS = np.array([MINT, GOLD, WHITE, rgb(190, 255, 120)], np.float32)


PRESENT_STYLES = [  # box, ribbon, wrapping-paper pattern
    (rgb(214, 40, 52), rgb(255, 206, 72), "stripes"),
    (rgb(38, 164, 72), rgb(236, 50, 50), "dots"),
    (rgb(62, 112, 232), rgb(220, 228, 244), "stars"),
    (rgb(162, 72, 214), rgb(255, 202, 72), "checks"),
    (rgb(236, 236, 244), rgb(222, 40, 52), "stripes"),
    (rgb(240, 176, 40), rgb(36, 150, 70), "dots"),
    (rgb(28, 120, 120), rgb(255, 120, 160), "checks"),
]
# front width (odd), front rows, depth (how far the lid and right side recede)
PRESENT_SIZES = [(9, 3, 2), (11, 3, 2), (11, 4, 2), (13, 4, 3), (15, 4, 3), (7, 3, 2), (17, 2, 3), (9, 4, 2)]
BOW_FRAMES = ["(\\o/)", "<\\o/>"]

# Santa's sleigh and reindeer, drawn facing right as (text, paint) rows: each paint letter
# picks a colour, and the capitals (the hull, the sack) have a solid background so they read
# as solid objects. Mirrored to fly left.
SANTA_PAL = {  # letter: (colour, background or None, bold)
    "r": (rgb(225, 40, 48), None, True),                 # coat and hat
    "w": (rgb(245, 245, 250), None, True),               # fur trim, pom
    "W": (rgb(250, 250, 255), rgb(150, 18, 26), True),   # beard, over the red coat
    "s": (rgb(255, 200, 170), None, False),              # face
    "k": (rgb(70, 50, 50), None, True),                  # eyes
    "b": (rgb(190, 140, 80), None, False),               # sack outline
    "B": (rgb(225, 180, 120), rgb(120, 80, 44), False),  # sack
    "G": (rgb(255, 214, 100), rgb(130, 20, 28), True),   # hull and its gold trim
    "R": (rgb(255, 120, 110), rgb(150, 18, 26), True),   # hull
    "m": (rgb(205, 215, 235), None, True),               # runner
    "d": (rgb(176, 112, 62), None, True),                # reindeer
    "a": (rgb(225, 200, 150), None, False),              # antlers
    "e": (rgb(50, 36, 30), None, True),                  # eye
    "j": (rgb(255, 210, 70), None, True),                # harness bell
}
SLEIGH_ART = [
    (r"         ,*      ", r"         ww      "),
    (r"  .--.  /rr\     ", r"  bbbb  rrrr     "),
    (r" (:#::){wwww}    ", r" bBBBBbwwwwww    "),
    (r" |::#:|(o_o)rr   ", r" bBBBBbsksksrr   "),
    (r"_|____|_\ww/_\_) ", r"GGGGGGGGWWWWGGGm "),
    (r"\_____________/  ", r"GRRRRRRRRRRRRRG  "),
    (r" `-.__________.-'", r" mmmmmmmmmmmmmmmm"),
]
REINDEER_ART = [   # two gallop frames: legs stretched, legs tucked
    [(r"    \\// ", r"    aaaa "),
     (r"  ,__/'o>", r"  dddddedd"),
     (r"~(_o__)  ", r"dddjddd  "),
     (r" //  \\  ", r" dd  dd  ")],
    [(r"    \\// ", r"    aaaa "),
     (r"  ,__/'o>", r"  dddddedd"),
     (r"~(_o__)  ", r"dddjddd  "),
     (r"  \\//   ", r"  dddd   ")],
]
SACK_DC = 4.0          # the sack's middle, in columns from the sleigh's left: presents drop from here
TEAM_GAP = 19          # first pair of reindeer, columns ahead of the sleigh's left edge
PAIR_SPACING = 12
PAIR_W = 11
MIRROR = str.maketrans("/\\()<>{}[]`'", "\\/)(><}{][`'"[:10] + "'`")

# The star is a beveled five-pointed star, rasterised each frame: facet colours from a
# deep amber (facing away from the light) through gold to pale gold (facing it).
STAR_DARK = rgb(150, 72, 8)
STAR_MID = rgb(255, 178, 40)
STAR_LIGHT = rgb(255, 244, 190)

MOON_ART = [
    "     .-'''-.",
    "   .'@@@.-'",
    "  /@@@@/",
    " |@@@@|",
    " |@@@@|",
    " |@@@@|",
    "  \\@@@@\\",
    "   '.@@@'-.",
    "     '-...-'",
]


# ---------------------------------------------------------------- data
@dataclass
class Item:
    """A light bulb, a bit of wire, tinsel or a fairy sparkle, revealed by twirl progress."""
    r: int
    c: int
    ch: str
    color: tuple
    threshold: float
    kind: str
    u: float = 0.0
    seq: int = 0
    phase: float = 0.0
    speed: float = 0.0
    shown_at: float | None = None
    vis: bool = False         # in front of the tree from where the camera is now
    vk: float = 0.0           # ...smoothed, so it fades as it comes round the edge
    front: float = 0.0        # target for vk: facing us, and not hidden
    x: float = 0.0            # exact projected position (cells), for its halo sprite
    y: float = 0.0


@dataclass
class Ornament:
    r: int
    c: int
    kind: str                 # bauble / small / cane / bow / ginger
    color: tuple
    threshold: float
    phase: float
    period: float
    shown_at: float | None = None
    vis: bool = False
    vk: float = 0.0
    front: float = 0.0
    x: float = 0.0
    y: float = 0.0
    swing: float = 0.0        # pendulum angle (rad), pushed about by the tree's spin
    swing_v: float = 0.0


@dataclass
class Present:
    w: int
    h: int
    row: int                  # target top row (lid/bow row)
    col: int                  # target left column
    style: tuple
    x: float
    y: float
    phase: float
    vy: float = 0.0
    vx: float = 0.0
    landed_at: float | None = None    # first touchdown
    resting: bool = False             # done bouncing (it may still ride a moving base)
    base: "Present | None" = None
    has_top: bool = False
    cells: list = field(default_factory=list)
    depth: int = 1
    bow_c: int = 0            # column of the bow's knot
    sprite: tuple = ()        # (dr, dc, glyph idx, colours) arrays for drawing it in flight
    behind: bool = False      # on the far side of the tree (drawn before it)
    z: float = 0.0            # its depth on the ground (for draw order)
    bounce_t: float = -10.0   # last time it hit the ground (for the squash)
    impact: float = 0.0
    held: bool = False        # still in Santa's sack: its spot is reserved, it isn't drawn


@dataclass
class Particle:
    x: float
    y: float
    vx: float
    vy: float
    life: float
    max_life: float
    color: tuple


@dataclass
class Flake:
    x: float
    y: float
    vy: float
    phase: float
    layer: int                # 0 far, 1 mid, 2 near
    bright: float
    land: float = 0.0         # the row where it reaches the ground (deeper = higher up)


@dataclass
class Sleigh:
    """One pass of Santa's sleigh across the sky. `x` is the sack's column (where presents
    drop from); everything else is laid out ahead of it in the direction of flight."""
    dir: int                  # +1 flying right, -1 left
    x: float
    drops: list               # [present, column to let go of it at]
    dips: list                # where the flight path swoops down (one per drop)
    phase: float


@dataclass
class Meteor:
    x: float
    y: float
    vx: float
    vy: float
    t0: float
    life: float


class Scene:
    MAX_PRESENTS = 16
    MAX_FLAKES = 650
    GRAVITY = 70.0         # rows / s^2 for falling presents
    SLEIGH_SPEED = 55.0    # cols / s
    SLEIGH_Y0 = 3.0        # the sleigh's cruising height (top row)
    SLEIGH_DIP = 5.0       # how far it swoops down to drop a present
    DROP_TOSS = -4.0       # rows / s: the present is tossed up a little as it leaves the sack
    BOUNCE = 0.34          # fraction of speed kept on each bounce
    MODE_PERIOD = 12.0
    MODES = ("twinkle", "chase", "alternate", "wave")
    COMMIT = 0.13          # twirl progress (~half a circle) that sets the tree growing
    BUILD_RATE = 0.40      # build units per second: the whole swirl-in takes ~2.5 s
    UNBUILD_RATE = 0.9
    FLIGHT = 0.30          # build units each character spends flying in
    LIGHT_RATE = 0.35      # max lights progress per second: the cascade stays smooth
    TREE_SNOW_MAX = 0.38   # snow on the branches tops out with the tips white, the inside green
    IDLE_SPIN = 2 * math.pi / 45      # rad/s: the turntable, once round in ~45 s
    MAX_SPIN = 3.5                    # rad/s: twirling can't spin it faster than this
    SPIN_FRICTION = 1.6               # s: how long a spin takes to coast back to idle

    def __init__(self, rows: int, cols: int, seed: int = 7):
        self.R, self.C = rows, cols
        self.seed = seed
        self.rng = random.Random(seed)
        self.cx = cols // 2
        self.horizon = int(round(rows * 0.31))        # where the snowy plain meets the mountains
        self.base_row = rows - 6.5                    # the tree's foot (world origin) on screen
        self.ground = int(self.base_row)
        self.model = TreeModel(seed=seed)
        self.H = self.model.H
        self.camera = Camera((self.cx, self.base_row), 1.12 * rows / 64, look_y=20.0)
        self.now = 0.0
        self.events: list[tuple[str, dict]] = []
        self.raster = None
        self.fl_key = None
        self.tree_angle = 0.0             # how far the tree has turned about its axis
        self.spin_vel = 0.0               # rad/s
        self._spin_q = 0.0
        self._bd_key = None
        self._bd_shift = None
        self._bd_img = None
        rng = np.random.default_rng(seed + 5)
        self.sj = rng.random((5, self.model.n)).astype(np.float32)     # per-sample jitter
        self._build_backdrop()
        self._build_decorations()
        self._build_events()
        self._refresh_view()
        self.reset()

    # ================================================================ build

    def _layer(self):
        R, C = self.R, self.C
        return np.zeros((R, C), np.uint8), np.zeros((R, C, 3), np.float32), np.zeros((R, C), bool)

    def _build_backdrop(self) -> None:
        """The world around the tree: sky with a crescent moon, a mountain range, a line of
        far pines, and a moonlit snowy plain seen from above, with little pines, snow
        mounds and a sled track on it. Stored as cell layers; `backdrop()` renders them."""
        R, C, rng = self.R, self.C, random.Random(self.seed + 2)
        hz = self.horizon
        chars, colors, mask = self._layer()
        bg = np.zeros((R, C, 3), np.float32)
        bold = np.zeros((R, C), bool)
        glow = np.zeros((R, C, 3), np.float32)
        ground = np.zeros((R, C), bool)

        def put(r, c, ch, color, back=None, b=False):
            if 0 <= r < R and 0 <= c < C:
                chars[r, c] = ord(ch) - FIRST
                colors[r, c] = color
                mask[r, c] = True
                bold[r, c] = b
                if back is not None:
                    bg[r, c] = back

        # Mountains: a far range with snowy peaks, then nearer rolling hills at the horizon.
        far = [hz - 7 + 3.2 * math.sin(c * 0.043 + 0.5) + 1.6 * math.sin(c * 0.107 + 2.1)
               + 1.3 * abs(math.sin(c * 0.19 + 1.3)) for c in range(C)]
        mid = [hz - 1.5 + 1.1 * math.sin(c * 0.066 + 3.0) + 0.6 * math.sin(c * 0.17 + 0.7) for c in range(C)]
        self.far_ridge = far
        for ridge, bottom, color, fill_k, cap in ((far, mid, HILL_FAR, 0.15, 0.55), (mid, None, SNOWFIELD, 0.17, 0.4)):
            for c in range(C):
                rr = int(round(ridge[c]))
                slope = ridge[min(C - 1, c + 1)] - ridge[max(0, c - 1)]
                ch = "/" if slope < -0.45 else ("\\" if slope > 0.45 else ("^" if ridge[c] < ridge[max(0, c - 1)] and ridge[c] <= ridge[min(C - 1, c + 1)] else "_"))
                put(rr, c, ch, mix(scale(color, 0.9), SNOW, cap), scale(color, fill_k * 1.4), True)
                end = int(round(bottom[c])) if bottom else hz + 1
                for r in range(rr + 1, end + 1):
                    k = fill_k * (1.0 - 0.25 * (r - rr) / max(1, end - rr))
                    tex = rng.random() < 0.07
                    put(r, c, rng.choice(":.'") if tex else " ", scale(color, 0.5), scale(color, k))

        # Far pine line along the hills.
        for c in range(1, C - 1):
            if rng.random() < 0.35:
                r = int(round(mid[c]))
                tall = rng.random() < 0.4
                put(r, c, "^" if not tall else "A", PINE_MID, scale(PINE_FAR, 0.5), True)
                if tall:
                    put(r - 1, c, "^", mix(PINE_MID, SNOW, 0.35), None, True)

        # The snowy plain. Cells get a solid, moonlit snow colour (brighter in the distance
        # and towards the moon) with sparse texture that's finer far away.
        for r in range(hz, R):
            for c in range(C):
                if mask[r, c] and not (r > mid[c] + 1):
                    continue
                if r <= mid[c]:
                    continue
                q = (r - hz) / max(1, R - hz)                  # 0 far .. 1 near
                sheen = 1.0 + 0.35 * (1 - c / C) * (1 - q)
                back = scale(SNOWFIELD, (0.19 - 0.08 * q) * sheen)
                ch, col = " ", scale(GROUND, 0.4)
                p = rng.random()
                if p < 0.05 + 0.07 * (1 - q):
                    ch = rng.choice(".-_" if q < 0.3 else (".~'" if q < 0.65 else ",~'."))
                    col = scale(GROUND, 0.30 + 0.25 * (1 - q))
                put(r, c, ch, col, back)
                ground[r, c] = True
        # Wind-carved streaks, longer close up.
        for _ in range(int(C * 0.5)):
            r = rng.randint(hz + 2, R - 1)
            q = (r - hz) / (R - hz)
            c0 = rng.randint(0, C - 1)
            for c in range(c0, min(C, c0 + int(2 + 7 * q))):
                if ground[r, c]:
                    put(r, c, "-" if q < 0.5 else "~", scale(GROUND, 0.36), None)

        # Shadow of the tree on the snow (the moon is up and to the left), and a contact
        # shadow right under the tub.
        cam, m = self.camera, self.model
        sx = COL_PER_UNIT * cam.scale
        yy, xx = np.mgrid[0:R, 0:C].astype(np.float32)
        br = self.base_row
        for cxo, rx, ry, k in ((6, m.R_HEM[-1] * m.H * sx * 0.95, 4.5, 0.55), (0, m.tub_r * sx + 4, 1.6, 0.45)):
            d = ((xx - self.cx - cxo) / rx) ** 2 + ((yy - br + 0.5) / ry) ** 2
            f = np.clip(1 - d, 0, 1) ** 0.7 * k
            bg[ground] *= (1 - f[ground])[:, None]
            colors[ground] *= (1 - f[ground])[:, None]

        # Little pines out on the plain, smaller further away, and snow mounds.
        clear = m.R_HEM[-1] * m.H * sx + 10

        def pine(base_r, c, size):
            shapes = {1: ["^", "|"], 2: [" ^ ", "/^\\", " | "],
                      3: ["  ^  ", " /^\\ ", "/^^^\\", "  |  "],
                      4: ["   ^   ", "  /^\\  ", " /^^^\\ ", "/^^^^^\\", "   |   "]}[size]
            hgt = len(shapes)
            for i, line in enumerate(shapes):
                for j, ch in enumerate(line):
                    if ch == " ":
                        continue
                    r, cc = base_r - hgt + 1 + i, c - len(line) // 2 + j
                    col = mix(PINE_MID, SNOW, 0.5) if i == 0 or (ch == "^" and rng.random() < 0.3) else (
                        BARK[1] if ch == "|" else scale(GREENS[2], 0.9))
                    put(r, cc, ch, col, scale(PINE_FAR, 0.7) if ch != "|" else None, True)
            for j in range(1, size + 2):                         # shadow off to the right
                if 0 <= base_r < R and 0 <= c + j < C and ground[base_r, c + j]:
                    bg[base_r, c + j] *= 0.85
        placed: list[tuple[int, int]] = []
        for _ in range(400):
            if len(placed) >= 22:
                break
            r = rng.randint(hz + 2, R - 4)
            c = rng.randint(4, C - 5)
            q = (r - hz) / (R - hz)
            if abs(c - self.cx) < clear * (0.6 + 0.5 * q) or any(abs(r - a) < 4 and abs(c - b) < 10 for a, b in placed):
                continue
            placed.append((r, c))
            pine(r, c, 1 if q < 0.15 else (2 if q < 0.45 else (3 if q < 0.75 else 4)))
        for _ in range(14):
            r = rng.randint(hz + 3, R - 3)
            c = rng.randint(3, C - 8)
            q = (r - hz) / (R - hz)
            if abs(c - self.cx) < clear:
                continue
            w = int(3 + 5 * q)
            for j in range(w):
                if ground[r, c + j]:
                    put(r, c + j, "." if j in (0, w - 1) else ("-" if q < 0.5 else "~"), scale(SNOW, 0.5))

        # A sled track curving in from the front left towards the tree.
        p0, p1, p2 = (R - 0.5, C * 0.10), (br + 1.5, C * 0.28), (br - 2.5, self.cx - clear - 2)
        prev = None
        track: dict[tuple[int, int], str] = {}
        for i in range(260):
            u = i / 259
            r = (1 - u) ** 2 * p0[0] + 2 * (1 - u) * u * p1[0] + u * u * p2[0]
            c = (1 - u) ** 2 * p0[1] + 2 * (1 - u) * u * p1[1] + u * u * p2[1]
            if prev is not None:
                deg = math.degrees(math.atan2((r - prev[0]) * 14, (c - prev[1]) * 8))
                q = (r - hz) / (R - hz)
                gap = 1.0 + 2.5 * q
                for off in (-gap / 2, gap / 2):
                    rr, cc = int(r - off * 0.3), int(round(c + off))
                    if 0 <= rr < R and 0 <= cc < C and ground[rr, cc]:
                        track[(rr, cc)] = _line_glyph(deg)
            prev = (r, c)
        for (rr, cc), ch in track.items():
            put(rr, cc, ch, scale(SNOW, 0.32), scale(bg[rr, cc], 0.82))

        # Crescent moon, upper left, with a soft glow.
        self.moon_cells = []
        mr, mc = 2, int(C * 0.11)
        for i, line in enumerate(MOON_ART):
            for j, ch in enumerate(line):
                if ch == " ":
                    continue
                if ch == "@":
                    k = 0.8 - 0.07 * max(0, j - line.index("@"))
                    ch = "@" if k > 0.65 else "%"
                    color = scale(MOON, k)
                else:
                    color = scale(MOON, 0.9)
                put(mr + i, mc + j, ch, color)
                glow[mr + i, mc + j] = scale(MOON, 0.06)
                self.moon_cells.append((mr + i, mc + j))
        self.bd = (chars, colors, bg, bold, glow, ground)

        # Twinkling sky stars (sprites, so they twinkle without redrawing the backdrop).
        self.sky = []
        for _ in range(int(R * C * 0.014)):
            r, c = rng.randint(0, R - 1), rng.randint(0, C - 1)
            if r >= far[c] - 1 or mask[max(0, r - 1):r + 2, max(0, c - 2):c + 3].any():
                continue
            ch = rng.choice("....''+*")
            self.sky.append((r, c, ch, rng.uniform(0, 6.28), rng.uniform(0.6, 2.5), rng.uniform(0.25, 0.7)))
        sky = np.array([(r, c, ord(ch) - FIRST, ph, sp, br_) for r, c, ch, ph, sp, br_ in self.sky], np.float32)
        self.sky_arr = sky
        self.meteor: Meteor | None = None
        self.next_meteor = rng.uniform(4, 10)

    def _backdrop_arrays(self, snow: float):
        """The backdrop cell layers with `snow` (0..1) of fresh snow on the plain."""
        chars, colors, bg, bold, glow, ground = self.bd
        if snow <= 0:
            return chars, colors, bg, bold, glow
        chars, colors, bg = chars.copy(), colors.copy(), bg.copy()
        k = min(1.0, snow)
        bg[ground] = bg[ground] * (1 + 0.5 * k) + np.array(scale(SNOW, 0.05 * k), np.float32)
        h = np.random.default_rng(self.seed + 31).random(chars.shape)
        fresh = ground & (h < 0.10 * k) & (chars == 0)
        chars[fresh] = np.where(h[fresh] < 0.05 * k, ord("~") - FIRST, ord(".") - FIRST)
        colors[fresh] = np.array(scale(SNOW, 0.55), np.float32)
        return chars, colors, bg, bold, glow

    def backdrop(self, atlas) -> np.ndarray | None:
        """The world behind the tree as an image (float32), slid for the camera's current
        position and faded by the night. None while the screen is still black."""
        night = _smootherstep(self.night)
        if night < 0.004:
            return None
        key = int(self.ground_snow * 20 + 1e-6)
        if key != self._bd_key:
            ch, co, bg, bold, glow = self._backdrop_arrays(key / 20)
            img = atlas.render(ch, co, bold, bg)
            _add_glow(img, glow, 1.0)
            self._bd_img, self._bd_key, self._bd_shift = img, key, None
        sk = (self.camera.version, key)
        if self._bd_shift is None or self._bd_shift[0] != sk:
            dx, dy = self.camera.row_shift(self.R * atlas.h, (self.horizon + 0.5) * atlas.h,
                                           self.base_row * atlas.h, atlas.h)
            self._bd_shift = (sk, shift_rows(self._bd_img, dx, dy))
        img = self._bd_shift[1]
        return img if night > 0.995 else cv2.multiply(img, night)

    def _thr(self, u: float) -> float:
        return 0.02 + 0.93 * u

    def _build_decorations(self) -> None:
        """Garlands, lights, ornaments and fairy sparkles: 3D points on and around the tree,
        projected each time the camera moves. Each is revealed when the lights progress
        reaches its threshold, which runs from the top of the tree to the bottom."""
        rng = random.Random(self.seed + 1)
        m = self.model
        turns = 3.3
        self.items: list[Item] = []
        P: list[np.ndarray] = []
        self.tinsel_idx: list[int] = []

        pts, us = m.garland(0.0, turns, 0.5, out=0.75, sag=1.1)
        for i, (p, u) in enumerate(zip(pts, us)):
            self.tinsel_idx.append(len(self.items))
            self.items.append(Item(0, 0, "~", GOLD if i % 2 else GOLD_DIM, self._thr(float(u)), "tinsel", float(u)))
            P.append(p)
        for k, phase in enumerate((2 * math.pi / 3, 4 * math.pi / 3)):
            pts, us = m.garland(phase, turns, 0.62, out=0.85, sag=0.9)
            if k == 0:
                self.comet_pts, self.comet_us = pts, [float(u) for u in us]
            for i, (p, u) in enumerate(zip(pts, us)):
                if i % 3 == 0:
                    seq = i // 3
                    color = LIGHT_COLORS[(seq + 3 * k) % len(LIGHT_COLORS)]
                    self.items.append(Item(0, 0, "o", color, self._thr(float(u)), "bulb", float(u), seq,
                                           rng.uniform(0, 2 * math.pi), rng.uniform(1.5, 4.0)))
                else:
                    self.items.append(Item(0, 0, ".", WIRE, self._thr(float(u)), "wire", float(u)))
                P.append(p)

        def row_u(y):                      # 0 at the tree top, 1 at the foliage bottom
            return min(1.0, max(0.0, (m.y_top - y) / m.H))

        fp, _ = m.surface_points(int(m.H * 3.2), self.seed + 6, 1.5, (0.2, 0.95))
        for p in fp:
            self.items.append(Item(0, 0, ".", WHITE, min(1.0, self._thr(row_u(p[1])) + rng.uniform(0.03, 0.1)),
                                   "fairy", phase=rng.uniform(0, 2 * math.pi), speed=rng.uniform(3.0, 7.0)))
            P.append(p)
        self.item_P = np.array(P, np.float32)

        # Ornaments: small multi-cell motifs hung on the branch tips all the way round.
        kinds = [("bauble", 0.5), ("small", 0.14), ("cane", 0.12), ("bow", 0.14), ("ginger", 0.10)]
        op, _ = m.surface_points(int(m.H * 2.6), self.seed + 4, 3.4, (0.4, 0.9))
        self.ornaments: list[Ornament] = []
        for p in op:
            kind = rng.choices([k for k, _ in kinds], [w for _, w in kinds])[0]
            color = {"cane": RED, "bow": RED, "ginger": rgb(196, 120, 60)}.get(kind) or rng.choice(BAUBLE_COLORS)
            self.ornaments.append(Ornament(0, 0, kind, color,
                                           min(1.0, self._thr(row_u(p[1])) + rng.uniform(0.02, 0.06)),
                                           rng.uniform(0, 6.28), rng.uniform(3.0, 7.0)))
        self.orn_P = np.array(op, np.float32).reshape(-1, 3)

    def _build_events(self) -> None:
        """When each tier locks in during the build (its last character lands), and the
        wind ribbons that orbit the tree while it forms."""
        m = self.model
        end = m.delay * (1.0 - self.FLIGHT) + self.FLIGHT
        self.tier_events = []
        for i in range(m.TIERS):
            sel = m.tier == i
            if sel.any():
                self.tier_events.append((float(end[sel].max()), i))
        self.tier_events.sort()
        rng = np.random.default_rng(self.seed + 8)
        n = 150
        self.ribbons = {
            "v": rng.random(n), "phase": rng.random(n) * 2 * math.pi, "speed": rng.uniform(0.7, 1.4, n),
            "extra": rng.uniform(1.2, 6.0, n), "rise": rng.uniform(0.02, 0.07, n),
            "color": SPARK_COLORS[rng.integers(0, len(SPARK_COLORS), n)],
        }

    def _tp(self, P: np.ndarray):
        """Project points fixed to the tree (it turns by tree_angle about its axis)."""
        return self.camera.project(P, yaw=self.camera._last[0] + self._spin_q)

    def _flying(self) -> bool:
        """Do tree characters need their flight paths (swirling in or out, or just landed)?"""
        if not hasattr(self, "build"):
            return True
        return not (self.built and self.built_at is not None and self.now - self.built_at > 0.4)

    def _refresh_view(self) -> None:
        """Re-project the tree and everything on it, if the camera or the tree has moved."""
        cam, m = self.camera, self.model
        self._spin_q = round(self.tree_angle / 0.0008) * 0.0008
        key = (cam.version, self._spin_q)
        if self.raster is not None and self.raster.version == key:
            if self._flying() and self.fl_key != key:
                self._build_fl()
            return
        R, C = self.R, self.C
        r = m.rasterize(cam, R, C, spin=self._spin_q)
        r.version = key
        self.raster = r
        chars, colors, mask = self._layer()
        bold = np.zeros((R, C), bool)
        chars[r.rr, r.cc] = r.chars % N_GLYPHS
        bold[r.rr, r.cc] = r.chars >= N_GLYPHS
        colors[r.rr, r.cc] = r.colors
        mask = r.mask
        self.tree, self.tree_bold = (chars, colors, mask), bold
        if not hasattr(self, "tree_wave"):
            rr, cc = np.mgrid[0:R, 0:C].astype(np.float32)
            self.tree_wave = (cc * 0.09 - rr * 0.05)[..., None]     # phase of the wind shimmer
        self.hw = r.hw
        self.top = r.top_row
        wi = r.wi
        fol = m.foliage[wi]
        self.cell_up = np.zeros((R, C), np.float32)
        self.cell_up[r.rr, r.cc] = np.where(fol | np.isin(m.kind[wi], (K_RIM, K_SOIL)), np.clip(m.up[wi], 0, 1), 0)
        self.cell_thr = np.ones((R, C), np.float32)
        self.cell_thr[r.rr, r.cc] = m.snow_thr[wi]
        self.cell_tier = np.full((R, C), -1, np.int8)
        self.cell_tier[r.rr, r.cc] = m.tier[wi]
        self.cell_hem = np.zeros((R, C), bool)
        self.cell_hem[r.rr, r.cc] = m.kind[wi] == K_HEM
        # Where round the tree each cell is, as seen from the camera (0 = straight at us).
        a = m.phi[wi] + self._spin_q + cam._last[0] + math.pi / 2
        self.cell_phi = np.zeros((R, C), np.float32)
        self.cell_phi[r.rr, r.cc] = np.abs(np.mod(a + math.pi, 2 * math.pi) - math.pi)

        sc, sr, _ = cam.project(np.array([[0.0, m.y_top + 4.6, 0.0]], np.float32))
        self.star_center = (float(sr[0]) - 0.5, float(sc[0]) - 0.5)
        _, tr, _ = cam.project(np.array([[0.0, m.tub_h + 0.3, -m.tub_r]], np.float32))
        self.tub_top_row = int(tr[0])
        sc, sr, _ = cam.project(np.array([[0.0, m.tub_h + 1.6, 0.0]], np.float32))
        self.seed_pos = (float(sc[0]) - 0.5, float(sr[0]) - 0.5)
        self._project_items()
        if self._flying():
            self._build_fl()

    def _build_fl(self) -> None:
        """Flight paths for the swirl-in: every visible character, from its 3D spot."""
        r, m = self.raster, self.model
        wi = r.wi
        P = m.P[wi]
        pc, pr, _ = self._tp(P)
        j = self.sj[:, wi]
        H = m.H
        self.fl = {
            "r": r.rr, "c": r.cc, "glyph": r.chars, "color": r.colors,
            "delay": m.delay[wi] * (1.0 - self.FLIGHT), "end": m.delay[wi] * (1.0 - self.FLIGHT) + self.FLIGHT,
            "phi": m.phi[wi], "rho": m.rho[wi], "y": P[:, 1],
            "rho0": m.rho[wi] + 0.30 * H + 0.10 * H * j[1],
            "lift": 0.16 * H + 0.10 * H * j[2],
            "turns": (1.25 + 0.15 * j[3]) * 2 * math.pi,
            "spark": SPARK_COLORS[(j[4] * len(SPARK_COLORS)).astype(int) % len(SPARK_COLORS)],
            "phase": (j[4] * 997).astype(int),
            "offc": r.cc - (pc - 0.5), "offr": r.rr - (pr - 0.5),
        }
        self.fl_key = r.version
        if hasattr(self, "build"):
            self._flight()

    def _project_items(self) -> None:
        cam, r = self.camera, self.raster
        yaw = cam._last[0] + self._spin_q
        for P, objs in ((self.item_P, self.items), (self.orn_P, self.ornaments)):
            if not len(objs):
                continue
            col, row, depth = self._tp(P)
            vis, ri, ci, inside = visible(r, col, row, depth, 1.0)
            # How squarely it faces us (1) or sits on the silhouette (0): it fades out there.
            front = -np.sin(np.arctan2(P[:, 2], P[:, 0]) + yaw)
            k = np.clip((front + 0.05) / 0.4, 0, 1)
            k = np.where(vis & inside, k * k * (3 - 2 * k), 0.0)
            for o, kk, a, b, x, y in zip(objs, k.tolist(), ri.tolist(), ci.tolist(),
                                         col.tolist(), row.tolist()):
                o.vis, o.r, o.c = kk > 0.02, a, b
                o.front = kk
                o.x, o.y = x - 0.5, y - 0.5
        # Tinsel follows the garland's curve on screen.
        ti = self.tinsel_idx
        if len(ti) > 2:
            pr = np.array([self.items[i].r for i in ti], np.float32)
            pc = np.array([self.items[i].c for i in ti], np.float32)
            d_r = np.gradient(pr)
            d_c = np.gradient(pc)
            g = line_glyphs(np.degrees(np.arctan2(d_r * 14, d_c * 8)), "~")
            for i, gi in zip(ti, g.tolist()):
                self.items[i].ch = chr(gi + FIRST)
        col, row, depth = self._tp(self.comet_pts)
        vis, *_ = visible(r, col, row, depth, 1.0)
        self.comet_xy = (col - 0.5, row - 0.5, vis.astype(np.float32))


    # ================================================================ events

    def reset(self) -> None:
        """Back to a black, empty screen."""
        self.twirl_total = 0.0
        self.committed = False
        self.build_target = 0.0
        self.build = 0.0
        self.built_at: float | None = None
        self.dismantling = False
        self.spin = 1
        self.night = 0.0
        self.vortex_energy = 0.0
        self.vortex_angle = 0.0
        self.lights_target = 0.0
        self.progress = 0.0
        self.tree_angle = 0.0
        self.spin_vel = 0.0
        self.spin_acc = 0.0
        self.comet_u = 0.0
        self.commit_t = -10.0
        self.comet_until = -1.0
        self.sweep_t: float | None = None
        self.hem_flashes: list[tuple[int, float, float]] = []
        self.star_t: float | None = None
        self.star_spin_t = -10.0          # a re-clap flips the star round once
        self.star_ring_t = -10.0
        self.star_twinkles: list[tuple[float, int]] = []
        self.next_twinkle = 0.0
        self.next_dust = 0.0
        self._star = None                 # this frame's star geometry, shared with sprites()
        self.presents: list[Present] = []
        self.sleigh: Sleigh | None = None
        self.sleigh_queue: list[Present] = []     # waiting for the next pass
        self.dust_acc = 0.0
        self.particles: list[Particle] = []
        self.flakes: list[Flake] = []
        self.puffs: list[tuple[int, int, float]] = []
        self.spawn_acc = 0.0
        self.shed_acc = 0.0
        self.snow_level = 0.0
        self.tree_snow = 0.0              # snow settled on the branches (0..1)
        self.ground_snow = 0.0            # fresh snow on the plain (0..1)
        self.caps = np.zeros((self.R, self.C), np.float32)
        self.present_cap = np.zeros((self.R, self.C), bool)
        self.toast_text: str | None = None
        self.toast_t = -10.0
        self.need_tree_t = -10.0
        self.gust_t = -10.0
        self.blank_since = self.now
        for it in self.items:
            it.shown_at = None
        for o in self.ornaments:
            o.shown_at = None
        self._flight()

    @property
    def built(self) -> bool:
        return self.build >= 1.0 and not self.dismantling

    def _emit(self, name: str, **kw) -> None:
        if len(self.events) < 256:
            self.events.append((name, kw))

    def drain_events(self) -> list[tuple[str, dict]]:
        ev, self.events = self.events, []
        return ev

    def toast(self, text: str) -> None:
        self.toast_text, self.toast_t = text, self.now

    def _need_tree(self) -> None:
        if self.now - self.need_tree_t > 2.5 and not self.dismantling:
            self.need_tree_t = self.now
            self.toast("twirl a finger to grow the tree first")
            self._emit("need_tree")

    def add_twirl(self, amount: float, direction: int = 1) -> None:
        """Twirl progress: the first ~half circle sets the tree growing; once it stands,
        more twirling lights it from the top down (~3 circles for all of it)."""
        if self.dismantling or amount <= 0:
            return
        before = self.twirl_total
        self.twirl_total += amount
        self.vortex_energy = min(1.0, self.vortex_energy + amount * 6)
        if not self.committed:
            self.spin = 1 if direction >= 0 else -1
            if self.twirl_total >= self.COMMIT:
                self.committed = True
                self.build_target = 1.0
                self.commit_t = self.now
                self.spin_vel = self.spin * 3.0           # it arrives spinning
                self._burst(self.seed_pos[0], self.seed_pos[1], 36, (8, 26), (0.5, 1.1), [MINT, GOLD, WHITE])
                self._emit("commit")
                self.gust_t = self.now
            else:                                         # winding up: a rising note per step
                step = int(self.twirl_total / self.COMMIT * 5)
                if step > int(before / self.COMMIT * 5):
                    self._emit("charge", step=step)
            return
        if self.build < 1.0 and self.now - self.gust_t > 0.8:   # twirling harder mid-swirl
            self.gust_t = self.now
            self._emit("gust")
        if self.build >= 1.0:
            self.lights_target = min(1.0, self.lights_target + amount)
            # Twirling also spins the tree, in the twirl's direction, with momentum.
            d = 1 if direction >= 0 else -1
            self.spin = d
            before_v = self.spin_vel
            self.spin_vel = max(-self.MAX_SPIN, min(self.MAX_SPIN, self.spin_vel + d * amount * 4.5))
            if abs(self.spin_vel) > 1.6 >= abs(before_v) or (abs(self.spin_vel) > 2.5
                                                             and self.now - self.gust_t > 1.5):
                self.gust_t = self.now
                self._emit("gust")

    def dismantle(self) -> None:
        """Reset with style: the tree swirls back up and away, then the screen goes black."""
        if self.dismantling:
            return
        if self.build <= 0.0:
            self.reset()
            return
        self.dismantling = True
        self._emit("dismantle")
        self.snow_level = 0.0
        self.lights_target = self.progress
        dropped = [p for p in self.presents if not p.held]
        for p in dropped[:4]:
            self._emit("poof", x=(p.x + p.w / 2) / self.C)
        for p in dropped:                                 # presents and star go poof
            self._burst(p.x + p.w / 2, p.y + p.h / 2, 14, (4, 14), (0.3, 0.8), [p.style[0], p.style[1], WHITE])
        if self.star_t is not None:
            self._emit("poof", x=0.5)
            self._burst(self.cx, self.star_center[0], 40, (6, 22), (0.4, 1.0), [GOLD, STAR_CORE, WHITE])
        self.presents = []
        self.sleigh_queue = []
        if self.sleigh is not None:                       # Santa keeps the rest, and flies on
            self.sleigh.drops = []
        self.present_cap[:] = False
        self.star_t = None

    def _burst(self, x: float, y: float, n: int, speed, life, colors) -> None:
        for _ in range(n):
            a = self.rng.uniform(0, 2 * math.pi)
            spd = self.rng.uniform(*speed)
            lf = self.rng.uniform(*life)
            self.particles.append(Particle(x, y, math.cos(a) * spd * 1.75, math.sin(a) * spd,
                                           lf, lf, self.rng.choice(colors)))

    def _reveal(self) -> None:
        """Show every light and ornament the lights progress has reached."""
        for it in self.items:
            if it.shown_at is None and it.threshold <= self.progress:
                it.shown_at = self.now
                if it.kind == "bulb":                     # each bulb pops with a few sparks
                    self._emit("bulb", u=it.u, x=it.c / self.C)
                    for _ in range(3):
                        a = self.rng.uniform(0, 2 * math.pi)
                        spd = self.rng.uniform(3, 8)
                        lf = self.rng.uniform(0.25, 0.55)
                        self.particles.append(Particle(it.c, it.r, math.cos(a) * spd * 1.75,
                                                       math.sin(a) * spd - 2, lf, lf,
                                                       self.rng.choice([it.color, WHITE])))
        for o in self.ornaments:
            if o.shown_at is None and o.threshold <= self.progress:
                o.shown_at = self.now
                self._emit("ornament", x=o.c / self.C)

    def pop_star(self) -> bool:
        if not self.built:
            self._need_tree()
            return False
        first = self.star_t is None
        if first:
            self.star_t = self.now
        else:
            self.star_spin_t = self.now
        self.star_ring_t = self.now
        self._burst(self.cx, self.star_center[0], 80 if first else 45, (6, 24), (0.7, 1.6),
                    [GOLD, STAR_CORE, WHITE])
        self.toast("* STAR! *" if first else "* sparkle! *")
        self._emit("star", first=first)
        return True

    def snow(self, dt: float) -> None:
        if self.dismantling:
            return
        if self.snow_level == 0:
            self.toast("* let it snow *")
            self._emit("snow")
        self.snow_level = min(1.0, self.snow_level + dt * 0.4)

    def toggle_snow(self) -> None:
        if self.snow_level > 0:
            self.snow_level = 0.0
        else:
            self.snow(0.0)
            self.snow_level = 0.6

    def spawn_present(self, col: float) -> bool:
        if not self.built:
            self._need_tree()
            return False
        if len(self.presents) >= self.MAX_PRESENTS:
            return False
        sizes = PRESENT_SIZES[:]
        first = self.rng.choice(sizes)
        sizes.sort(key=lambda s: (s != first, s[0] * s[1]))  # chosen size, else smallest first
        for fw, body, depth in sizes:
            w, h = fw + depth, 1 + depth + body
            spot = self._find_spot(w, h, col)
            if spot is None:
                continue
            row, c0, base, z = spot
            # The spot is taken now (so later snaps go elsewhere), but the present stays in
            # Santa's sack until the sleigh flies over and drops it there.
            style = self.rng.choice(PRESENT_STYLES)
            p = Present(w, h, row, c0, style, float(c0), -float(h), self.rng.uniform(0, 4),
                        base=base, depth=depth, behind=z > 0, z=z, held=True)
            p.cells, p.bow_c = _present_cells(fw, body, depth, style)
            p.sprite = (np.array([c[0] for c in p.cells], np.float32),
                        np.array([c[1] for c in p.cells], np.float32),
                        np.array([ord(c[2]) - FIRST + (N_GLYPHS if c[4] else 0) for c in p.cells], np.intp),
                        np.array([c[3] for c in p.cells], np.float32),
                        np.array([c[5] or (0, 0, 0) for c in p.cells], np.float32))
            if base is not None:
                base.has_top = True
            self.presents.append(p)
            self._deliver(p)
            self.toast("* here comes Santa! *")
            return True
        return False

    # ---------------------------------------------------------------- Santa's sleigh

    def _sleigh_y(self, s: Sleigh, xc) -> np.ndarray | float:
        """The flight path: the sleigh's top row at column xc. It cruises high and swoops
        down towards each drop; the reindeer follow the same path ahead of it."""
        y = self.SLEIGH_Y0 + 0.6 * np.sin(np.asarray(xc) * 0.06 + s.phase)
        if s.dips:
            d = np.max([np.exp(-((np.asarray(xc) - r) / 40.0) ** 2) for r in s.dips], axis=0)
            y = y + self.SLEIGH_DIP * d
        return y

    def _fall_time(self, dy: float) -> float:
        v, g = self.DROP_TOSS, self.GRAVITY
        return (-v + math.sqrt(v * v + 2 * g * max(1.0, dy))) / g

    def _release_x(self, p: Present, d: int) -> float:
        """Where to let go so the present, keeping some of the sleigh's speed, lands on its spot."""
        target = p.col + p.w / 2
        y = self.SLEIGH_Y0 + self.SLEIGH_DIP + 7                # about where it drops out under the runners
        return target - d * 0.6 * self.SLEIGH_SPEED * self._fall_time(p.row - y)

    def _deliver(self, p: Present) -> None:
        """Give a present to the sleigh: on this pass if it hasn't flown past the spot yet,
        else on the next one."""
        s = self.sleigh
        if s is not None:
            rx = self._release_x(p, s.dir)
            if 2 <= rx <= self.C - 2 and s.dir * (rx - s.x) > 3:
                s.drops.append([p, rx])
                s.dips.append(rx)
                return
        self.sleigh_queue.append(p)
        if s is None:
            self._start_pass()

    def _start_pass(self) -> None:
        """The sleigh flies in from the side farther from the first present's spot."""
        first = self.sleigh_queue[0]
        d = 1 if first.col + first.w / 2 > self.C / 2 else -1
        drops, rest = [], []
        for p in self.sleigh_queue:
            rx = self._release_x(p, d)
            (drops if 2 <= rx <= self.C - 2 or p is first else rest).append([p, rx])
        self.sleigh_queue = [p for p, _ in rest]
        # Starts with the lead reindeer just off the screen.
        x = -1.0 - (TEAM_GAP + 3 * PAIR_SPACING + PAIR_W) + SACK_DC
        if d < 0:
            x = self.C - 1 - x
        self.sleigh = Sleigh(d, x, drops, [rx for _, rx in drops], self.rng.uniform(0, 6.28))
        self._emit("sleigh", right=d > 0)

    def _update_sleigh(self, dt: float) -> None:
        s = self.sleigh
        if s is None:
            if self.sleigh_queue and not self.dismantling:
                self._start_pass()
            return
        s.x += s.dir * self.SLEIGH_SPEED * dt
        y = float(self._sleigh_y(s, s.x))
        for drop in [dr for dr in s.drops if s.dir * (s.x - dr[1]) >= 0]:
            s.drops.remove(drop)
            p = drop[0]
            p.held = False                                   # out of the sack, with a toss
            p.x, p.y = s.x - p.w / 2, y + 7.0
            p.vy = self.DROP_TOSS
            p.vx = (p.col - p.x) / self._fall_time(p.row - p.y)
            self._burst(s.x, y + 4, 18, (4, 12), (0.3, 0.8), [p.style[1], GOLD, WHITE])
            self.toast("+1 present")
            self._emit("present", x=s.x / self.C)
        # Stardust trails off the runners.
        self.dust_acc += dt * 50
        left_r = s.x - SACK_DC
        while self.dust_acc >= 1:
            self.dust_acc -= 1
            cr = left_r + self.rng.uniform(1, 16)
            cx = cr if s.dir > 0 else 2 * s.x - cr
            self.particles.append(Particle(cx, y + 6.5, -s.dir * self.rng.uniform(2, 8), self.rng.uniform(-1, 2),
                                           *(2 * [self.rng.uniform(0.5, 1.2)]),
                                           self.rng.choice([GOLD, WHITE, STAR_CORE, MINT])))
        # Gone once the sleigh is past the far edge (the reindeer went first).
        u = s.x if s.dir > 0 else self.C - s.x
        if u - SACK_DC > self.C + 1:
            self.sleigh_queue = [dr[0] for dr in s.drops] + self.sleigh_queue
            self.sleigh = None

    def _find_spot(self, w: int, h: int, pref_col: float):
        """Where a w x h present can go: on the snow left or right of the tub, in a front
        row or (small ones) a row further back behind the tree; else on top of another
        present. Returns (top row, left col, base present, depth z)."""
        cam, m = self.camera, self.model
        tub = m.tub_r * COL_PER_UNIT * cam.scale + 2
        xs = np.arange(-38.0, 38.01, 0.5, dtype=np.float32)
        best = None
        for z, pen, maxw in ((-2.6, 0.0, 99), (3.0, 6.0, 13), (7.5, 12.0, 11)):
            if w > maxw:
                continue
            P = np.stack([xs, np.zeros_like(xs), np.full_like(xs, z)], 1)
            pc, pr, _ = cam.project(P, yaw=0.0, pitch=cam.BASE_PITCH)
            for c_mid, bottom in zip(pc.tolist(), pr.tolist()):
                c0 = int(round(c_mid - w / 2))
                b = int(round(bottom))
                r0 = b - h + 1
                if b > self.R - 3 or c0 < 1 or c0 + w > self.C - 1:
                    continue
                if c0 < self.cx + tub and c0 + w > self.cx - tub:
                    continue
                if any(p.base is None and abs(p.z - z) < 1 and c0 < p.col + p.w + 1 and p.col < c0 + w + 1
                       for p in self.presents):
                    continue
                d = abs(c0 + w / 2 - pref_col) + pen
                if best is None or d < best[0]:
                    best = (d, r0, c0, z)
        if best is not None:
            return best[1], best[2], None, best[3]
        bases = [p for p in self.presents if p.base is None and not p.has_top and not p.held
                 and p.w - p.depth >= w + 1]
        if not bases:
            return None
        p = min(bases, key=lambda p: abs(p.col + p.w / 2 - pref_col))
        # Sits on the back of its lid, leaving the lid's front edge showing.
        return p.row + p.depth - h, p.col + (p.w - w + 1) // 2, p, p.z

    # ================================================================ update

    def set_camera_target(self, ex: float, ey: float) -> None:
        self.camera.set_target(ex, ey)

    def update(self, t: float) -> None:
        dt = min(0.1, max(0.0, t - self.now)) if self.now else 0.0
        self.now = t
        self.camera.update(t, dt)
        self._update_spin(dt)
        self._refresh_view()
        self._update_decorations(dt)

        self._update_sleigh(dt)
        for p in self.presents:                               # in order: bases before what's on them
            if not p.held:
                self._present_physics(p, t, dt)

        alive = []
        for q in self.particles:
            q.life -= dt
            if q.life <= 0:
                continue
            q.x += q.vx * dt
            q.y += q.vy * dt
            q.vy += 9 * dt
            q.vx *= 1 - 1.5 * dt
            alive.append(q)
        self.particles = alive

        self._update_build(dt)

        # Lighting-up comet chases the newest light.
        target = max(0.0, (self.progress - 0.02) / 0.93)
        if self.comet_u < target:
            self.comet_u = min(target, self.comet_u + dt * 0.8)
            self.comet_until = max(self.comet_until, t + 0.15)

        # Shooting stars, once the night has faded in.
        if self.meteor is None and t >= self.next_meteor and self.night < 0.6:
            self.next_meteor = t + 3.0
        if self.meteor is None and t >= self.next_meteor:
            rng = self.rng
            right = rng.random() < 0.5
            x0 = (rng.uniform(0.1, 0.5) if right else rng.uniform(0.5, 0.9)) * self.C
            self.meteor = Meteor(x0, rng.uniform(0, self.R * 0.2), 70 if right else -70, 22, t,
                                 rng.uniform(0.6, 0.9))
            self._emit("meteor", right=right)
            self.next_meteor = t + rng.uniform(8, 20)
        if self.meteor is not None:
            m = self.meteor
            m.x += m.vx * dt
            m.y += m.vy * dt
            if t - m.t0 > m.life:
                self.meteor = None

        self.puffs = [p for p in self.puffs if t - p[2] < 0.3]
        if self.star_t is not None:
            if t >= self.next_twinkle:                    # a glint flares on one of the tips
                self.star_twinkles.append((t, self.rng.randrange(5)))
                self.next_twinkle = t + self.rng.uniform(0.35, 1.1)
            self.star_twinkles = [w for w in self.star_twinkles if t - w[0] < 0.5]
            w = abs(self.spin_vel)
            if w > 1.2 and self._star is not None and self.rng.random() < (w - 1.2) * 1.5 * dt * 30:
                px, py = self.rng.choice(self._star["outer"])       # sparks fly off its tips
                d = 1 if self.spin_vel > 0 else -1
                self.particles.append(Particle(px / 8 - 0.5, py / 14 - 0.5, d * self.rng.uniform(6, 14) * 1.75,
                                               self.rng.uniform(-3, 2), 0.7, 0.7,
                                               self.rng.choice([GOLD, STAR_LIGHT, WHITE])))
            if t >= self.next_dust:                       # magic dust drifting down from it
                self.next_dust = t + self.rng.uniform(0.08, 0.2)
                sr, sc = self.star_center
                self.particles.append(Particle(sc + self.rng.uniform(-6, 6), sr + self.rng.uniform(0, 3),
                                               self.rng.uniform(-3, 3), self.rng.uniform(1, 4), 1.4, 1.4,
                                               self.rng.choice([GOLD, STAR_LIGHT, WHITE])))
        self._update_snow(dt)

    def _update_spin(self, dt: float) -> None:
        """The turntable: the tree coasts back to a slow idle turn after every push."""
        prev = self.spin_vel
        if self.dismantling:                              # spins up as it's torn away
            target, tau = self.spin * 5.0, 0.8
        elif self.committed:
            target = self.spin * self.IDLE_SPIN
            tau = 2.5 if self.build < 1.0 else self.SPIN_FRICTION
        else:
            target, tau = 0.0, 0.5
        if dt > 0:
            self.spin_vel += (target - self.spin_vel) * (1 - math.exp(-dt / tau))
            self.spin_acc = (self.spin_vel - prev) / dt
        self.tree_angle = (self.tree_angle + self.spin_vel * dt) % (2 * math.pi * 1000)

    def _update_decorations(self, dt: float) -> None:
        """Lights and ornaments fade as they come round the silhouette, and the baubles
        swing on their hooks when the spin changes (and lean out while it spins)."""
        a = 1 - math.exp(-dt / 0.12) if dt > 0 else 1.0
        for it in self.items:
            it.vk += (it.front - it.vk) * a
        lean = 0.05 * self.spin_vel * abs(self.spin_vel)      # centrifugal, outwards
        push = -2.0 * max(-6.0, min(6.0, self.spin_acc))    # hooks pulled round with the branch
        for o in self.ornaments:
            o.vk += (o.front - o.vk) * a
            if o.shown_at is None:
                continue
            # A damped pendulum: ~1.2 swings a second, dying away in a couple of seconds.
            acc = -40.0 * (o.swing - lean) - 1.8 * o.swing_v + push
            o.swing_v += acc * dt
            o.swing += o.swing_v * dt
            o.swing = max(-1.2, min(1.2, o.swing))

    def _update_build(self, dt: float) -> None:
        t = self.now
        self.vortex_energy *= math.exp(-1.5 * dt)
        self.vortex_angle += (self.spin * (1.6 + 3.5 * self.vortex_energy) + 0.6 * self.spin_vel) * dt
        prev = self.build
        if self.dismantling:
            self.build = max(0.0, self.build - self.UNBUILD_RATE * dt)
            self.night = max(0.0, self.night - dt / 1.2)
            self.ground_snow *= math.exp(-2.5 * dt)
            self.tree_snow *= math.exp(-4.0 * dt)
            self.caps *= math.exp(-4.0 * dt)
            if self.build <= 0.0:
                self.reset()
                return
        else:
            if self.build < self.build_target:
                ease = min(1.0, (t - self.commit_t) / 0.45)        # the whirlwind gathers pace
                ease = 0.15 + 0.85 * ease * ease * (3 - 2 * ease)
                self.build = min(self.build_target, self.build + self.BUILD_RATE * ease * dt)
            if self.committed:
                self.night = min(1.0, self.night + dt / 4.0)
            for i, (thr, tier) in enumerate(self.tier_events):     # tiers lock in, bottom first
                if prev < thr <= self.build:
                    self._emit("tier", i=i, n=len(self.tier_events))
                    self.hem_flashes.append((tier, t))
                    yt, yh, _rt, rh, _nb, _off = self.model.tiers[tier]
                    # Sparks fly off the hem, outwards and along with the spin.
                    phi = np.array([self.rng.uniform(math.pi, 2 * math.pi) for _ in range(int(rh * 1.6))])
                    hem = np.stack([rh * np.cos(phi), np.full_like(phi, yh), rh * np.sin(phi)], 1)
                    pc, pr, _ = self.camera.project(hem.astype(np.float32))
                    sv = max(-3.0, min(3.0, self.spin_vel))
                    for x, y, ph in zip(pc.tolist(), pr.tolist(), phi.tolist()):
                        out = self.rng.uniform(4, 10)
                        vx = (math.cos(ph) * out - math.sin(ph) * sv * 4.0) * 1.75
                        self.particles.append(Particle(x, y, vx, -self.rng.uniform(1, 5),
                                                       0.55, 0.55, self.rng.choice([MINT, WHITE, GOLD])))
            if prev < 1.0 <= self.build:                   # the tree is complete
                self.built_at = t
                self._emit("built")
                self._burst(self.cx, self.top, 28, (8, 28), (0.6, 1.4), [MINT, GOLD])
                self.toast("* keep twirling to light it up *")
        self.hem_flashes = [h for h in self.hem_flashes if t - h[1] < 0.6]

        if self.progress < self.lights_target and self.built:
            before = self.progress
            self.progress = min(self.lights_target, self.progress + self.LIGHT_RATE * dt)
            self._reveal()
            if before < 1.0 <= self.progress:
                self.sweep_t = t
                self.toast("* fully lit! *")
                self._emit("lit")
        self._flight()

    def _flight(self) -> None:
        """Where every tree character is in its flight right now (0 waiting .. 1 landed)."""
        if not self._flying():                            # all down: the whole tree shows
            self.fs = None
            self.landed2d = self.tree[2]
            return
        if self.fl_key != self.raster.version:
            self._build_fl()
            return
        f = self.fl
        self.fs = np.clip((self.build - f["delay"]) / self.FLIGHT, 0.0, 1.0)
        self.landed = self.fs >= 1.0
        self.landed2d = np.zeros((self.R, self.C), bool)
        self.landed2d[f["r"][self.landed], f["c"][self.landed]] = True

    def _present_physics(self, p: Present, t: float, dt: float) -> None:
        """Gravity, a ballistic arc onto its spot, bounces that die away, and landing on
        whatever is below it right now: the ground, or the (possibly still moving) present
        it stacks on, which it then rides."""
        floor = float(p.row) if p.base is None else p.base.y + p.base.depth - p.h
        if p.resting:
            p.y = floor                                       # ride the base if it moves
            return
        p.vy += self.GRAVITY * dt
        p.x += p.vx * dt
        p.y += p.vy * dt
        if p.landed_at is None and self.rng.random() < 0.7:  # a trail of glitter
            self.particles.append(Particle(p.x + self.rng.uniform(0, p.w), p.y + self.rng.uniform(0, 1),
                                           self.rng.uniform(-2, 2), -self.rng.uniform(1, 4), 0.5, 0.5,
                                           self.rng.choice([p.style[1], GOLD, WHITE])))
        if p.landed_at is not None:                           # between bounces: settle on its column
            p.x += (p.col - p.x) * min(1.0, 10 * dt)
        if p.y < floor or p.vy <= 0:
            return
        p.y = floor
        if p.landed_at is None:                               # first touchdown
            p.landed_at = t
            p.vx = 0.0
            impact = min(1.0, p.vy / 30)
            self._emit("land", x=(p.col + p.w / 2) / self.C, w=p.w)
            bottom = p.y + p.h - 1
            for side in (-1, 1):                              # snow puffs out from under it
                for _ in range(3 + int(5 * impact)):
                    x = p.x + (0 if side < 0 else p.w - 1)
                    self.particles.append(Particle(x, bottom, side * self.rng.uniform(4, 14) * impact,
                                                   -self.rng.uniform(1, 6) * impact, 0.45, 0.45, SNOW))
            for dr, dc, *_ in p.cells:                        # snow can settle on the lid
                if dr <= p.depth and 0 <= p.row + dr < self.R and 0 <= p.col + dc < self.C:
                    self.present_cap[p.row + dr, p.col + dc] = True
        p.bounce_t, p.impact = t, min(1.0, p.vy / 30)
        if p.vy > 5.0:                                        # (dropped from the sky: not too high)
            p.vy = -min(p.vy, 45.0) * self.BOUNCE
        else:
            p.vy, p.x, p.resting = 0.0, float(p.col), True

    def _settled(self, p: Present) -> bool:
        """At rest for good (it and everything under it): drawn on the grid from then on."""
        while p is not None:
            if not p.resting:
                return False
            p = p.base
        return True

    def wind(self) -> float:
        t = self.now
        return (1.2 * math.sin(t * 0.13) + 0.8 * math.sin(t * 0.37 + 1.0)) * (0.3 + self.snow_level)

    def _update_snow(self, dt: float) -> None:
        rng = self.rng
        R, C, hz = self.R, self.C, self.horizon
        if self.snow_level > 0:
            self.spawn_acc += self.snow_level * C * 0.55 * dt
            while self.spawn_acc >= 1:
                self.spawn_acc -= 1
                if len(self.flakes) >= self.MAX_FLAKES:
                    continue
                layer = 0 if rng.random() < 0.45 else (1 if rng.random() < 0.65 else 2)
                vy = (2.2, 4.5, 8.0)[layer] * rng.uniform(0.8, 1.2)
                bright = (0.4, 0.7, 1.0)[layer] * rng.uniform(0.8, 1.0)
                # Seen from above, flakes land all over the plain: far ones near the
                # horizon, near ones low on the screen.
                land = (rng.uniform(hz + 1, hz + 9), rng.uniform(hz + 6, R - 8), rng.uniform(R - 22, R - 2))[layer]
                self.flakes.append(Flake(rng.uniform(-10, C + 10), -1.0, vy,
                                         rng.uniform(0, 2 * math.pi), layer, bright, land))
            if self.built:
                self.tree_snow = min(self.TREE_SNOW_MAX, self.tree_snow + self.snow_level * 0.009 * dt)
            self.ground_snow = min(1.0, self.ground_snow + self.snow_level * 0.025 * dt)
        w = abs(self.spin_vel)
        if w > 2.0 and self.tree_snow > 0.02 and self.built:
            # Spun hard, the tree flings its snow off.
            self.tree_snow *= math.exp(-(w - 2.0) * 0.7 * dt)
            self.shed_acc += (w - 2.0) * self.tree_snow * 260 * dt
            rows = np.nonzero(self.hw[self.top:self.ground] > 2)[0] + self.top
            while self.shed_acc >= 1 and len(rows):
                self.shed_acc -= 1
                r = int(rng.choice(rows.tolist()))
                side = rng.choice((-1, 1))
                x = self.cx + side * (self.hw[r] - 0.5)
                spd = rng.uniform(6, 16) * (w / 3.0)
                self.particles.append(Particle(x, r + rng.uniform(0, 1), side * spd * 1.75,
                                               -rng.uniform(0, 4), 0.6, 0.6, SNOW))
        wind = self.wind()
        mask = self.tree[2]
        # A spinning tree drags the air round with it: in front of it the flakes are swept
        # one way, behind it the other.
        swirl = self.spin_vel * 7.0 if self.build > 0.3 else 0.0
        hw, top, cx = self.hw, self.top, self.cx
        keep = []
        for f in self.flakes:
            f.y += f.vy * dt
            f.x += (wind * (0.5 + 0.5 * f.layer) + math.sin(self.now * 1.4 + f.phase) * 1.4) * dt
            if swirl and top <= f.y < self.ground and abs(swirl) > 0.3:
                ri = int(f.y)
                reach = max(4.0, float(hw[ri])) + 8.0 if 0 <= ri < R else 0.0
                near = 1.0 - abs(f.x - cx) / reach if reach else 0.0
                if near > 0:
                    side = (1.0, -0.4 if f.phase > math.pi else 0.4, -1.0)[2 - f.layer]
                    f.x += swirl * side * near * dt
            c = int(round(f.x))
            r = int(f.y)
            if not -12 <= c < C + 12 or r >= R:
                continue
            if f.y >= f.land:
                if f.layer and 0 <= c < C:
                    self.puffs.append((r - 1, c, self.now))
                continue
            if f.layer and 0 <= c < C and r >= 0:
                if self.present_cap[r, c] and rng.random() < 0.05:
                    self.caps[r, c] = min(1.0, self.caps[r, c] + 0.34)
                    self.puffs.append((r - 1, c, self.now))
                    continue
                if (f.layer == 2 and self.built and mask[r, c] and self.cell_up[r, c] > 0.3
                        and rng.random() < 0.03):
                    self.tree_snow = min(self.TREE_SNOW_MAX, self.tree_snow + 0.0004)
                    self.puffs.append((r - 1, c, self.now))
                    continue
            keep.append(f)
        self.flakes = keep

    def sway(self, cell_w: int, cell_h: int) -> tuple[float, int, int, int, int]:
        """(offset_px, x0, x1, y0, y1): how far the tree tip leans right now, and the
        pixel box to bend (from above the star down to the tub)."""
        t = self.now
        amp = 2.5 + 4.0 * self.snow_level
        offset = amp * math.sin(t * 2 * math.pi / 6.0) + 0.8 * math.sin(t * 2.3)
        if self.built_at is not None and t - self.built_at < 3.0:    # "boing" as it lands
            tau = t - self.built_at
            offset += 10.0 * self.spin * math.exp(-2.2 * tau) * math.sin(8.0 * tau)
        half = int(self.hw.max()) + 14
        r0 = max(0, int(self.star_center[0]) - 9)
        return (offset, (self.cx - half) * cell_w, (self.cx + half) * cell_w,
                r0 * cell_h, self.tub_top_row * cell_h)

    def tree_layer(self, cell_w: int, cell_h: int):
        """The tree's smooth body for this frame, to be painted under the grid: (image
        premultiplied by alpha, alpha, x0, y0) in pixels, or None while there's no tree.
        Built at sub-cell resolution (lit, shimmering, snowed on and lit by the bulbs like the
        characters on it) and upsampled smoothly."""
        r = self.raster
        if self.build <= 0 or r is None or r.body is None:
            return None
        r0, c0, nr, nc = r.box
        hs, ws = nr * SY, nc * SX
        t = self.now
        if getattr(self, "_sub_wave", (None,))[0] != r.box:
            yy, xx = np.mgrid[0:hs, 0:ws].astype(np.float32)
            self._sub_wave = (r.box, (c0 + (xx + 0.5) / SX) * 0.09 - (r0 + (yy + 0.5) / SY) * 0.05)
        shimmer = 1.0 + 0.07 * np.sin(t * 1.3 - self._sub_wave[1]) * (0.5 + 0.5 * math.sin(t * 0.31))
        alpha = r.alpha
        img = r.body * (getattr(self, "_tree_lit", 1.0) * shimmer)[..., None]
        if self.tree_snow > 0:
            cap = np.clip((self.tree_snow * r.sub_up - r.sub_thr) / 0.12, 0, 1)
            cap = (cap * cap * (3 - 2 * cap) * 0.85)[..., None]
            img = img * (1 - cap) + np.array(scale(SNOW, 0.62), np.float32) * (alpha[..., None] * cap)
        if getattr(self, "_spill", None) is not None:
            halo = cv2.resize(self._spill[r0:r0 + nr, c0:c0 + nc], (ws, hs), interpolation=cv2.INTER_LINEAR)
            img = img + halo * (0.4 * alpha)[..., None]
        if self.fs is not None:                          # swirling in or out: only what's there,
            f = self.fl                                  # each cell fading in as its character lands
            settle = np.clip((self.fs - 0.82) / 0.18, 0, 1)
            cell = np.zeros((self.R, self.C), np.float32)
            cell[f["r"], f["c"]] = settle * settle
            land = cv2.resize(cell[r0:r0 + nr, c0:c0 + nc], (ws, hs), interpolation=cv2.INTER_LINEAR)
            img = img * land[..., None]
            alpha = alpha * land
        size = (nc * cell_w, nr * cell_h)
        return (cv2.resize(img, size, interpolation=cv2.INTER_LINEAR),
                cv2.resize(alpha, size, interpolation=cv2.INTER_LINEAR), c0 * cell_w, r0 * cell_h)

    # ================================================================ draw

    def light_mode(self) -> tuple[str, str, float]:
        k = int(self.now // self.MODE_PERIOD)
        cur, prev = self.MODES[k % 4], self.MODES[(k - 1) % 4]
        fade = min(1.0, (self.now % self.MODE_PERIOD) / 1.0)
        return prev, cur, fade

    def _bulb(self, it: Item, mode: str):
        t = self.now
        if mode == "twinkle":
            return 0.5 + 0.5 * math.sin(t * it.speed + it.phase), it.color
        if mode == "chase":
            return 0.12 + 0.88 * max(0.0, math.sin(t * 6 - it.seq * 0.9)) ** 3, it.color
        if mode == "alternate":
            return 0.55 + 0.45 * math.cos(math.pi * (it.seq + 2 * t)), it.color
        hue = (it.u * 2.0 - t * 0.25) % 1.0
        r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 1.0)
        return 0.85, rgb(r * 255, g * 255, b * 255)

    def draw(self, grid: Grid) -> None:
        grid.clear()
        t = self.now
        R, C = self.R, self.C

        # The night scenery is the backdrop (see backdrop()); until it fades in, a hint.
        if self.night <= 0.01 and self.twirl_total == 0 and not self.dismantling and t - self.blank_since > 0.8:
            k = min(1.0, (t - self.blank_since - 0.8) / 1.5) * (0.75 + 0.25 * math.sin(t * 2.0))
            hint = "~  twirl a finger to grow a tree  ~"
            grid.text(R // 2 - 3, (C - len(hint)) // 2, hint, scale(GOLD, 0.85 * k), 0.12 * k)

        # --- a falling present's shadow, darkening and gathering in as it nears the snow
        for p in self.presents:
            if p.base is not None or p.resting:
                continue
            gap = max(0.0, p.row - p.y)
            k = 1.0 - min(1.0, gap / 14.0)
            k = k * k
            bottom = p.row + p.h - 1
            half = p.w / 2 * (0.55 + 0.45 * k)
            mid = p.col + p.w / 2 - 0.5
            for c in range(int(mid - half), int(mid + half) + 1):
                e = 1.0 - abs(c - mid) / max(half, 1.0)
                if e > 0 and 0 <= bottom < R and 0 <= c < C and not grid.occupied[bottom, c]:
                    grid.put(bottom, c, "=" if k * e > 0.5 else ("-" if k * e > 0.2 else "."),
                             scale(rgb(40, 50, 90), 0.4 + 0.6 * k * e))

        # --- presents on the far side of the tree go down first, so the tree hides them
        order = sorted((p for p in self.presents if self._settled(p)), key=lambda p: -p.z)
        for p in order:
            if p.behind:
                self._draw_present(grid, p)

        # --- tree body (the characters that have landed), with snow settled on the tops
        # of the branches, brighter once lit, and a pulse when it completes
        chars, colors, mask = self.tree
        on = self.landed2d
        if self.build > 0:
            cap = np.clip((self.tree_snow * self.cell_up - self.cell_thr) / 0.12, 0, 1)
            cap = cap * cap * (3 - 2 * cap)
            snowy = cap > 0.5
            cap = (cap * 0.85)[..., None]
            lit = 1.0 + 0.12 * self.progress
            if self.built_at is not None and not self.dismantling:
                lit += 0.6 * math.exp(-4.0 * (t - self.built_at))
            # A soft gust of light ripples across the needles now and then.
            shimmer = 1.0 + 0.07 * np.sin(t * 1.3 - self.tree_wave) * (0.5 + 0.5 * math.sin(t * 0.31))
            tinted = np.minimum(colors * lit * shimmer, 255) * (1 - cap) + np.array(SNOW, np.float32) * cap
            glyphs = np.where(snowy & (chars == 0), np.uint8(ord("~") - FIRST), chars) if snowy.any() else chars
            # The body itself is painted per pixel under the grid (see tree_layer), so the
            # tree's cells have no background of their own: whatever was there is covered.
            grid.blit(on, glyphs, tinted, self.tree_bold)
            grid.bgmask[on] = False
            self._tree_lit = lit
            if not self.dismantling and self.fs is not None:
                # A white flash ripples up the tree as characters land.
                f = self.fl
                clock = self.build                            # keeps running after it's built
                if self.built_at is not None:
                    clock += self.BUILD_RATE * (t - self.built_at)
                since = clock - f["end"]
                fl = self.landed & (since < 0.07)
                if fl.any():
                    k = (1.0 - since[fl] / 0.07)[:, None].astype(np.float32)
                    fr, fc = f["r"][fl], f["c"][fl]
                    base = grid.colors[fr, fc]
                    grid.colors[fr, fc] = base + (np.array(WHITE, np.float32) - base) * 0.7 * k
                    grid.glow[fr, fc] += base * 0.5 * k
            for tier, t0 in self.hem_flashes:                # a tier locking in: a band of
                u = (t - t0) / 0.6                            # light runs round its hem from
                sel = on & (self.cell_tier == tier) & self.cell_hem      # the front to the back
                if sel.any():
                    ph = self.cell_phi[sel]
                    pos = u * 3.6
                    k = np.exp(-((ph - pos) / 0.45) ** 2) + 0.3 * (ph < pos)
                    k = (k * (1.0 - 0.6 * u))[:, None].astype(np.float32)
                    seg = grid.colors[sel]
                    grid.colors[sel] = seg + (np.array(WHITE, np.float32) - seg) * np.minimum(0.75 * k, 0.9)
                    grid.glow[sel] += np.array(scale(MINT, 0.45), np.float32) * k

        # --- lights, tinsel, ornaments (only on parts of the tree that are there, and
        # only on the side facing the camera; lights round the back glow through faintly)
        prev, cur, fade = self.light_mode()
        spill = np.zeros((R, C, 3), np.float32) if self.progress > 0 else None
        built = self.built
        halos = []                                        # bulb glow, placed sub-cell (sprites)
        for i, it in enumerate(self.items):
            if it.shown_at is None or not (0 <= it.r < R and 0 <= it.c < C):
                continue
            if mask[it.r, it.c]:
                if not on[it.r, it.c]:
                    continue
            elif not built:
                continue
            v = it.vk                                     # fades round the silhouette
            if v < 0.03:
                if it.kind == "bulb" and built and not it.vis:      # glowing through from behind
                    b0, c0 = self._bulb(it, cur)
                    grid.glow[it.r, it.c] += np.array(scale(c0, 0.10 * b0), np.float32)
                continue
            flash = max(0.0, 1 - (t - it.shown_at) / 0.5)
            if it.kind == "tinsel":
                hi = max(0.0, math.cos(it.u * 60 - t * 3)) ** 6
                col = mix(scale(it.color, 0.65 + 0.35 * hi), WHITE, 0.4 * hi)
                grid.put(it.r, it.c, it.ch, scale(col, v), (0.08 + 0.35 * hi + flash) * v, bold=True)
            elif it.kind == "wire":
                grid.put(it.r, it.c, ".", scale(it.color, v))
            elif it.kind == "bulb":
                b0, c0 = self._bulb(it, prev)
                b1, c1 = self._bulb(it, cur)
                b, col = b0 + (b1 - b0) * fade, mix(c0, c1, fade)
                b = min(1.0, b + 0.8 * self.star_flash())       # a clap flares every light
                col = mix(scale(col, 0.45 + 0.55 * b), WHITE, 0.6 * flash)
                grow = min(1.0, (t - it.shown_at) / 0.25)         # fades up as it's lit
                grow = grow * grow * (3 - 2 * grow) * v
                g = (0.3 + 0.7 * b) * grow + 0.7 * flash * v
                grid.put(it.r, it.c, "o", scale(col, 0.3 + 0.7 * grow), 0.35 * g, bold=True)
                halos.append((i, col, 0.65 * g))
                if spill is not None:                     # its light falls on the branches
                    spill[it.r, it.c] += np.array(col, np.float32) * (0.35 + 0.65 * b) * grow
            else:  # fairy sparkle, fading smoothly in and out
                b = max(0.0, math.sin(t * it.speed * 0.5 + it.phase)) ** 2 * v
                if b > 0.03:
                    grid.put(it.r, it.c, "+", scale(it.color, b), 0.35 * b, bold=True)
        self._halos = halos

        for o in self.ornaments:
            if (o.shown_at is not None and o.vk > 0.03 and 0 <= o.r < R and 0 <= o.c < C
                    and on[o.r, o.c]):
                self._draw_ornament(grid, o, t)

        self._spill = None
        if spill is not None and spill.any():            # coloured light pooling on the needles
            self._spill = cv2.GaussianBlur(spill, (0, 0), sigmaX=1.6, sigmaY=0.9)     # (tree_layer)

        # --- presents in front, snow, star
        for p in order:
            if not p.behind:
                self._draw_present(grid, p)

        front_row = self.base_row - 2
        for f in self.flakes:
            r, c = int(f.y), int(round(f.x))
            if not (0 <= r < R and 0 <= c < C):
                continue
            if f.layer == 0:
                if grid.occupied[r, c]:
                    continue                                  # far flakes stay behind the scene
                ch = "."
            elif f.layer == 1:
                if mask[r, c] and on[r, c] and f.land < front_row:
                    continue                                  # falling behind the tree
                ch = "+'"[int(t * 3 + f.phase) % 2]
            else:
                ch = "*+*."[int(t * 5 + f.phase) % 4]
            grid.put(r, c, ch, scale(SNOW, f.bright), 0.12 if f.layer == 2 else 0.0, bold=f.layer == 2)
        for r, c, t0 in self.puffs:
            k = 1 - (t - t0) / 0.3
            grid.put(r, c, "," if k > 0.5 else ".", scale(SNOW, 0.8 * k))

        self._draw_star(grid)

        # --- warm pool of light on the snow under a lit tree
        if self.progress > 0 and self.build > 0:
            pulse = (0.8 + 0.2 * math.sin(t * 2.0)) * min(1.0, self.build)
            half = int(self.hw.max()) + 4
            g = self.ground
            grid.glow[g - 2:g + 2, max(0, self.cx - half):self.cx + half + 1] += np.array(
                scale(rgb(255, 170, 90), 0.05 * self.progress * pulse), np.float32)

        if self.toast_text and t - self.toast_t < 1.8:
            a = 1.0 - max(0.0, (t - self.toast_t - 1.2) / 0.6)
            grid.text(1, 2, f" {self.toast_text} ", scale(GOLD, a), 0.5 * a, opaque_spaces=True, bold=True,
                      bg=(4.0, 3.0, 3.0))

    # ================================================================ sprites

    def sprites(self, cell_w: int, cell_h: int) -> Sprites | None:
        """Everything in motion this frame, as free-moving glyphs (positions in cells)."""
        t = self.now
        parts: list[tuple] = []        # (x, y, glyph idx, colors (n,3), glow (n,3))

        def add(x, y, idx, col, glow=None, bg=None):
            x = np.atleast_1d(np.asarray(x, np.float32))
            n = len(x)
            if n == 0:
                return
            col = np.broadcast_to(np.asarray(col, np.float32), (n, 3))
            glow = np.zeros((n, 3), np.float32) if glow is None else np.broadcast_to(
                np.asarray(glow, np.float32), (n, 3))
            bg = np.zeros((n, 3), np.float32) if bg is None else np.broadcast_to(
                np.asarray(bg, np.float32), (n, 3))
            parts.append((x, np.broadcast_to(np.asarray(y, np.float32), (n,)),
                          np.broadcast_to(np.asarray(idx, np.intp), (n,)), col, glow, bg))

        self._sky_sprites(add, cell_w, cell_h)
        self._sleigh_sprites(add)
        self._flight_sprites(add)
        self._bulb_sprites(add)
        self._vortex_sprites(add)
        self._path_sprites(add)
        self._star_sprites(add)
        mask = self.tree[2]
        for p in self.presents:                       # presents in motion glide, not hop
            sq = t - p.bounce_t
            if p.base is None and 0 <= sq < 0.45:      # a ring of snow dust puffs out on impact
                tau = sq / 0.45
                rx = p.w / 2 + 1 + 9 * (1 - (1 - tau) ** 2) * (0.5 + 0.5 * p.impact)
                phi = np.linspace(0, 2 * math.pi, 40, endpoint=False)
                cx_, cy_ = p.col + p.w / 2 - 0.5, p.row + p.h - 1.0
                x = cx_ + rx * np.cos(phi)
                y = cy_ + 0.22 * rx * np.sin(phi) + 0.3
                keep = (np.sin(phi) > 0) | (np.abs(x - cx_) > p.w / 2)    # not over the box
                col = np.array(SNOW, np.float32) * (0.75 * (1 - tau) ** 1.5 * (0.4 + 0.6 * p.impact))
                add(x[keep], y[keep], np.where(np.arange(40)[keep] % 3 == 0, ord("'") - FIRST, ord(".") - FIRST),
                    col, col * 0.2)
            if not self._settled(p) and p.sprite and not p.held:
                dr, dc, idx, col, bg = p.sprite
                x, y = p.x + dc, p.y + dr
                if 0 <= sq < 0.14:                    # squashes as it lands, then springs back
                    q = math.sin(math.pi * sq / 0.14) * p.impact
                    y = y + q * 0.9 * (1 - dr / max(1, p.h - 1))
                    col = np.where((dr <= p.depth)[:, None], col + (255 - col) * 0.35 * q, col)
                if p.behind:                          # going down behind the tree
                    r = np.clip(np.round(y).astype(int), 0, self.R - 1)
                    c = np.clip(np.round(x).astype(int), 0, self.C - 1)
                    keep = ~mask[r, c]
                    x, y, idx, col, bg = x[keep], y[keep], idx[keep], col[keep], bg[keep]
                add(x, y, idx, col, None, bg)

        for q in self.particles:
            k = q.life / q.max_life
            ch = "*" if k > 0.6 else ("+" if k > 0.3 else ".")
            col = scale(q.color, 0.4 + 0.6 * k)
            add(q.x, q.y, ord(ch) - FIRST + (N_GLYPHS if k > 0.6 else 0), col, scale(col, 0.6 * k))

        if self.built_at is not None and not self.dismantling and t - self.built_at < 1.1:
            tau = (t - self.built_at) / 1.1                 # a shockwave rolls out over the snow
            rad = 3 + 75 * (1 - (1 - tau) ** 2.2)
            phi = np.linspace(0, 2 * math.pi, 220, endpoint=False)
            ring = np.stack([rad * np.cos(phi), np.full_like(phi, 0.3), rad * np.sin(phi)], 1).astype(np.float32)
            pc, pr, _ = self.camera.project(ring)
            r = np.clip(pr.astype(int), 0, self.R - 1)
            c = np.clip(pc.astype(int), 0, self.C - 1)
            keep = ~((np.sin(phi) > 0) & mask[r, c])        # hidden behind the tree
            k = (1 - tau) ** 1.5
            idx = np.where(np.arange(220) % 5 == 0, ord("*") - FIRST, ord(".") - FIRST)
            col = np.array(mix(MINT, WHITE, 0.5), np.float32) * k
            add(pc[keep] - 0.5, pr[keep] - 0.5, idx[keep], col, col * 0.5)

        if not parts:
            return None
        xs, ys, idx, cols, glows, bgs = (np.concatenate(z) for z in zip(*parts))
        return Sprites(xs * cell_w, ys * cell_h, idx, cols, glows, bgs if bgs.any() else None)

    def _sky_sprites(self, add, cell_w: int, cell_h: int) -> None:
        """Twinkling stars and shooting stars, sliding with the far backdrop."""
        night = _smootherstep(self.night)
        if night < 0.01:
            return
        t = self.now
        ox, oy = self.camera.sky_offset()
        ox, oy = ox / cell_w, oy / cell_h
        s = self.sky_arr
        if len(s):
            b = 0.5 + 0.5 * np.sin(t * s[:, 4] + s[:, 3])
            x, y = s[:, 1] + ox, s[:, 0] + oy
            r = np.clip(np.round(y).astype(int), 0, self.R - 1)
            c = np.clip(np.round(x).astype(int), 0, self.C - 1)
            ok = (b > 0.15) & ~self.tree[2][r, c] & (y < self.far_ridge_at(x) - 0.5)
            col = np.array(SKY_STAR, np.float32)[None] * (night * s[:, 5] * (0.4 + 0.6 * b))[:, None]
            twinkly = np.isin(s[:, 2].astype(int), (ord("+") - FIRST, ord("*") - FIRST))
            glow = col * (0.12 * b * twinkly)[:, None]
            add(x[ok], y[ok], s[ok, 2].astype(np.intp), col[ok], glow[ok])
        if self.meteor is not None:
            m = self.meteor
            k = (1.0 - (t - m.t0) / m.life) * night
            n = math.hypot(m.vx, m.vy)
            i = np.arange(16, dtype=np.float32)
            x = m.x - m.vx / n * i * 0.8 + ox
            y = m.y - m.vy / n * i * 0.8 * 0.57 + oy
            fall = 1 - i / 16
            idx = np.where(i == 0, ord("*") - FIRST + N_GLYPHS, np.where(i < 9, ord("-") - FIRST, ord(".") - FIRST))
            col = np.array(WHITE, np.float32)[None] * (k * fall)[:, None]
            ok = y < self.far_ridge_at(x) - 0.5                # behind the mountains
            add(x[ok], y[ok], idx[ok], col[ok], col[ok] * 0.7)

    def _sleigh_sprites(self, add) -> None:
        """Santa's sleigh and the eight reindeer galloping ahead of it in pairs, with reins."""
        s = self.sleigh
        if s is None:
            return
        t, d = self.now, s.dir
        left_r = s.x - SACK_DC                       # laid out flying right, then mirrored

        def screen(cr):
            return cr if d > 0 else 2 * s.x - cr - 1

        key = "idx_r" if d > 0 else "idx_l"
        y0 = float(self._sleigh_y(s, s.x))
        pts = []                                     # harness points, for the reins
        for i in range(3, -1, -1):                   # the lead pair first, so nearer ones overlap
            ph = t * 9.0 + i * 1.3
            pa = _PAIR_ART[int(ph // math.pi) % 2]
            c0 = left_r + TEAM_GAP + i * PAIR_SPACING
            y = float(self._sleigh_y(s, screen(c0 + 5))) + 2 + 0.35 * math.sin(ph)
            tw = 0.5 + 0.5 * math.sin(t * 13 + i * 2.1)
            add(screen(c0 + pa["dc"]), y + pa["dr"], pa[key], pa["col"], pa["col"] * (pa["bell"] * 0.6 * tw)[:, None])
            pts.append((c0, y + 2))
        sa = _SLEIGH_ART
        add(screen(left_r + sa["dc"]), y0 + sa["dr"], sa[key], sa["col"], None, sa["bg"])
        # Reins: from Santa's hands to the first pair, and on from pair to pair.
        pts.append((left_r + 13, y0 + 3))
        pts.sort()
        rein = np.array(GOLD_DIM, np.float32)
        for (ca, ya), (cb, yb) in zip(pts, pts[1:]):
            a = ca + (PAIR_W - 2 if ca > left_r + 14 else 1)
            n = max(1, int(cb - a))
            cs = a + np.arange(n, dtype=np.float32)
            ys = ya + (yb - ya) * (cs - ca) / max(1e-3, cb - ca) + 0.25 * np.sin(np.pi * (cs - a) / n)
            add(screen(cs), ys, ord("-") - FIRST, rein * 0.8)

    def far_ridge_at(self, x: np.ndarray) -> np.ndarray:
        c = np.clip(np.round(x).astype(int), 0, self.C - 1)
        return np.asarray(self.far_ridge, np.float32)[c]

    def _flight_sprites(self, add) -> None:
        """The tree characters flying in on the vortex (or back out on reset): each spirals
        round the trunk in 3D, through the camera, and lands exactly on its cell."""
        f, s = self.fl, self.fs
        if s is None:
            return
        fly = (s > 0) & (s < 1)
        if not fly.any():
            return
        t = self.now
        sel = np.nonzero(fly)[0]
        s = s[sel]
        phi, rho, y0, rho0, lift, turns = (f[k][sel] for k in ("phi", "rho", "y", "rho0", "lift", "turns"))
        offc, offr = f["offc"][sel], f["offr"][sel]
        own, spark = f["color"][sel], f["spark"][sel]
        back = -1.0 if self.dismantling else 1.0             # trail lies where it came from
        yaw = self.camera._last[0] + self._spin_q
        if self.dismantling:                                  # the fast spin flings them wide
            rho0 = rho0 + 0.25 * self.H * min(1.0, abs(self.spin_vel) / 5.0)

        def place(sv):
            e = _smootherstep(sv)
            th = phi - self.spin * (1 - e) * turns
            rr = rho0 + (rho - rho0) * e
            yy = y0 + lift * (1 - e)
            P = np.stack([rr * np.cos(th), yy, rr * np.sin(th)], 1).astype(np.float32)
            pc, pr, _ = self._tp(P)
            front = 0.5 - 0.5 * np.sin(th + yaw)              # 1 in front of the trunk, 0 behind
            bright = 0.22 + 0.78 * front
            bright = bright + (1 - bright) * e * e
            return pc - 0.5 + offc * e, pr - 0.5 + offr * e, bright, e

        x, y, bright, e = place(s)
        alpha = np.clip(s / 0.12, 0, 1)
        if self.dismantling:
            alpha *= 0.3 + 0.7 * e
        k = np.clip((s - 0.45) / 0.5, 0, 1)[:, None]          # sparkle -> its own colour
        a = (bright * alpha)[:, None]
        col = (spark * (1 - k) * 0.9 + own * k) * a
        glow = spark * ((1 - k) * 0.16) * a
        sparkle = _gidx(".+*+")[(f["phase"][sel] + int(t * 14)) % 4] + N_GLYPHS
        idx = np.where(s < 0.55, sparkle, f["glyph"][sel])
        add(x, y, idx, col, glow)                             # (its body fades in: tree_layer)

        for n, d in enumerate((0.035, 0.07, 0.105)):          # motion-blur trail
            st = np.clip(s - back * d, 0, 1)
            tx, ty, tb, _ = place(st)
            fade = (0.5 - 0.14 * n) * (1 - k[:, 0] * 0.8) * alpha * tb
            add(tx, ty, ord("." if n else "+") - FIRST, spark * fade[:, None])

    def _bulb_sprites(self, add) -> None:
        """Each bulb's glow at its exact spot, so the light glides as the tree turns; when
        it spins fast the bulbs streak along behind themselves."""
        halos = getattr(self, "_halos", None)
        if not halos:
            return
        ids = np.array([h[0] for h in halos], np.intp)
        col = np.array([h[1] for h in halos], np.float32)
        g = np.array([h[2] for h in halos], np.float32)[:, None]
        items = self.items
        x = np.array([items[i].x for i in ids], np.float32)
        y = np.array([items[i].y for i in ids], np.float32)
        add(x, y, ord(" ") - FIRST, (0, 0, 0), col * g)
        w = abs(self.spin_vel)
        if w <= 1.0:
            return
        k = min(1.0, (w - 1.0) / 1.5)
        P = self.item_P[ids]
        yaw = self.camera._last[0] + self._spin_q
        for n in (1, 2, 3):
            pc, pr, _ = self.camera.project(P, yaw=yaw - n * self.spin_vel * 0.022)
            fade = k * (0.55 - 0.14 * n) * np.minimum(1.0, g[:, 0] * 2)
            add(pc - 0.5, pr - 0.5, ord("-" if n < 3 else ".") - FIRST, col * fade[:, None],
                col * (0.25 * fade)[:, None])

    def _vortex_sprites(self, add) -> None:
        """Wind ribbons whirling round the tree, and the seed of light at its foot."""
        t = self.now
        cam, m = self.camera, self.model
        if self.dismantling:
            alpha = 1.0
        elif not self.committed:
            alpha = 0.55 * min(1.0, self.twirl_total / self.COMMIT)
        elif self.built_at is None:
            alpha = 1.0
        else:
            alpha = max(0.0, 1.0 - (t - self.built_at) / 0.9)
        if self.twirl_total > 0 and (not self.committed or self.build < 0.25) and not self.dismantling:
            k = (0.4 + 0.6 * min(1.0, self.twirl_total / self.COMMIT)) if not self.committed \
                else 1.0 - self.build / 0.25
            pulse = 0.8 + 0.2 * math.sin(t * 9)
            sx, sy = self.seed_pos
            add(sx, sy, ord("*") - FIRST + N_GLYPHS, scale(WHITE, k * pulse), scale(GOLD, 2.2 * k * pulse))
            a = self.vortex_angle * 2.2 + np.arange(6) * (2 * math.pi / 6)
            rr = 1.5 + 1.0 * min(1.0, self.twirl_total / self.COMMIT)
            ring = np.stack([rr * np.cos(a), np.full_like(a, m.tub_h + 1.6), rr * np.sin(a)], 1).astype(np.float32)
            pc, pr, _ = cam.project(ring)
            add(pc - 0.5, pr - 0.5, ord("+") - FIRST, np.array(MINT, np.float32) * k, np.array(MINT, np.float32) * 0.4 * k)
        if alpha <= 0.01:
            return
        rb = self.ribbons
        v = (rb["v"] - rb["rise"] * t) % 1.0
        y_hi, y_lo = m.y_top + 5, 1.0
        yy = y_hi - v * (y_hi - y_lo)
        rho = np.maximum(m.envelope(yy), m.tub_r) + rb["extra"] * (1.3 - 0.6 * v)
        energy = 1.0 + 0.8 * self.vortex_energy
        mask = self.tree[2]
        for n in range(5):
            th = rb["phase"] + self.vortex_angle * rb["speed"] - self.spin * n * 0.06 * energy
            P = np.stack([rho * np.cos(th), yy, rho * np.sin(th)], 1).astype(np.float32)
            pc, pr, _ = cam.project(P)
            front = 0.5 - 0.5 * np.sin(th)
            r = np.clip(pr.astype(int), 0, self.R - 1)
            c = np.clip(pc.astype(int), 0, self.C - 1)
            keep = (front > 0.5) | ~mask[r, c]                 # round the back, behind the tree
            kk = alpha * (0.15 + 0.85 * front) * (1 - n / 5) * 0.8
            fr = (front > 0.5) & (np.abs(np.cos(th)) < 0.85)
            idx = np.where(fr, ord("-") - FIRST, ord(".") - FIRST)
            col = rb["color"] * kk[:, None]
            add(pc[keep] - 0.5, pr[keep] - 0.5, idx[keep], col[keep], col[keep] * (0.25 if n == 0 else 0.0))

    def _path_sprites(self, add) -> None:
        """The comet racing down the light string to the newest bulb, and the sweep back
        up once the tree is fully lit. They glide along the string in 3D and dim while
        it runs round the back of the tree."""
        px, py, vis = self.comet_xy
        if not len(px):
            return
        t = self.now
        ar = np.arange(len(px), dtype=np.float32)

        def at(fi):
            fi = np.clip(fi, 0, len(px) - 1)
            return np.interp(fi, ar, px), np.interp(fi, ar, py), np.interp(fi, ar, vis)

        heads = []
        if t < self.comet_until and self.built:
            heads.append((float(np.interp(self.comet_u, self.comet_us, ar)), 1.0, GOLD))
        if self.sweep_t is not None and t - self.sweep_t < 1.3 and self.built:
            u = 1.0 - (t - self.sweep_t) / 1.3
            heads.append((float(np.interp(u, self.comet_us, ar)), -1.0, WHITE))
        for fi, direction, color in heads:
            k = np.arange(8, dtype=np.float32)
            x, y, v = at(fi - direction * k * 1.1)
            fall = (1 - k / 8) * (0.15 + 0.85 * v)
            col = np.array([mix(color, WHITE, float(q)) for q in (1 - k / 8)], np.float32) * fall[:, None]
            idx = np.where(k == 0, ord("*") - FIRST + N_GLYPHS, np.where(k < 3, ord("+") - FIRST, ord(".") - FIRST))
            add(x, y, idx, col, col * 0.8)

    def _draw_ornament(self, grid: Grid, o: Ornament, t: float) -> None:
        age = t - o.shown_at
        v = o.vk                                             # fades round the silhouette
        flash = max(0.0, 1 - age / 0.5) * v
        if age < 0.07:                                       # drops in from above
            grid.put(o.r - 2, o.c, ".", scale(WHITE, v), v)
            return
        if age < 0.14:
            grid.put(o.r - 1, o.c, "o", scale(mix(o.color, WHITE, 0.6), v), v, bold=True)
            return
        gph = ((t + o.phase) % o.period) / 0.35                    # a smooth glint, not a blink
        glint = (math.sin(math.pi * gph) ** 2 if gph < 1 else 0.0) * v
        # Hanging on its hook: an idle sway, plus the pendulum the spin sets going.
        idle = math.sin(t * 1.3 + o.phase) * (0.7 if age > 0.8 else 1.0)
        if age < 0.8:
            idle = math.sin(age * 22) * (1 - age / 0.8) + idle * age / 0.8
        swing = 0.55 * idle + 1.6 * o.swing
        if o.kind == "bauble":
            hook = "/" if swing > 0.45 else ("\\" if swing < -0.45 else "'")
            dc = 0 if abs(o.swing) < 0.42 else (1 if o.swing > 0 else -1)   # swung right out
            grid.put(o.r - 1, o.c, hook, scale(GOLD_DIM, 0.9 * v))
            grid.put(o.r, o.c - 1 + dc, "(", scale(o.color, 0.55 * v))
            grid.put(o.r, o.c + 1 + dc, ")", scale(o.color, 0.55 * v))
            grid.put(o.r, o.c + dc, "O", scale(mix(o.color, WHITE, 0.7 * glint), v),
                     0.15 * v + 0.9 * glint + flash, bold=True)
        elif o.kind == "small":
            grid.put(o.r, o.c, "o", scale(mix(o.color, WHITE, 0.6 * glint), v), 0.12 * v + 0.5 * glint + flash,
                     bold=True)
        elif o.kind == "cane":
            stripe = 0.5 + 0.5 * math.sin(t * 2.4 + o.phase)
            grid.put(o.r, o.c, "J", scale(mix(RED, WHITE, stripe), v), 0.08 * v + flash, bold=True)
        elif o.kind == "bow":
            grid.put(o.r, o.c - 1, ">", scale(o.color, v), 0.05 * v + flash, bold=True)
            grid.put(o.r, o.c, "o", scale(o.color, 0.7 * v), 0.05 * v + flash)
            grid.put(o.r, o.c + 1, "<", scale(o.color, v), 0.05 * v + flash, bold=True)
        else:  # gingerbread
            grid.put(o.r, o.c, "8", scale(o.color, v), 0.05 * v + flash, bold=True)

    def _draw_present(self, grid: Grid, p: Present) -> None:
        t = self.now
        age = t - (p.landed_at or t)
        wiggle = age < 1.0 or ((t + p.phase) % 4.0) < 0.35     # the bow shakes after landing
        bow = BOW_FRAMES[int(t * 10) % 2] if wiggle else BOW_FRAMES[0]
        r0, c0 = int(round(p.y)), int(round(p.x))
        band = p.depth + 1 + (p.h - p.depth - 2) // 2
        # A glint runs along the ribbon every few seconds.
        glint = int(((t + p.phase) % 3.5) * 24) - 2
        warm = 0.92 + 0.08 * math.sin(t * 2.0 + p.phase)       # lit by the tree
        for dr, dc, ch, col, bold, bg in p.cells:
            if dr == 0 and abs(dc - p.bow_c) <= 2:
                ch = bow[dc - p.bow_c + 2]
            r = r0 + dr
            c = c0 + dc
            if not (0 <= r < self.R and 0 <= c < self.C):
                continue
            col = scale(col, warm)
            bg = scale(bg, warm) if bg is not None else None
            glow = 0.0
            if dr == band and abs(dc - glint) <= 1 and dc < p.w - p.depth:
                k = 1.0 - abs(dc - glint) * 0.5
                col, glow = mix(col, WHITE, 0.7 * k), 0.4 * k
                if bg is not None:
                    bg = mix(bg, WHITE, 0.3 * k)
            k = self.caps[r, c]
            if k > 0.2:                                   # snow settled on the lid
                col = mix(col, SNOW, min(0.85, k))
                if bg is not None:
                    bg = mix(bg, scale(SNOW, 0.8), min(0.85, k))
            grid.put(r, c, ch, col, glow, bold, bg)
        # An occasional sparkle pops off the bow.
        if ((t + p.phase * 1.7) % 5.0) < 0.2:
            grid.put(r0 - 1, c0 + p.bow_c + (1 if int(p.phase * 10) % 2 else -1), "+", WHITE, 0.8)

    # ================================================================ star

    def star_flash(self) -> float:
        """1 right after a clap, fading out over about a second."""
        last = max(self.star_t or -10.0, self.star_spin_t)
        return math.exp(-3.0 * max(0.0, self.now - last)) if self.star_t is not None else 0.0

    def _star_state(self):
        """Size, rotation and flip of the star this frame."""
        t = self.now
        age = t - self.star_t
        size = 1.0 - math.exp(-7.0 * age) * math.cos(16.0 * age)        # elastic pop-in
        size *= 1.0 + 0.025 * math.sin(t * 2.1)                         # breathing
        rot = -2.5 * math.exp(-5.0 * age)                               # spins into place
        k = min(1.0, (t - self.star_spin_t) / 0.9)                      # re-clap: one full flip
        turn = 2 * math.pi * (k * k * (3 - 2 * k))
        turn += 0.22 * math.sin(t * 0.7)                                # slow idle wobble
        turn += self.tree_angle + self.camera._last[0]                  # it turns with the tree
        flip = math.cos(turn)
        flip = math.copysign(max(0.1, abs(flip)), flip)                 # edge-on: a bright sliver
        # The light drifts so the facets shimmer, and they catch it as the star turns.
        light = math.radians(-125 + 25 * math.sin(t * 0.9)) + 0.6 * math.sin(turn)
        return size, rot, flip, light

    def _draw_star(self, grid: Grid) -> None:
        """A solid, beveled five-pointed star: ten facets shaded by which way they face,
        rasterised into the cells' backgrounds, with ASCII edges, ridge lines and twinkles
        on top."""
        self._star = None
        if self.star_t is None or self.now - self.star_t < 0.02:
            return
        t = self.now
        size, rot, flip, light = self._star_state()
        CW, CH = 8, 14                                    # geometry in pixel-like units
        sr, scol = self.star_center
        rows, cols = 21, 39
        r0, c0 = int(round(sr)) - rows // 2, self.cx - cols // 2
        cxp, cyp = (scol - c0 + 0.5) * CW, (sr - r0 + 0.5) * CH
        Ro, Ri = 6.1 * CH * size, 6.1 * CH * size * 0.45
        S = 4                                             # supersampling
        ang_o = [-math.pi / 2 + rot + k * 2 * math.pi / 5 for k in range(5)]
        outer = [(cxp + Ro * math.cos(a) * flip, cyp + Ro * math.sin(a)) for a in ang_o]
        inner = [(cxp + Ri * math.cos(a + math.pi / 5) * flip, cyp + Ri * math.sin(a + math.pi / 5)) for a in ang_o]
        L = (math.cos(light), math.sin(light))
        hi = np.zeros((rows * CH * S // 4, cols * CW * S // 4, 3), np.float32)   # 1 px per 4/S units
        cov = np.zeros(hi.shape[:2], np.float32)
        ridge = np.zeros(hi.shape[:2], np.float32)
        f = S / 4 * 16                                    # fixed-point scale (shift=4)

        def pts(*ps):
            return np.array([[int(x * f), int(y * f)] for x, y in ps], np.int32)

        dark, mid, light_c = (np.array(c, np.float32) for c in (STAR_DARK, STAR_MID, STAR_LIGHT))
        for k in range(5):
            o, i_next, i_prev = outer[k], inner[k], inner[k - 1]
            for a, b in ((o, i_next), (i_prev, o)):
                ex, ey = b[0] - a[0], b[1] - a[1]
                n = math.hypot(ex, ey) or 1.0
                nx, ny = ey / n, -ex / n                  # facet's outward normal
                if nx * (a[0] - cxp) + ny * (a[1] - cyp) < 0:
                    nx, ny = -nx, -ny
                d = nx * L[0] + ny * L[1]                 # -1 facing away .. 1 facing the light
                col = dark + (mid - dark) * (d + 1) if d < 0 else mid + (light_c - mid) * d
                cv2.fillPoly(hi, [pts((cxp, cyp), a, b)], col.tolist(), cv2.LINE_AA, shift=4)
                cv2.fillPoly(cov, [pts((cxp, cyp), a, b)], 1.0, cv2.LINE_AA, shift=4)
            cv2.line(ridge, tuple(pts((cxp, cyp))[0]), tuple(pts(o)[0]), 1.0, max(1, S // 2), cv2.LINE_AA, shift=4)
        # A sheen sweeps across every few seconds.
        sweep = ((t - (self.star_t or 0)) % 3.2) / 1.1
        if sweep < 1.0:
            yy, xx = np.mgrid[0:hi.shape[0], 0:hi.shape[1]].astype(np.float32)
            diag = (xx * 0.7 + yy * 0.5) / (hi.shape[1] * 0.7 + hi.shape[0] * 0.5)
            band = np.exp(-((diag - (sweep * 1.4 - 0.2)) / 0.05) ** 2) * cov
            hi += band[..., None] * np.array(WHITE, np.float32) * 0.55
        cell_col = cv2.resize(hi, (cols, rows), interpolation=cv2.INTER_AREA)
        cell_cov = cv2.resize(cov, (cols, rows), interpolation=cv2.INTER_AREA)
        cell_ridge = cv2.resize(ridge, (cols, rows), interpolation=cv2.INTER_AREA)
        gy, gx = np.gradient(cell_cov)
        boost = 1.0 + 1.0 * self.star_flash()
        pulse = 1.0 + 0.15 * math.sin(t * 3.0)
        rr, cc = np.nonzero(cell_cov > 0.05)
        r_abs, c_abs = rr + r0, cc + c0
        ok = (r_abs >= 0) & (r_abs < self.R) & (c_abs >= 0) & (c_abs < self.C)
        rr, cc, r_abs, c_abs = rr[ok], cc[ok], r_abs[ok], c_abs[ok]
        cv_ = cell_cov[rr, cc]
        avg = cell_col[rr, cc] / np.maximum(cv_, 1e-3)[:, None]
        bg = cell_col[rr, cc] * 0.92
        # Which ridge (centre -> tip) each cell is nearest in angle, for ridge glyphs.
        ang = np.arctan2((rr + 0.5) * CH - cyp, (cc + 0.5) * CW - cxp)
        ridge_dirs = np.array([math.atan2(o[1] - cyp, o[0] - cxp) for o in outer])
        near = np.argmin(np.abs(np.angle(np.exp(1j * (ang[:, None] - ridge_dirs[None, :])))), axis=1)
        edge_deg = np.degrees(np.arctan2(gy[rr, cc] / CH, gx[rr, cc] / CW)) + 90
        tw_seed = int(t * 3)
        for i in range(len(rr)):
            r, c, k = int(r_abs[i]), int(c_abs[i]), float(cv_[i])
            glow = 0.08 * pulse * boost * k
            ch, col, bold = " ", WHITE, False
            if 0.2 < k < 0.72:                             # outline: smooth the diagonal edges
                g = _line_glyph(edge_deg[i])
                if g in "/\\":
                    ch, col, bold = g, mix(STAR_LIGHT, WHITE, 0.25), True
            elif k >= 0.72 and cell_ridge[rr[i], cc[i]] > 0.25:   # a crease from the centre to a tip
                ch = _line_glyph(math.degrees(ridge_dirs[near[i]]))
                col = mix(tuple(avg[i]), STAR_LIGHT, 0.45)
            elif k >= 0.72 and _hash01(r, c, tw_seed) < 0.05:     # facets twinkle here and there
                ch, col, bold, glow = "*", WHITE, True, glow + 0.4
            grid.put(r, c, ch, col, glow, bold, tuple(float(v) for v in bg[i]))
            grid.glow[r, c] += avg[i] * 0.04 * boost * k
        cr, cc_ = int(round(sr)), int(round(scol))       # bright heart
        grid.put(cr, cc_, "*", WHITE, 0.6 * boost, True, tuple(float(v) for v in cell_col[cr - r0, cc_ - c0]))
        self._star = {"cx": (c0 * CW + cxp), "cy": (r0 * CH + cyp), "Ro": Ro, "outer": [
            (c0 * CW + x, r0 * CH + y) for x, y in outer], "flip": flip}

    def _star_sprites(self, add) -> None:
        """Rotating light rays, tip twinkles, orbiting sparkles, a lens streak and the
        shockwave of a clap: all free-moving, so they turn smoothly."""
        st = self._star
        if st is None:
            return
        t = self.now
        CW, CH = 8, 14
        cx, cy, Ro = st["cx"], st["cy"], st["Ro"]
        boost = 1.0 + 0.8 * self.star_flash()
        tree = self.tree[2]

        def at(px, py):                                   # pixel -> sprite cell coords
            return px / CW - 0.5, py / CH - 0.5

        def visible(x, y):                                # not over the tree
            r, c = np.round(y).astype(int), np.round(x).astype(int)
            ok = (r >= 0) & (r < self.R) & (c >= 0) & (c < self.C)
            out = ok.copy()
            out[ok] = ~tree[r[ok], c[ok]]
            return out

        # Rays: ten, long and short, turning slowly and flickering.
        for k in range(10):
            a = k * math.pi / 5 + t * 0.12
            length = (2.5 if k % 2 == 0 else 1.75) * Ro
            u = np.arange(1.18 * Ro, length, 10.0, dtype=np.float32)
            fade = (1 - (u - 1.18 * Ro) / (length - 1.18 * Ro)) ** 1.6
            flick = 0.55 + 0.45 * math.sin(t * 2.3 + k * 1.7)
            x, y = at(cx + u * math.cos(a), cy + u * math.sin(a))
            ok = visible(x, y)
            col = np.array(STAR_LIGHT, np.float32) * (fade * flick * 0.7 * boost)[:, None]
            idx = np.full(len(u), ord(".") - FIRST)
            idx[:2] = ord("+") - FIRST                       # brighter where the beam leaves the star
            add(x[ok], y[ok], idx[ok], col[ok], col[ok] * 0.7)

        # Lens streak: a thin horizontal line of light through the star, pulsing.
        fl = (0.55 + 0.45 * math.sin(t * 1.7)) * boost
        u = np.arange(-3.2 * Ro, 3.2 * Ro, 8.0, dtype=np.float32)
        u = u[np.abs(u) > 0.9 * Ro]
        k = (1 - np.abs(u) / (3.2 * Ro)) ** 2 * fl
        x, y = at(cx + u, np.full_like(u, cy))
        col = np.array(mix(STAR_LIGHT, rgb(170, 200, 255), 0.35), np.float32) * (k * 0.6)[:, None]
        add(x, y, ord("-") - FIRST, col, col * 0.4)

        # Twinkles flaring on the tips: a four-pointed glint that grows and fades.
        for t0, tip in self.star_twinkles:
            q = (t - t0) / 0.5
            amp = math.sin(math.pi * q)
            px, py = st["outer"][tip]
            arm = 1.0 + 2.2 * amp
            pts = [(0, 0, "*")] + [(s * d, 0, "-") for s in (-1, 1) for d in np.arange(1, arm + 0.01)] + \
                  [(0, s * d * 0.6, "|") for s in (-1, 1) for d in np.arange(1, arm * 0.8 + 0.01)]
            for dx, dy, ch in pts:
                fall = 1 - (abs(dx) + abs(dy)) / (arm + 1)
                col = np.array(WHITE, np.float32) * amp * fall
                x, y = at(px + dx * CW, py + dy * CH)
                add(x, y, ord(ch) - FIRST + (N_GLYPHS if ch == "*" else 0), col, col * 0.8)

        # Sparkles orbiting on a tilted ring: bright in front, dim behind.
        for k in range(4):
            for n in range(6):
                a = t * 1.5 + k * math.pi / 2 - n * 0.07
                depth = math.sin(a)
                px = cx + math.cos(a) * 1.5 * Ro
                py = cy + depth * 0.28 * Ro - math.cos(a) * 0.12 * Ro
                k_ = (0.35 + 0.65 * (depth + 1) / 2) * (1 - n / 6)
                if depth < 0 and abs(px - cx) < 0.6 * Ro:
                    continue                              # passing behind the star
                col = np.array(mix(STAR_LIGHT, WHITE, 0.5), np.float32) * k_
                x, y = at(px, py)
                add(x, y, ord("*" if n == 0 else ".") - FIRST + (N_GLYPHS if n == 0 else 0), col, col * 0.6)

        # A clap sends a golden shockwave out from the star.
        tau = (t - self.star_ring_t) / 0.8
        if 0 <= tau < 1:
            rad = Ro * (1.0 + 4.0 * (1 - (1 - tau) ** 2.5))
            phi = np.linspace(0, 2 * math.pi, 120, endpoint=False)
            x, y = at(cx + rad * np.cos(phi), cy + rad * 0.62 * np.sin(phi))
            col = np.array(mix(GOLD, WHITE, 0.4), np.float32) * (1 - tau) ** 1.4
            idx = np.where(np.arange(120) % 4 == 0, ord("*") - FIRST, ord(".") - FIRST)
            add(x, y, idx, col, col * 0.6)

def _art_arrays(cells: list[tuple]) -> dict:
    """Sprite arrays for a piece of art: cells (dr, dc, ch, paint letter, dim)."""
    out = {"dr": np.array([c[0] for c in cells], np.float32), "dc": np.array([c[1] for c in cells], np.float32)}
    for key, tr in (("idx_r", None), ("idx_l", MIRROR)):
        out[key] = np.array([ord(c[2] if tr is None else c[2].translate(tr)) - FIRST
                             + (N_GLYPHS if SANTA_PAL[c[3]][2] and not c[4] else 0) for c in cells], np.intp)
    out["col"] = np.array([np.array(SANTA_PAL[c[3]][0]) * (0.62 if c[4] else 1.0) for c in cells], np.float32)
    out["bg"] = np.array([SANTA_PAL[c[3]][1] or (0, 0, 0) for c in cells], np.float32)
    out["bell"] = np.array([c[3] == "j" and not c[4] for c in cells], np.float32)
    return out


def _art_cells(rows, dr0=0, dc0=0, dim=False) -> dict:
    cells = {}
    for dr, (text, paint) in enumerate(rows):
        for dc, ch in enumerate(text):
            k = paint[dc] if dc < len(paint) else " "
            if k != " " and (ch != " " or SANTA_PAL[k][1] is not None):
                cells[(dr + dr0, dc + dc0)] = (ch, k, dim)
    return cells


def _pair_art(frame: int) -> dict:
    """A pair of reindeer side by side: the far one a row up and a little ahead, dimmer,
    and hidden wherever the near one is (in step with it but on the other leg)."""
    cells = _art_cells(REINDEER_ART[1 - frame], -1, 2, True)
    cells.update(_art_cells(REINDEER_ART[frame]))
    return _art_arrays([(dr, dc, *v) for (dr, dc), v in cells.items()])


_SLEIGH_ART = _art_arrays([(dr, dc, *v) for (dr, dc), v in _art_cells(SLEIGH_ART).items()])
_PAIR_ART = [_pair_art(0), _pair_art(1)]


def _present_cells(w: int, body: int, depth: int, style) -> tuple[list, int]:
    """A solid wrapped box drawn in oblique 3D: the lid recedes up and to the right by
    `depth` rows, and the right side shows. Every cell has a background colour, so the
    faces are filled; edges, ribbon and paper pattern are characters on top. Lit from the
    upper left: bright lid, mid front, dark side. Returns cells
    (dr, dc, ch, colour, bold, background) and the bow's column."""
    box, ribbon, pattern = style
    mid = w // 2
    D = depth
    H = 1 + D + body
    last = H - 1
    band = D + 1 + (body - 1) // 2
    lid_bg = scale(mix(box, WHITE, 0.25), 0.80)
    side_bg = scale(box, 0.30)
    rib_bg, rib_fg = scale(ribbon, 0.72), mix(ribbon, WHITE, 0.35)
    hi, crease = mix(box, WHITE, 0.55), scale(box, 0.25)
    cells: dict[tuple[int, int], tuple] = {}

    def put(r, c, ch, col, bg=None, bold=False):
        cells[(r, c)] = (ch, col, bold, bg)

    def paper(r, c):
        """Wrapping paper at a front cell: (char, colour, background)."""
        k = 1.06 - 0.26 * c / w                         # lit from the left
        base = scale(box, 0.64 * k)
        if pattern == "stripes":                         # diagonal bands in two shades
            on = (r + c) % 4 < 2
            return " ", base, (scale(mix(box, WHITE, 0.35), 0.78 * k) if on else base)
        if pattern == "dots":
            dot = c % 3 == 1 and (r + c // 3) % 2 == 1
            return ("o" if dot else " "), mix(box, WHITE, 0.7), base
        if pattern == "checks":                          # gingham
            return " ", base, (base if (c // 2 + r) % 2 == 0 else scale(box, 0.42 * k))
        star = (c * 7 + r * 3) % 5 == 0
        return ("*" if star else " "), mix(GOLD, WHITE, 0.4), base

    for c in range(D, D + w - 1):                       # back edge of the lid
        put(0, c, "_", mix(box, WHITE, 0.4))
    for j in range(1, D + 1):                           # the lid, receding
        x0 = D - j
        put(j, x0, "/", hi, scale(lid_bg, 0.5))
        for c in range(x0 + 1, x0 + w - 1):
            put(j, c, "_" if j == D else " ", hi if j == D else lid_bg, lid_bg)
        put(j, x0 + mid, "/" if j < D else "|", rib_fg, rib_bg, True)
        put(j, x0 + w - 1, "/", hi, scale(lid_bg, 0.5))
        for c in range(x0 + w, D + w - 1):
            put(j, c, " ", side_bg, side_bg)
        put(j, D + w - 1, "|", scale(box, 0.55), side_bg)
    for r in range(D + 1, H):                           # the front
        for c in range(w):
            ch, col, bg = paper(r, c)
            if c == mid:
                put(r, c, "+" if r == band else "|", rib_fg, rib_bg, True)
            elif r == band:
                put(r, c, "=", rib_fg, rib_bg)
            elif c == 0:
                put(r, c, "|", hi, bg)
            elif c == w - 1:
                put(r, c, "|", crease, bg)
            elif r == last:
                put(r, c, "_", crease, bg)
            else:
                put(r, c, ch, col, bg)
        for k in range(D):                              # the right side
            c = w + k
            if r == last - k:
                put(r, c, "/", scale(box, 0.55), scale(side_bg, 0.5))
            elif r < last - k:
                if r == band:
                    put(r, c, "=", scale(ribbon, 0.7), scale(ribbon, 0.38))
                else:
                    put(r, c, "|" if k == D - 1 else " ", scale(box, 0.55), side_bg)
    bow_c = mid + (D + 1) // 2
    put(0, bow_c - 3, "~", scale(ribbon, 0.6))          # ribbon tails beside the bow
    put(0, bow_c + 3, "~", scale(ribbon, 0.6))
    for i in range(5):
        put(0, bow_c - 2 + i, BOW_FRAMES[0][i], rib_fg, rib_bg if i == 2 else None, True)
    return [(r, c, ch, col, bold, bg) for (r, c), (ch, col, bold, bg) in sorted(cells.items())], bow_c
