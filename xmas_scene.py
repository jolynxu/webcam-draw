"""The ASCII Christmas scene: night scenery, tree, lights, ornaments, star, presents, snow.

It starts black. Twirling grows the tree: its characters swirl in on a vortex and land
from the ground up, the night fades in, and further twirling lights it from the top down.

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

import numpy as np

from ascii_render import FIRST, N_GLYPHS, Grid, Sprites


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

MINT = rgb(150, 255, 200)
SPARK_COLORS = np.array([MINT, GOLD, WHITE, rgb(190, 255, 120)], np.float32)

LEFT_NEEDLES = "////^^'"
RIGHT_NEEDLES = "\\\\\\\\^^'"
CENTER_NEEDLES = "^^^^|"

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
PRESENT_SIZES = [(9, 3, 1), (11, 3, 1), (11, 4, 2), (13, 4, 2), (15, 5, 2), (7, 4, 1), (17, 2, 2), (9, 5, 1)]
BOW_FRAMES = ["(\\o/)", "<\\o/>"]

STAR_SMALL = [
    "\\|/",
    "-*-",
    "/|\\",
]
STAR_MED = [
    "     A     ",
    "    /#\\    ",
    "___/###\\___",
    "`.#######.'",
    "  /##.##\\  ",
    " /.'   '.\\ ",
]
STAR_BIG = [
    "          A          ",
    "         /#\\         ",
    "        /###\\        ",
    ".______/#####\\______.",
    " `-.#############.-' ",
    "    `.#########.'    ",
    "    /#####^#####\\    ",
    "   /####/   \\####\\   ",
    "  /###.'     '.###\\  ",
    " /#.'           '.#\\ ",
]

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
    landed_at: float | None = None
    base: "Present | None" = None
    has_top: bool = False
    cells: list = field(default_factory=list)
    depth: int = 1
    bow_c: int = 0            # column of the bow's knot
    sprite: tuple = ()        # (dr, dc, glyph idx, colours) arrays for drawing it in flight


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
    MAX_DRIFT = 3.0
    MODE_PERIOD = 12.0
    MODES = ("twinkle", "chase", "alternate", "wave")
    COMMIT = 0.13          # twirl progress (~half a circle) that sets the tree growing
    BUILD_RATE = 0.40      # build units per second: the whole swirl-in takes ~2.5 s
    UNBUILD_RATE = 0.9
    FLIGHT = 0.30          # build units each character spends flying in
    LIGHT_RATE = 0.35      # max lights progress per second: the cascade stays smooth

    def __init__(self, rows: int, cols: int, seed: int = 7):
        self.R, self.C = rows, cols
        self.seed = seed
        self.rng = random.Random(seed)
        self.ground = rows - 5                        # presents and the tub stand here
        self.fb = self.ground - 5                     # foliage bottom row
        self.cx = cols // 2
        self.H = max(12, min(self.fb - 13, int(cols * 0.4)))
        self.top = self.fb - self.H + 1
        self.star_center = (self.top - 5.5, float(self.cx))
        self.now = 0.0
        self.events: list[tuple[str, dict]] = []
        self._build_scenery()
        self._build_tree()
        self._build_decorations()
        self._build_flight()
        self.reset()

    # ================================================================ build

    def _layer(self):
        R, C = self.R, self.C
        return np.zeros((R, C), np.uint8), np.zeros((R, C, 3), np.float32), np.zeros((R, C), bool)

    def _build_scenery(self) -> None:
        R, C, rng = self.R, self.C, random.Random(self.seed + 2)
        chars, colors, mask = self._layer()

        def put(r, c, ch, color):
            if 0 <= r < R and 0 <= c < C:
                chars[r, c] = ord(ch) - FIRST
                colors[r, c] = color
                mask[r, c] = True

        g = self.ground
        far = [g - 11 + 3.0 * math.sin(c * 0.035 + 0.5) + 1.6 * math.sin(c * 0.091 + 2.1) for c in range(C)]
        mid = [g - 5 + 1.8 * math.sin(c * 0.05 + 3.0) + 1.0 * math.sin(c * 0.13 + 0.7) for c in range(C)]
        self.far_ridge = far

        for ridge, bottom, color, fill, density in ((far, mid, HILL_FAR, ":.", 0.10),
                                                    (mid, [g] * C, HILL_MID, ".'", 0.08)):
            for c in range(C):
                rr = int(round(ridge[c]))
                slope = ridge[min(C - 1, c + 1)] - ridge[max(0, c - 1)]
                ch = "/" if slope < -0.5 else ("\\" if slope > 0.5 else "_")
                put(rr, c, ch, scale(color, 0.85))
                for r in range(rr + 1, int(round(bottom[c]))):
                    if rng.random() < density:
                        put(r, c, rng.choice(fill), scale(color, 0.45))
                    else:                             # hills hide the stars behind them
                        put(r, c, " ", (0, 0, 0))

        # Snowy ground and the foreground snowfield below it.
        for c in range(C):
            put(g, c, "_" if rng.random() < 0.85 else "~", scale(GROUND, 0.5))
            for r in range(g + 1, R - 2):
                if rng.random() < 0.1:
                    put(r, c, rng.choice(".'`"), scale(GROUND, 0.32))

        # Little pines on the hills, away from the tree.
        def pine(base_r, c, big, color):
            shape = ([(-3, 0, "^"), (-2, -1, "/"), (-2, 0, "^"), (-2, 1, "\\"),
                      (-1, -2, "/"), (-1, -1, "^"), (-1, 0, "^"), (-1, 1, "^"), (-1, 2, "\\"), (0, 0, "|")]
                     if big else [(-2, 0, "^"), (-1, -1, "/"), (-1, 0, "^"), (-1, 1, "\\"), (0, 0, "|")])
            top_r = min(dr for dr, _, _ in shape)
            for dr, dc, ch in shape:
                col = mix(color, SNOW, 0.45) if dr == top_r else color
                put(base_r + dr, c + dc, ch, col)

        clear = 0.9 * self.H + 12
        for ridge, n, big, color in ((far, 16, False, PINE_FAR), (mid, 7, True, PINE_MID)):
            placed: list[int] = []
            for _ in range(200):
                if len(placed) >= n:
                    break
                c = rng.randint(3, C - 4)
                if abs(c - self.cx) < clear or any(abs(c - p) < 6 for p in placed):
                    continue
                placed.append(c)
                pine(int(round(ridge[c])), c, big, color)

        # Crescent moon, upper left: hand-drawn outline, shaded fill (lit side brightest).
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
                self.moon_cells.append((mr + i, mc + j))
        self.bg = (chars, colors, mask)

        # Twinkling sky stars (drawn per frame), kept off the moon and above the hills.
        self.sky = []
        for _ in range(int(R * C * 0.012)):
            r, c = rng.randint(0, R - 1), rng.randint(0, C - 1)
            if r >= far[c] - 1 or mask[max(0, r - 1):r + 2, max(0, c - 2):c + 3].any():
                continue                              # keep clear of the moon and hills
            ch = rng.choice("....''+*")
            self.sky.append((r, c, ch, rng.uniform(0, 6.28), rng.uniform(0.6, 2.5), rng.uniform(0.25, 0.7)))
        self.meteor: Meteor | None = None
        self.next_meteor = rng.uniform(4, 10)

    def _build_tree(self) -> None:
        R, C, H, cx, top = self.R, self.C, self.H, self.cx, self.top
        rng = random.Random(self.seed)
        chars, colors, mask = self._layer()
        self.cap_mask = np.zeros((R, C), bool)       # where snow can settle
        self.interior = np.zeros((R, C), bool)       # where ornaments can hang
        self.hw = np.full(R, -1, int)                # silhouette half-width per row

        def put(r, c, ch, color, cap=False, inner=False):
            if 0 <= r < R and 0 <= c < C:
                chars[r, c] = ord(ch) - FIRST
                colors[r, c] = color
                mask[r, c] = True
                self.cap_mask[r, c] = cap
                self.interior[r, c] = inner

        # (start, end) as fractions of the height; (top, bottom) half-widths as fractions of H
        tiers = [(0.00, 0.19, 0.00, 0.23), (0.12, 0.36, 0.07, 0.37), (0.28, 0.53, 0.13, 0.51),
                 (0.45, 0.70, 0.20, 0.64), (0.62, 0.86, 0.27, 0.77), (0.78, 1.00, 0.34, 0.89)]
        spans = [(top + round(a * (H - 1)), top + round(b * (H - 1)), w0 * H, w1 * H)
                 for a, b, w0, w1 in tiers]
        self.spans = spans

        for ti in reversed(range(len(spans))):          # bottom tier first; upper tiers overhang
            r0, r1, w0, w1 = spans[ti]
            above_hem = spans[ti - 1][1] if ti > 0 else None
            for r in range(r0, r1 + 1):
                f = (r - r0) / max(1, r1 - r0)
                hw = w0 + (w1 - w0) * f
                hem = r == r1
                left, right = int(round(cx - hw)), int(round(cx + hw))
                if hem:
                    left, right = left - 1, right + 1
                elif r > top + 2:                         # ragged, organic edges
                    left -= rng.choice((-1, 0, 0, 0, 1))
                    right += rng.choice((-1, 0, 0, 0, 1))
                self.hw[r] = max(self.hw[r], max(cx - left, right - cx))
                for c in range(left, right + 1):
                    if left == right:
                        put(r, c, "^", GREENS[5], cap=True)
                        continue
                    u = (c - cx) / max(1.0, hw)
                    if c == left:
                        put(r, c, "/", GREENS[4], cap=True)
                    elif c == right:
                        put(r, c, "\\", GREENS[2], cap=True)
                    elif hem:
                        k = (c - left) % 3                # drooping branch tips: \_/\_/
                        put(r, c, "\\_/"[k], GREENS[3 if u < 0.1 else 2], cap=True)
                        if k == 1 and rng.random() < 0.3:
                            put(r + 1, c, "'", GREENS[2])
                    else:
                        s = 3.2 - 1.5 * u + 0.9 * f - 0.7 * abs(u) ** 4 + rng.uniform(-0.8, 0.8)
                        if above_hem is not None and 0 < r - above_hem <= 3:
                            s -= 2.0 / (r - above_hem)      # shadow under the tier above
                        idx = max(0, min(5, int(s)))
                        pool = CENTER_NEEDLES if abs(u) < 0.15 else (LEFT_NEEDLES if u < 0 else RIGHT_NEEDLES)
                        col = scale(GREENS[idx], rng.uniform(0.9, 1.08))
                        put(r, c, rng.choice(pool), col, inner=abs(u) < 0.82)

        # Trunk with wood grain.
        self.tw = tw = max(2, round(H * 0.06))
        for r in range(self.fb + 1, self.ground - 2):
            for c in range(cx - tw, cx + tw + 1):
                if c == cx - tw:
                    put(r, c, "|", BARK[2])
                elif c == cx + tw:
                    put(r, c, "|", BARK[0])
                else:
                    put(r, c, "|" if (c - cx) % 2 == 0 else ":", BARK[1])

        # Wooden tub with a metal band.
        th = tw + 5
        self.tub_hw = th
        g = self.ground
        for c in range(cx - th - 1, cx + th + 2):
            edge = c in (cx - th - 1, cx + th + 1)
            put(g - 2, c, "[" if c == cx - th - 1 else ("]" if edge else "="), METAL if edge else WOOD[2], cap=True)
        for c in range(cx - th, cx + th + 1):
            slat = (c - cx) % 3 == 0
            put(g - 1, c, "|" if slat else ":", WOOD[0] if slat else WOOD[1])
        for c in range(cx - th + 1, cx + th):
            put(g, c, "=", METAL)
        put(g, cx - th, "\\", WOOD[0])
        put(g, cx + th, "/", WOOD[0])

        self.tree = (chars, colors, mask)

    def _helix(self, phase: float, turns: float, u0: float = 0.06, u1: float = 0.97):
        """Front-facing cells of a spiral wrapped around the tree, top to bottom."""
        cells, seen = [], set()
        n = 8000
        for i in range(n):
            u = u0 + (u1 - u0) * i / (n - 1)
            a = phase + u * turns * 2 * math.pi
            if math.cos(a) < 0.1:                       # behind the tree
                continue
            # Sag toward the front so each pass reads as a draped swag.
            r = int(round(self.top + u * (self.H - 1) + 1.8 * math.cos(a) * min(1.0, u * 4)))
            if not 0 <= r < self.R:
                continue
            hw = self.hw[r]
            if hw <= 1:
                continue
            c = int(round(self.cx + (hw - 1.5) * math.sin(a)))
            if (r, c) in seen or not self.tree[2][r, c]:
                continue
            seen.add((r, c))
            cells.append((r, c, (u - u0) / (u1 - u0)))
        return cells

    def _build_decorations(self) -> None:
        rng = random.Random(self.seed + 1)
        turns = 3.6
        self.items: list[Item] = []
        used: set[tuple[int, int]] = set()

        def thr(u):
            return 0.02 + 0.93 * u

        for i, (r, c, u) in enumerate(self._helix(0.0, turns)):
            self.items.append(Item(r, c, "~", GOLD if i % 2 else GOLD_DIM, thr(u), "tinsel", u))
            used.add((r, c))

        self.comet_path: list[tuple[int, int, float]] = []
        for k, phase in enumerate((2 * math.pi / 3, 4 * math.pi / 3)):
            cells = self._helix(phase, turns)
            if k == 0:
                self.comet_path = cells
            for i, (r, c, u) in enumerate(cells):
                used.add((r, c))
                if i % 3 == 0:
                    seq = i // 3
                    color = LIGHT_COLORS[(seq + 3 * k) % len(LIGHT_COLORS)]
                    self.items.append(Item(r, c, "o", color, thr(u), "bulb", u, seq,
                                           rng.uniform(0, 2 * math.pi), rng.uniform(1.5, 4.0)))
                else:
                    self.items.append(Item(r, c, ".", WIRE, thr(u), "wire", u))
        self.comet_us = [u for _, _, u in self.comet_path]

        # Ornaments: small multi-cell motifs, spaced out, away from the garlands.
        kinds = [("bauble", 0.5), ("small", 0.14), ("cane", 0.12), ("bow", 0.14), ("ginger", 0.10)]
        foot = {"bauble": [(-1, 0), (0, -1), (0, 0), (0, 1)], "small": [(0, 0)], "cane": [(0, 0)],
                "bow": [(0, -1), (0, 0), (0, 1)], "ginger": [(0, 0)]}
        candidates = [(int(r), int(c)) for r, c in zip(*np.nonzero(self.interior))]
        rng.shuffle(candidates)
        placed: list[tuple[int, int, str]] = []
        want = int(self.H * 1.2)
        for r, c in candidates:
            if len(placed) >= want:
                break
            kind = rng.choices([k for k, _ in kinds], [w for _, w in kinds])[0]
            cells = [(r + dr, c + dc) for dr, dc in foot[kind]]
            if not all(0 <= rr < self.R and 0 <= cc < self.C and self.interior[rr, cc]
                       and (rr, cc) not in used for rr, cc in cells):
                continue
            if any(abs(r - pr) <= 2 and abs(c - pc) <= 4 for pr, pc, _ in placed):
                continue
            placed.append((r, c, kind))
            used.update(cells)
        def row_u(r):                      # 0 at the tree top, 1 at the foliage bottom
            return min(1.0, max(0.0, (r - self.top) / (self.H - 1)))

        # Ornaments and sparkles follow the lights down the tree, just behind them.
        self.ornaments: list[Ornament] = []
        for r, c, kind in placed:
            color = {"cane": RED, "bow": RED, "ginger": rgb(196, 120, 60)}.get(kind) or rng.choice(BAUBLE_COLORS)
            self.ornaments.append(Ornament(r, c, kind, color, min(1.0, thr(row_u(r)) + rng.uniform(0.02, 0.06)),
                                           rng.uniform(0, 6.28), rng.uniform(3.0, 7.0)))

        free = [(r, c) for r, c in candidates if (r, c) not in used]
        for r, c in free[: int(self.H * 1.5)]:
            self.items.append(Item(r, c, ".", WHITE, min(1.0, thr(row_u(r)) + rng.uniform(0.03, 0.1)), "fairy",
                                   phase=rng.uniform(0, 2 * math.pi), speed=rng.uniform(3.0, 7.0)))

    def _build_flight(self) -> None:
        """Per-character flight paths for the swirl-in, as numpy arrays.

        Each tree character waits `delay` (in build units), then flies for FLIGHT: it starts
        high on a wide funnel around the trunk, spirals down and inwards, and lands on its
        spot on the front of the tree. Tub and trunk come first, then the foliage from the
        bottom up, so the tree grows like a whirlwind settling."""
        chars, colors, mask = self.tree
        rr, cc = np.nonzero(mask)
        n = len(rr)
        H, cx, fb, g = self.H, self.cx, self.fb, self.ground
        rng = np.random.default_rng(self.seed + 5)
        j = rng.random((5, n))
        foliage = rr <= fb
        up = np.clip((fb - rr) / max(1, H - 1), 0, 1)                      # 0 bottom .. 1 top
        base = np.clip((g - rr) / max(1, g - fb), 0, 1)
        delay = np.where(foliage, 0.10 + 0.55 * up + 0.04 * j[0], 0.07 * base + 0.02 * j[0])
        delay *= (1.0 - self.FLIGHT) / delay.max()
        hw_row = np.where(self.hw[rr] > 0, self.hw[rr], 0)
        rad = np.maximum(hw_row, np.abs(cc - cx)) + 0.5
        self.fl = {
            "r": rr, "c": cc, "glyph": chars[rr, cc].astype(np.intp), "color": colors[rr, cc],
            "delay": delay, "end": delay + self.FLIGHT, "rad": rad,
            "theta": np.arcsin(np.clip((cc - cx) / rad, -1, 1)),
            # Mostly shared per row, so each row flies in as one coherent spinning ring.
            "rho0": rad + 0.32 * H + 0.10 * H * j[1],
            "lift": 0.16 * H + 0.10 * H * j[2],
            "turns": (1.25 + 0.15 * j[3]) * 2 * math.pi,
            "spark": SPARK_COLORS[(j[4] * len(SPARK_COLORS)).astype(int)],
            "phase": (j[4] * 997).astype(int),
        }
        # A tier "locks in" when its last character lands: its hem flashes and puffs.
        self.tier_events = []
        for r0, r1, _w0, w1 in self.spans:
            sel = foliage & (rr >= r0) & (rr <= r1)
            if sel.any():
                self.tier_events.append((float(self.fl["end"][sel].max()), r1, w1))
        self.tier_events.sort()

        # Wind ribbons orbiting the tree while it forms.
        m = 150
        self.ribbons = {
            "v": rng.random(m), "phase": rng.random(m) * 2 * math.pi, "speed": rng.uniform(0.7, 1.4, m),
            "extra": rng.uniform(2.0, 10.0, m), "rise": rng.uniform(0.02, 0.07, m),
            "color": SPARK_COLORS[rng.integers(0, len(SPARK_COLORS), m)],
        }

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
        self.comet_u = 0.0
        self.comet_until = -1.0
        self.sweep_t: float | None = None
        self.hem_flashes: list[tuple[int, float, float]] = []
        self.star_t: float | None = None
        self.presents: list[Present] = []
        self.particles: list[Particle] = []
        self.flakes: list[Flake] = []
        self.puffs: list[tuple[int, int, float]] = []
        self.spawn_acc = 0.0
        self.snow_level = 0.0
        self.drift = np.zeros(self.C, np.float32)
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
                self._burst(self.cx, self.ground - 3, 36, (8, 26), (0.5, 1.1), [MINT, GOLD, WHITE])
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
        for p in self.presents[:4]:
            self._emit("poof", x=(p.x + p.w / 2) / self.C)
        for p in self.presents:                           # presents and star go poof
            self._burst(p.x + p.w / 2, p.y + p.h / 2, 14, (4, 14), (0.3, 0.8), [p.style[0], p.style[1], WHITE])
        if self.star_t is not None:
            self._emit("poof", x=0.5)
            self._burst(self.cx, self.star_center[0], 40, (6, 22), (0.4, 1.0), [GOLD, STAR_CORE, WHITE])
        self.presents = []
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
        self.star_t = self.now
        self._burst(self.cx, self.star_center[0], 80, (6, 24), (0.7, 1.6), [GOLD, STAR_CORE, WHITE])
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
            row, c0, base = spot
            # It pops into being just above where you snapped, then drops onto its spot.
            start_x = float(min(max(col - w / 2, 0), self.C - w))
            start_y = float(max(-h, row - 13 - self.rng.uniform(0, 3)))
            style = self.rng.choice(PRESENT_STYLES)
            p = Present(w, h, row, c0, style, start_x, start_y, self.rng.uniform(0, 4), vy=4.0,
                        base=base, depth=depth)
            p.cells, p.bow_c = _present_cells(fw, body, depth, style)
            p.sprite = (np.array([c[0] for c in p.cells], np.float32),
                        np.array([c[1] for c in p.cells], np.float32),
                        np.array([ord(c[2]) - FIRST + (N_GLYPHS if c[4] else 0) for c in p.cells], np.intp),
                        np.array([c[3] for c in p.cells], np.float32))
            if base is not None:
                base.has_top = True
            self.presents.append(p)
            self._burst(start_x + w / 2, start_y + h / 2, 22, (5, 16), (0.3, 0.8), [style[1], GOLD, WHITE])
            self.toast("+1 present")
            self._emit("present", x=(start_x + w / 2) / self.C)
            return True
        return False

    def _find_spot(self, w: int, h: int, pref_col: float):
        cx = self.cx
        area = int(self.hw[self.fb] + 18)
        lo, hi = max(1, cx - area), min(self.C - 1, cx + area)
        t0, t1 = cx - self.tub_hw - 3, cx + self.tub_hw + 3
        pref = min(max(pref_col - w / 2, lo), hi - w)
        best = None
        for c0 in range(lo, hi - w + 1):
            if c0 + w - 1 >= t0 and c0 <= t1:
                continue
            if any(p.base is None and c0 < p.col + p.w + 1 and p.col < c0 + w + 1
                   for p in self.presents):
                continue
            d = abs(c0 - pref)
            if best is None or d < best[0]:
                best = (d, c0)
        if best is not None:
            return self.ground - h + 1, best[1], None
        bases = [p for p in self.presents if p.base is None and not p.has_top and p.w - p.depth >= w + 1]
        if not bases:
            return None
        p = min(bases, key=lambda p: abs(p.col + p.w / 2 - pref_col))
        # Sits on the back of its lid, leaving the lid's front edge showing.
        return p.row + p.depth - h, p.col + (p.w - w + 1) // 2, p

    # ================================================================ update

    def update(self, t: float) -> None:
        dt = min(0.1, max(0.0, t - self.now)) if self.now else 0.0
        self.now = t

        for p in self.presents:
            if p.landed_at is not None:
                continue
            p.vy += 60 * dt
            p.y += p.vy * dt
            p.x += (p.col - p.x) * min(1.0, 7 * dt)
            if self.rng.random() < 0.7:                       # a trail of glitter
                self.particles.append(Particle(p.x + self.rng.uniform(0, p.w), p.y + self.rng.uniform(0, 1),
                                               self.rng.uniform(-2, 2), -self.rng.uniform(1, 4), 0.5, 0.5,
                                               self.rng.choice([p.style[1], GOLD, WHITE])))
            if p.y >= p.row:
                p.y, p.x, p.landed_at = float(p.row), float(p.col), t
                self._emit("land", x=(p.col + p.w / 2) / self.C, w=p.w)
                bottom = p.row + p.h - 1
                for side in (-1, 1):                          # snow puffs out from under it
                    for _ in range(5):
                        x = p.col + (0 if side < 0 else p.w - 1)
                        self.particles.append(Particle(x, bottom, side * self.rng.uniform(4, 12),
                                                       -self.rng.uniform(1, 5), 0.4, 0.4, SNOW))
                for dr, dc, *_ in p.cells:                    # snow can settle on the lid
                    if dr <= p.depth and 0 <= p.row + dr < self.R and 0 <= p.col + dc < self.C:
                        self.present_cap[p.row + dr, p.col + dc] = True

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
        self._update_snow(dt)

    def _update_build(self, dt: float) -> None:
        t = self.now
        self.vortex_energy *= math.exp(-1.5 * dt)
        self.vortex_angle += self.spin * (1.6 + 3.5 * self.vortex_energy) * dt
        prev = self.build
        if self.dismantling:
            self.build = max(0.0, self.build - self.UNBUILD_RATE * dt)
            self.night = max(0.0, self.night - dt / 1.2)
            self.drift *= math.exp(-2.5 * dt)
            self.caps *= math.exp(-4.0 * dt)
            if self.build <= 0.0:
                self.reset()
                return
        else:
            if self.build < self.build_target:
                self.build = min(self.build_target, self.build + self.BUILD_RATE * dt)
            if self.committed:
                self.night = min(1.0, self.night + dt / 4.0)
            for i, (thr, row, w1) in enumerate(self.tier_events):   # tiers lock in, bottom first
                if prev < thr <= self.build:
                    self._emit("tier", i=i, n=len(self.tier_events))
                    self.hem_flashes.append((row, w1, t))
                    for k in range(int(w1 * 0.6)):
                        x = self.cx + self.rng.uniform(-w1, w1)
                        self.particles.append(Particle(x, row + 0.5, self.rng.uniform(-6, 6),
                                                       self.rng.uniform(-3, 3), 0.5, 0.5,
                                                       self.rng.choice([MINT, WHITE, GOLD])))
            if prev < 1.0 <= self.build:                   # the tree is complete
                self.built_at = t
                self._emit("built")
                self._burst(self.cx, self.top, 28, (8, 28), (0.6, 1.4), [MINT, GOLD])
                self.toast("* keep twirling to light it up *")
        self.hem_flashes = [h for h in self.hem_flashes if t - h[2] < 0.6]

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
        f = self.fl
        self.fs = np.clip((self.build - f["delay"]) / self.FLIGHT, 0.0, 1.0)
        self.landed = self.fs >= 1.0
        self.landed2d = np.zeros((self.R, self.C), bool)
        self.landed2d[f["r"][self.landed], f["c"][self.landed]] = True

    def wind(self) -> float:
        t = self.now
        return (1.2 * math.sin(t * 0.13) + 0.8 * math.sin(t * 0.37 + 1.0)) * (0.3 + self.snow_level)

    def _update_snow(self, dt: float) -> None:
        rng = self.rng
        if self.snow_level > 0:
            self.spawn_acc += self.snow_level * self.C * 0.55 * dt
            while self.spawn_acc >= 1:
                self.spawn_acc -= 1
                if len(self.flakes) >= self.MAX_FLAKES:
                    continue
                layer = 0 if rng.random() < 0.45 else (1 if rng.random() < 0.65 else 2)
                vy = (2.2, 4.5, 8.0)[layer] * rng.uniform(0.8, 1.2)
                bright = (0.4, 0.7, 1.0)[layer] * rng.uniform(0.8, 1.0)
                self.flakes.append(Flake(rng.uniform(-10, self.C + 10), -1.0, vy,
                                         rng.uniform(0, 2 * math.pi), layer, bright))
        wind = self.wind()
        keep = []
        for f in self.flakes:
            f.y += f.vy * dt
            f.x += (wind * (0.5 + 0.5 * f.layer) + math.sin(self.now * 1.4 + f.phase) * 1.4) * dt
            c = int(round(f.x))
            r = int(f.y)
            if not -12 <= c < self.C + 12 or r >= self.R:
                continue
            if f.layer == 0:
                if r >= self.ground - 8:                     # far flakes vanish into the hills
                    continue
            elif 0 <= c < self.C and r >= 0:
                if r >= self.ground - int(self.drift[c]):
                    self._settle_ground(c)
                    self.puffs.append((r - 1, c, self.now))
                    continue
                if ((self.present_cap[r, c] or (self.build >= 1 and self.cap_mask[r, c]))
                        and rng.random() < 0.05):
                    self.caps[r, c] = min(1.0, self.caps[r, c] + 0.34)
                    self.puffs.append((r - 1, c, self.now))
                    continue
            keep.append(f)
        self.flakes = keep

    def _settle_ground(self, c: int) -> None:
        d = self.drift
        d[c] = min(self.MAX_DRIFT, d[c] + 0.1)
        for n in (c - 1, c + 1):                         # let tall spots slump sideways
            if 0 <= n < self.C and d[c] - d[n] > 0.3:
                d[c] -= 0.1
                d[n] += 0.1

    def sway(self, cell_w: int, cell_h: int) -> tuple[float, int, int, int, int]:
        """(offset_px, x0, x1, y0, y1): how far the tree tip leans right now, and the
        pixel box to bend (from above the star down to the tub)."""
        t = self.now
        amp = 2.5 + 4.0 * self.snow_level
        offset = amp * math.sin(t * 2 * math.pi / 6.0) + 0.8 * math.sin(t * 2.3)
        if self.built_at is not None and t - self.built_at < 3.0:    # "boing" as it lands
            tau = t - self.built_at
            offset += 10.0 * self.spin * math.exp(-2.2 * tau) * math.sin(8.0 * tau)
        half = int(self.hw[self.fb]) + 14
        r0 = max(0, int(self.star_center[0]) - 9)
        return (offset, (self.cx - half) * cell_w, (self.cx + half) * cell_w,
                r0 * cell_h, (self.ground - 2) * cell_h)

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

        # --- night scenery, fading in as the tree forms
        night = _smootherstep(self.night)
        if night > 0.01:
            grid.blit(self.bg[2], self.bg[0], self.bg[1] * night)
            for r, c in self.moon_cells:
                grid.glow[r, c] = scale(MOON, 0.05 * night)
            for r, c, ch, ph, sp, br in self.sky:
                b = 0.5 + 0.5 * math.sin(t * sp + ph)
                if b > 0.15:
                    grid.put(r, c, ch, scale(SKY_STAR, night * br * (0.4 + 0.6 * b)),
                             0.12 * b * night if ch in "+*" else 0.0)
        elif self.twirl_total == 0 and not self.dismantling and t - self.blank_since > 0.8:
            k = min(1.0, (t - self.blank_since - 0.8) / 1.5) * (0.75 + 0.25 * math.sin(t * 2.0))
            hint = "~  twirl a finger to grow a tree  ~"
            grid.text(R // 2 - 3, (C - len(hint)) // 2, hint, scale(GOLD, 0.85 * k), 0.12 * k)
        if self.meteor is not None:
            m = self.meteor
            k = 1.0 - (t - m.t0) / m.life
            n = math.hypot(m.vx, m.vy)
            for i in range(16):
                x, y = m.x - m.vx / n * i, m.y - m.vy / n * i * 0.57
                fall = 1 - i / 16
                ch = "*" if i == 0 else ("-" if i < 9 else ".")
                grid.put(int(round(y)), int(round(x)), ch, scale(WHITE, k * fall), 0.7 * k * fall, bold=i == 0)

        # --- snow drifts on the ground
        for c in np.nonzero(self.drift > 0.05)[0]:
            c = int(c)
            d = float(self.drift[c])
            full, frac = int(d), d - int(d)
            for k in range(full):
                grid.put(self.ground - k, c, "#" if k else "=", scale(SNOW, 0.6 + 0.1 * k))
            if frac > 0.15:
                glint = _hash01(c, int(t * 2)) < 0.02
                grid.put(self.ground - full, c, "'" if glint else ("." if frac < 0.45 else "~"),
                         WHITE if glint else scale(SNOW, 0.85), 0.5 if glint else 0.0)

        # --- tree body (the characters that have landed), whitened where snow has
        # settled, brighter once lit, with a pulse when it completes
        chars, colors, mask = self.tree
        on = self.landed2d
        if self.build > 0:
            cap = (np.clip(self.caps, 0, 1) * 0.85)[..., None]
            lit = 1.0 + 0.25 * self.progress
            if self.built_at is not None and not self.dismantling:
                lit += 0.6 * math.exp(-4.0 * (t - self.built_at))
            tinted = np.minimum(colors * lit, 255) * (1 - cap) + np.array(SNOW, np.float32) * cap
            grid.blit(on, chars, tinted)
            if not self.dismantling:
                # A white flash ripples up the tree as characters land.
                f = self.fl
                since = self.build - f["end"]
                fl = self.landed & (since < 0.07)
                if fl.any():
                    k = (1.0 - since[fl] / 0.07)[:, None].astype(np.float32)
                    fr, fc = f["r"][fl], f["c"][fl]
                    base = grid.colors[fr, fc]
                    grid.colors[fr, fc] = base + (np.array(WHITE, np.float32) - base) * 0.7 * k
                    grid.glow[fr, fc] += base * 0.5 * k
            for row, w1, t0 in self.hem_flashes:           # a tier locking in
                k = 1.0 - (t - t0) / 0.6
                c0, c1 = max(0, int(self.cx - w1 - 2)), min(C, int(self.cx + w1 + 3))
                for rr in (row - 1, row):
                    sel = on[rr, c0:c1]
                    seg = grid.colors[rr, c0:c1]
                    seg[sel] = seg[sel] + (np.array(WHITE, np.float32) - seg[sel]) * 0.5 * k
                    grid.glow[rr, c0:c1][sel] += np.array(scale(MINT, 0.35 * k), np.float32)

        # --- lights, tinsel, ornaments (only on parts of the tree that are there)
        prev, cur, fade = self.light_mode()
        for it in self.items:
            if it.shown_at is None or not on[it.r, it.c]:
                continue
            flash = max(0.0, 1 - (t - it.shown_at) / 0.5)
            if it.kind == "tinsel":
                hi = max(0.0, math.cos(it.u * 60 - t * 3)) ** 6
                col = mix(scale(it.color, 0.65 + 0.35 * hi), WHITE, 0.4 * hi)
                grid.put(it.r, it.c, it.ch, col, 0.08 + 0.35 * hi + flash, bold=hi > 0.7)
            elif it.kind == "wire":
                grid.put(it.r, it.c, ".", it.color)
            elif it.kind == "bulb":
                b0, c0 = self._bulb(it, prev)
                b1, c1 = self._bulb(it, cur)
                b, col = b0 + (b1 - b0) * fade, mix(c0, c1, fade)
                col = mix(scale(col, 0.45 + 0.55 * b), WHITE, 0.6 * flash)
                age = t - it.shown_at
                ch = "*" if b > 0.93 else "o"
                if age < 0.3:                             # pop: . -> O -> * -> settle
                    ch = "." if age < 0.07 else ("O" if age < 0.17 else "*")
                grid.put(it.r, it.c, ch, col, 0.3 + 0.7 * b + 0.7 * flash, bold=b > 0.5 or age < 0.3)
            else:  # fairy sparkle
                b = 0.5 + 0.5 * math.sin(t * it.speed + it.phase)
                if b > 0.35:
                    grid.put(it.r, it.c, "+" if b > 0.9 else ".", scale(it.color, b), 0.35 * b)

        for o in self.ornaments:
            if o.shown_at is not None and on[o.r, o.c]:
                self._draw_ornament(grid, o, t)

        # --- presents, snow, star
        for p in self.presents:
            if p.landed_at is not None:
                self._draw_present(grid, p)

        for f in self.flakes:
            r, c = int(f.y), int(round(f.x))
            if not (0 <= r < R and 0 <= c < C):
                continue
            if f.layer == 0:
                if grid.occupied[r, c]:
                    continue                                  # far flakes stay behind the scene
                ch = "."
            elif f.layer == 1:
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
            half = int(self.hw[self.fb]) + 4
            g = self.ground
            grid.glow[g - 1:g + 2, max(0, self.cx - half):self.cx + half + 1] += np.array(
                scale(rgb(255, 170, 90), 0.05 * self.progress * pulse), np.float32)

        # Presents in flight are drawn as sprites; blank the cells behind them so they
        # read as solid boxes rather than see-through ones.
        for p in self.presents:
            if p.landed_at is None and p.sprite:
                dr, dc = p.sprite[0], p.sprite[1]
                cc = np.round(p.x + dc).astype(int)
                for rr in (np.floor(p.y + dr).astype(int), np.floor(p.y + dr).astype(int) + 1):
                    ok = (rr >= 0) & (rr < R) & (cc >= 0) & (cc < C)
                    grid.chars[rr[ok], cc[ok]] = 0
                    grid.colors[rr[ok], cc[ok]] = 0
                    grid.glow[rr[ok], cc[ok]] = 0

        if self.toast_text and t - self.toast_t < 1.8:
            a = 1.0 - max(0.0, (t - self.toast_t - 1.2) / 0.6)
            grid.text(1, 2, f" {self.toast_text} ", scale(GOLD, a), 0.5 * a, opaque_spaces=True, bold=True)

    # ================================================================ sprites

    def sprites(self, cell_w: int, cell_h: int) -> Sprites | None:
        """Everything in motion this frame, as free-moving glyphs (positions in cells)."""
        t = self.now
        parts: list[tuple] = []        # (x, y, glyph idx, colors (n,3), glow (n,3))

        def add(x, y, idx, col, glow=None):
            x = np.atleast_1d(np.asarray(x, np.float32))
            n = len(x)
            col = np.broadcast_to(np.asarray(col, np.float32), (n, 3))
            glow = np.zeros((n, 3), np.float32) if glow is None else np.broadcast_to(
                np.asarray(glow, np.float32), (n, 3))
            parts.append((x, np.broadcast_to(np.asarray(y, np.float32), (n,)),
                          np.broadcast_to(np.asarray(idx, np.intp), (n,)), col, glow))

        self._flight_sprites(add)
        self._vortex_sprites(add)
        self._path_sprites(add)
        for p in self.presents:                       # presents in flight glide, not hop
            if p.landed_at is None and p.sprite:
                dr, dc, idx, col = p.sprite
                add(p.x + dc, p.y + dr, idx, col)

        for q in self.particles:
            k = q.life / q.max_life
            ch = "*" if k > 0.6 else ("+" if k > 0.3 else ".")
            col = scale(q.color, 0.4 + 0.6 * k)
            add(q.x, q.y, ord(ch) - FIRST + (N_GLYPHS if k > 0.6 else 0), col, scale(col, 0.6 * k))

        if self.built_at is not None and not self.dismantling and t - self.built_at < 1.1:
            tau = (t - self.built_at) / 1.1                 # shockwave ring as the tree lands
            rad = 4 + 0.95 * self.C * (1 - (1 - tau) ** 2.2)
            phi = np.linspace(0, 2 * math.pi, 200, endpoint=False)
            k = (1 - tau) ** 1.5
            idx = np.where(np.arange(200) % 5 == 0, ord("*") - FIRST, ord(".") - FIRST)
            col = np.array(mix(MINT, WHITE, 0.5), np.float32) * k
            add(self.cx + rad * np.cos(phi), self.fb - self.H * 0.45 + rad * 0.45 * np.sin(phi), idx,
                col, col * 0.5)

        if not parts:
            return None
        xs, ys, idx, cols, glows = (np.concatenate(z) for z in zip(*parts))
        return Sprites(xs * cell_w, ys * cell_h, idx, cols, glows)

    def _flight_sprites(self, add) -> None:
        """The tree characters flying in on the vortex (or back out on reset)."""
        f, s = self.fl, self.fs
        fly = (s > 0) & (s < 1)
        if not fly.any():
            return
        t = self.now
        sel = np.nonzero(fly)[0]
        s = s[sel]
        rad, th_t, rho0, lift, turns = (f[k][sel] for k in ("rad", "theta", "rho0", "lift", "turns"))
        r, own, spark = f["r"][sel], f["color"][sel], f["spark"][sel]
        back = -1.0 if self.dismantling else 1.0             # trail lies where it came from

        def place(sv):
            e = _smootherstep(sv)
            th = th_t - self.spin * (1 - e) * turns
            rho = rho0 + (rad - rho0) * e
            depth = 0.5 + 0.5 * np.cos(th)
            bright = 0.22 + 0.78 * depth
            bright = bright + (1 - bright) * e * e
            # Rings are tilted toward the viewer (back side higher) for a 3D whirl.
            y = r - lift * (1 - e) + 0.22 * rho * np.cos(th) * (1 - e)
            return self.cx + rho * np.sin(th), y, bright, e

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
        add(x, y, idx, col, glow)

        for n, d in enumerate((0.035, 0.07, 0.105)):          # motion-blur trail
            st = np.clip(s - back * d, 0, 1)
            tx, ty, tb, _ = place(st)
            fade = (0.5 - 0.14 * n) * (1 - k[:, 0] * 0.8) * alpha * tb
            add(tx, ty, ord("." if n else "+") - FIRST, spark * fade[:, None])

    def _vortex_sprites(self, add) -> None:
        """Wind ribbons whirling round the tree, and the seed of light at its foot."""
        t = self.now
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
            sy, sx = self.ground - 3, self.cx
            add(sx, sy, ord("*") - FIRST + N_GLYPHS, scale(WHITE, k * pulse), scale(GOLD, 2.2 * k * pulse))
            a = self.vortex_angle * 2.2 + np.arange(6) * (2 * math.pi / 6)
            rr = 2.5 + 1.5 * min(1.0, self.twirl_total / self.COMMIT)
            add(sx + rr * 1.75 * np.sin(a), sy - 0.6 + rr * 0.6 * np.cos(a), ord("+") - FIRST,
                np.array(MINT, np.float32) * k, np.array(MINT, np.float32) * 0.4 * k)
        if alpha <= 0.01:
            return
        rb = self.ribbons
        v = (rb["v"] - rb["rise"] * t) % 1.0
        y0, y1 = self.top - 6, self.ground - 2
        row = y0 + v * (y1 - y0)
        ri = np.clip(np.round(row).astype(int), 0, self.R - 1)
        hw = np.maximum(self.hw[ri], 2)
        rho = hw + rb["extra"] * (1.3 - 0.6 * v)
        energy = 1.0 + 0.8 * self.vortex_energy
        for n in range(5):
            th = rb["phase"] + self.vortex_angle * rb["speed"] - self.spin * n * 0.06 * energy
            depth = 0.5 + 0.5 * np.cos(th)
            k = alpha * (0.15 + 0.85 * depth) * (1 - n / 5) * 0.8
            front = (depth > 0.5) & (np.abs(np.sin(th)) < 0.85)
            idx = np.where(front, ord("-") - FIRST, ord(".") - FIRST)
            col = rb["color"] * k[:, None]
            add(self.cx + rho * np.sin(th), row, idx, col, col * (0.25 if n == 0 else 0.0))

    def _path_sprites(self, add) -> None:
        """The comet racing down the light string to the newest bulb, and the sweep back
        up once the tree is fully lit. Interpolated between cells so they glide."""
        path = self.comet_path
        if not path:
            return
        t = self.now
        pr = np.array([p[0] for p in path], np.float32)
        pc = np.array([p[1] for p in path], np.float32)
        ar = np.arange(len(path), dtype=np.float32)

        def at(fi):
            fi = np.clip(fi, 0, len(path) - 1)
            return np.interp(fi, ar, pc), np.interp(fi, ar, pr)

        heads = []
        if t < self.comet_until and self.built:
            heads.append((float(np.interp(self.comet_u, self.comet_us, ar)), 1.0, GOLD))
        if self.sweep_t is not None and t - self.sweep_t < 1.3 and self.built:
            u = 1.0 - (t - self.sweep_t) / 1.3
            heads.append((float(np.interp(u, self.comet_us, ar)), -1.0, WHITE))
        for fi, direction, color in heads:
            k = np.arange(8, dtype=np.float32)
            x, y = at(fi - direction * k * 0.7)
            fall = 1 - k / 8
            col = np.array([mix(color, WHITE, float(q)) for q in fall], np.float32) * fall[:, None]
            idx = np.where(k == 0, ord("*") - FIRST + N_GLYPHS, np.where(k < 3, ord("+") - FIRST, ord(".") - FIRST))
            add(x, y, idx, col, col * 0.8)

    def _draw_ornament(self, grid: Grid, o: Ornament, t: float) -> None:
        age = t - o.shown_at
        flash = max(0.0, 1 - age / 0.5)
        if age < 0.07:                                       # drops in from above
            grid.put(o.r - 2, o.c, ".", WHITE, 1.0)
            return
        if age < 0.14:
            grid.put(o.r - 1, o.c, "o", mix(o.color, WHITE, 0.6), 1.0, bold=True)
            return
        glint = ((t + o.phase) % o.period) < 0.18
        if o.kind == "bauble":
            swing = math.sin(t * 1.3 + o.phase) if age > 0.8 else math.sin(age * 22)
            hook = "/" if swing > 0.6 else ("\\" if swing < -0.6 else "'")
            grid.put(o.r - 1, o.c, hook, scale(GOLD_DIM, 0.9))
            grid.put(o.r, o.c - 1, "(", scale(o.color, 0.55))
            grid.put(o.r, o.c + 1, ")", scale(o.color, 0.55))
            ball = mix(o.color, WHITE, 0.7) if glint else o.color
            grid.put(o.r, o.c, "*" if glint else "O", ball, 0.15 + (0.9 if glint else 0) + flash, bold=True)
        elif o.kind == "small":
            grid.put(o.r, o.c, "o", mix(o.color, WHITE, 0.6) if glint else o.color, 0.12 + flash, bold=True)
        elif o.kind == "cane":
            stripe = int(t * 1.5 + o.phase) % 2 == 0
            grid.put(o.r, o.c, "J", RED if stripe else WHITE, 0.08 + flash, bold=True)
        elif o.kind == "bow":
            grid.put(o.r, o.c - 1, ">", o.color, 0.05 + flash, bold=True)
            grid.put(o.r, o.c, "o", scale(o.color, 0.7), 0.05 + flash)
            grid.put(o.r, o.c + 1, "<", o.color, 0.05 + flash, bold=True)
        else:  # gingerbread
            grid.put(o.r, o.c, "8", o.color, 0.05 + flash, bold=True)

    def _draw_present(self, grid: Grid, p: Present) -> None:
        t = self.now
        off, squash, wiggle = 0, False, False
        if p.landed_at is not None:
            age = t - p.landed_at
            squash = age < 0.09
            off = -1 if 0.09 < age < 0.24 else 0                 # little bounce on landing
            wiggle = age < 0.7 or ((t + p.phase) % 4.0) < 0.35
        bow = BOW_FRAMES[int(t * 10) % 2] if wiggle else BOW_FRAMES[0]
        r0, c0 = int(round(p.y)) + off, int(round(p.x))
        band = p.depth + 1 + (p.h - p.depth - 2) // 2
        # A glint runs along the ribbon every few seconds.
        glint = int(((t + p.phase) % 3.5) * 24) - 2
        warm = 0.92 + 0.08 * math.sin(t * 2.0 + p.phase)       # lit by the tree
        for dr, dc, ch, col, bold in p.cells:
            if dr == 0 and abs(dc - p.bow_c) <= 2:
                ch = bow[dc - p.bow_c + 2]
            r = r0 + dr + (1 if squash and dr < p.h - 1 else 0)
            c = c0 + dc
            if not (0 <= r < self.R and 0 <= c < self.C):
                continue
            col = scale(col, warm)
            glow = 0.0
            if dr == band and abs(dc - glint) <= 1 and dc < p.w - p.depth:
                k = 1.0 - abs(dc - glint) * 0.5
                col, glow = mix(col, WHITE, 0.7 * k), 0.4 * k
            k = self.caps[r, c]
            if k > 0.2:
                col = mix(col, SNOW, min(0.85, k))
            grid.put(r, c, ch, col, glow, bold)
        # An occasional sparkle pops off the bow.
        if ((t + p.phase * 1.7) % 5.0) < 0.2:
            grid.put(r0 - 1, c0 + p.bow_c + (1 if int(p.phase * 10) % 2 else -1), "+", WHITE, 0.8)

    def _draw_star(self, grid: Grid) -> None:
        if self.star_t is None:
            return
        t = self.now
        age = t - self.star_t
        if age < 0.1:
            art = ["*"]
        elif age < 0.2:
            art = STAR_SMALL
        elif age < 0.32:
            art = STAR_MED
        else:
            art = STAR_BIG
        boost = 1.0 + 1.6 * max(0.0, 1 - age / 0.8)         # overshoot glow on the pop
        pulse = 1.0 + 0.25 * math.sin(t * 3.0)
        cy = self.star_center[0]
        r_start = int(round(cy - (len(art) - 1) / 2))
        cells = set()
        for i, line in enumerate(art):
            c0 = self.cx - len(line) // 2
            for j, ch in enumerate(line):
                if ch == " ":
                    continue
                r, c = r_start + i, c0 + j
                cells.add((r, c))
                body = ch in "#*"
                if body:   # inner highlight toward the upper left of the core
                    hl = max(0.0, 1 - (abs(i - len(art) * 0.4) + abs(j - len(line) * 0.42) * 0.5) / 5)
                    color = mix(STAR_CORE, WHITE, hl)
                else:
                    color = GOLD
                grid.put(r, c, ch, color, (0.16 if body else 0.12) * pulse * boost, bold=body)

        if art is not STAR_BIG:
            return
        # Rays turning slowly around the star.
        spin = t * 0.5
        for k in range(8):
            a = spin + k * math.pi / 4
            d = math.degrees(a) % 180
            ch = "-" if d < 22.5 or d >= 157.5 else ("\\" if d < 67.5 else ("|" if d < 112.5 else "/"))
            b = 0.35 + 0.65 * (0.5 + 0.5 * math.sin(t * 2.2 + k * 1.3))
            for n, rad in enumerate((6.6, 7.6, 8.6)):
                r = int(round(cy + math.sin(a) * rad))
                c = int(round(self.cx + math.cos(a) * rad * 1.75))
                if (r, c) in cells or not (0 <= r < self.R and 0 <= c < self.C) or self.tree[2][r, c]:
                    continue
                fall = 1 - n / 3.5
                grid.put(r, c, ch, scale(GOLD, b * fall), 0.6 * b * fall)
        # Sparkles orbiting the star.
        for k in range(3):
            a = t * 1.6 + k * 2 * math.pi / 3
            r = int(round(cy + math.sin(a) * 5.4))
            c = int(round(self.cx + math.cos(a) * 5.4 * 1.75 * 1.25))
            if (r, c) not in cells and 0 <= r < self.R and 0 <= c < self.C and not self.tree[2][r, c]:
                grid.put(r, c, "+*"[int(t * 6 + k) % 2], WHITE, 0.9, bold=True)
        # Horizontal lens-flare streak.
        fl = 0.5 + 0.5 * math.sin(t * 1.7)
        r = int(round(cy)) - 1
        if 0 <= r < self.R:
            for n in range(12, 24):
                k = (1 - (n - 12) / 12) * fl
                for c in (self.cx - n, self.cx + n):
                    if 0 <= c < self.C and (r, c) not in cells:
                        grid.put(r, c, "-", scale(STAR_CORE, 0.6 * k), 0.4 * k)


def _present_cells(w: int, body: int, depth: int, style) -> tuple[list, int]:
    """A wrapped box drawn in oblique 3D: the lid recedes up and to the right by `depth`
    rows, and the right side shows. Lit from the upper left: bright lid, mid front, dark
    side. The ribbon runs over the lid and down the front, the band wraps round the side,
    and a bow sits on top. Returns cells (dr, dc, ch, colour, bold) and the bow's column."""
    box, ribbon, pattern = style
    mid = w // 2
    lid, side, edge = mix(box, WHITE, 0.32), scale(box, 0.45), scale(box, 0.95)
    rib_side = scale(ribbon, 0.55)
    D = depth
    H = 1 + D + body
    last = H - 1
    band = D + 1 + (body - 1) // 2
    cells: dict[tuple[int, int], tuple] = {}

    def put(r, c, ch, col, bold=False):
        cells[(r, c)] = (ch, col, bold)

    def paper(r, c, k):
        """Wrapping paper: a dim texture with a brighter pattern on top."""
        if pattern == "stripes":
            return ("\\", scale(mix(box, WHITE, 0.3), k)) if (r + c) % 3 == 0 else (":", scale(box, 0.42 * k))
        if pattern == "dots":
            return ("o", scale(mix(box, WHITE, 0.5), k)) if (c % 3 == 1 and r % 2 == 1) else ("#", scale(box, 0.34 * k))
        if pattern == "checks":
            return ("#", scale(box, 0.7 * k)) if (c // 2 + r) % 2 == 0 else (":", scale(box, 0.4 * k))
        return ("*", mix(box, WHITE, 0.6)) if (c * 7 + r * 3) % 5 == 0 else (":", scale(box, 0.42 * k))

    for c in range(D, D + w - 1):                       # back edge of the lid
        put(0, c, "_", lid)
    for j in range(1, D + 1):                           # the lid, receding
        x0 = D - j
        put(j, x0, "/", lid)
        for c in range(x0 + 1, x0 + w - 1):
            put(j, c, "_" if j == D else ":", lid if j == D else scale(lid, 0.4))
        put(j, x0 + mid, "/", ribbon, True)
        put(j, x0 + w - 1, "/", lid)
        for c in range(x0 + w, D + w - 1):
            put(j, c, ":", scale(side, 0.6))
        put(j, D + w - 1, "|", side)
    for r in range(D + 1, H):                           # the front
        for c in range(w):
            if c in (0, w - 1):
                put(r, c, "|", edge)
            elif c == mid:
                put(r, c, "+" if r == band else "|", ribbon, True)
            elif r == band:
                put(r, c, "=", ribbon)
            elif r == last:
                put(r, c, "_", edge)
            else:
                ch, col = paper(r, c, 1.08 - 0.3 * c / w)
                put(r, c, ch[0], col)
        for k in range(D):                              # the right side
            c = w + k
            if r == last - k:
                put(r, c, "/", side)
            elif r < last - k:
                if r == band:
                    put(r, c, "=", rib_side)
                else:
                    put(r, c, "|" if k == D - 1 else ":", side if k == D - 1 else scale(side, 0.6))
    bow_c = mid + (D + 1) // 2
    put(0, bow_c - 3, "~", rib_side)                    # ribbon tails beside the bow
    put(0, bow_c + 3, "~", rib_side)
    for i in range(5):
        put(0, bow_c - 2 + i, BOW_FRAMES[0][i], ribbon, True)
    return [(r, c, ch, col, bold) for (r, c), (ch, col, bold) in sorted(cells.items())], bow_c
