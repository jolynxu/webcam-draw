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

import cv2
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


def _needle(r: int, c: int, u: float) -> str:
    """The needle character at a foliage cell: rows of strokes drooping outward (/ on the
    left, \\ on the right, ^ down the middle) alternating with rows of sparse tufts, so the
    tree reads as layered branches rather than scribbles; the green body shows between."""
    side = "^" if abs(u) < 0.12 else ("/" if u < 0 else "\\")
    if r % 2 == 0:
        return side if c % 2 == 0 else (" " if abs(u) > 0.12 else "^")
    return "^" if (c + r // 2) % 3 == 0 else " "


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
PRESENT_SIZES = [(9, 3, 1), (11, 3, 1), (11, 4, 2), (13, 4, 2), (15, 5, 2), (7, 4, 1), (17, 2, 2), (9, 5, 1)]
BOW_FRAMES = ["(\\o/)", "<\\o/>"]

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
    vx: float = 0.0
    landed_at: float | None = None    # first touchdown
    resting: bool = False             # done bouncing (it may still ride a moving base)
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
    GRAVITY = 70.0         # rows / s^2 for falling presents
    BOUNCE = 0.34          # fraction of speed kept on each bounce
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
        bgs = np.zeros((R, C, 3), np.float32)        # the solid body behind the needles
        bold = np.zeros((R, C), bool)
        self.cap_mask = np.zeros((R, C), bool)       # where snow can settle
        self.interior = np.zeros((R, C), bool)       # where ornaments can hang
        self.hw = np.full(R, -1, int)                # silhouette half-width per row

        def put(r, c, ch, color, cap=False, inner=False, bg=None, b=False):
            if 0 <= r < R and 0 <= c < C:
                chars[r, c] = ord(ch) - FIRST
                colors[r, c] = color
                mask[r, c] = True
                bgs[r, c] = bg if bg is not None else (0, 0, 0)
                bold[r, c] = b
                self.cap_mask[r, c] = cap
                self.interior[r, c] = inner

        # (start, end) as fractions of the height; (top, bottom) half-widths as fractions of H
        tiers = [(0.00, 0.19, 0.00, 0.23), (0.12, 0.36, 0.07, 0.37), (0.28, 0.53, 0.13, 0.51),
                 (0.45, 0.70, 0.20, 0.64), (0.62, 0.86, 0.27, 0.77), (0.78, 1.00, 0.34, 0.89)]
        spans = [(top + round(a * (H - 1)), top + round(b * (H - 1)), w0 * H, w1 * H)
                 for a, b, w0, w1 in tiers]
        self.spans = spans

        def body(idx: float) -> tuple:
            """Background green for a shade level 0 (deep shadow) .. 5 (sunlit)."""
            i = max(0.0, min(5.0, idx))
            lo, k = int(i), i - int(i)
            return scale(mix(GREENS[lo], GREENS[min(5, lo + 1)], k), 0.34)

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
                elif r > top + 2:                         # gently uneven edges
                    left -= rng.choice((-1, 0, 0, 0, 0, 1))
                    right += rng.choice((-1, 0, 0, 0, 0, 1))
                self.hw[r] = max(self.hw[r], max(cx - left, right - cx))
                for c in range(left, right + 1):
                    u = (c - cx) / max(1.0, hw)
                    # Light from the upper left; darker toward the edges and the bottom of
                    # each tier's inside, and in the shadow under the tier above.
                    sh = 3.3 - 1.4 * u + 0.8 * f - 0.8 * abs(u) ** 3
                    if above_hem is not None and 0 < r - above_hem <= 3:
                        sh -= 1.8 / (r - above_hem)
                    sh += (_hash01(r, c, 7) - 0.5) * 0.5
                    glyph_col = scale(GREENS[max(0, min(5, int(round(sh + 0.9))))], 1.05)
                    if left == right:
                        put(r, c, "^", GREENS[5], cap=True, bg=body(4), b=True)
                    elif c == left:
                        put(r, c, "/", GREENS[4], cap=True, bg=scale(body(sh), 0.55), b=True)
                    elif c == right:
                        put(r, c, "\\", GREENS[2], cap=True, bg=scale(body(sh), 0.55), b=True)
                    elif hem:                             # drooping branch tips: \_/\_/
                        k = (c - left) % 3
                        put(r, c, "\\_/"[k], scale(GREENS[3 if u < 0.1 else 2], 1.1), cap=True,
                            bg=scale(body(sh - 0.5), 0.75), b=True)
                        if k == 1 and _hash01(r, c, 3) < 0.35 and r + 1 < R:
                            under = scale(bgs[r + 1, c], 0.8) if mask[r + 1, c] else None
                            put(r + 1, c, "'", GREENS[2], b=True, bg=under)
                    else:
                        ch = _needle(r, c, u)
                        put(r, c, ch, glyph_col, inner=abs(u) < 0.82, bg=body(sh), b=True)

        # Trunk with wood grain.
        self.tw = tw = max(2, round(H * 0.06))
        for r in range(self.fb + 1, self.ground - 2):
            for c in range(cx - tw, cx + tw + 1):
                bark_bg = scale(BARK[1], 0.45 - 0.12 * (c - cx) / tw)
                if c == cx - tw:
                    put(r, c, "|", BARK[2], bg=bark_bg, b=True)
                elif c == cx + tw:
                    put(r, c, "|", BARK[0], bg=bark_bg, b=True)
                else:
                    put(r, c, "|" if (c - cx) % 2 == 0 else ":", BARK[2], bg=bark_bg)

        # Wooden tub with a metal band.
        th = tw + 5
        self.tub_hw = th
        g = self.ground
        for c in range(cx - th - 1, cx + th + 2):
            edge = c in (cx - th - 1, cx + th + 1)
            put(g - 2, c, "[" if c == cx - th - 1 else ("]" if edge else "="), METAL if edge else WOOD[2],
                cap=True, bg=scale(WOOD[2], 0.45), b=True)
        for c in range(cx - th, cx + th + 1):
            slat = (c - cx) % 3 == 0
            shade = 0.5 - 0.2 * (c - cx) / th
            put(g - 1, c, "|" if slat else ":", WOOD[0] if slat else WOOD[2], bg=scale(WOOD[1], shade), b=slat)
        for c in range(cx - th + 1, cx + th):
            put(g, c, "=", METAL, bg=scale(METAL, 0.3), b=True)
        put(g, cx - th, "\\", WOOD[0], bg=scale(WOOD[1], 0.25))
        put(g, cx + th, "/", WOOD[0], bg=scale(WOOD[1], 0.2))

        self.tree = (chars, colors, mask)
        self.tree_bg, self.tree_bold = bgs, bold
        rr, cc = np.mgrid[0:R, 0:C].astype(np.float32)
        self.tree_wave = (cc * 0.09 - rr * 0.05)[..., None]    # phase of the wind shimmer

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
            "bg": self.tree_bg[rr, cc],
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
        self.star_spin_t = -10.0          # a re-clap flips the star round once
        self.star_ring_t = -10.0
        self.star_twinkles: list[tuple[float, int]] = []
        self.next_twinkle = 0.0
        self.next_dust = 0.0
        self._star = None                 # this frame's star geometry, shared with sprites()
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
            row, c0, base = spot
            # It pops into being where you snapped, hops up a little, then follows a
            # ballistic arc that lands exactly on its spot.
            start_x = float(min(max(col - w / 2, 0), self.C - w))
            start_y = float(max(-h, row - 13 - self.rng.uniform(0, 3)))
            vy0 = -self.rng.uniform(8, 12)
            g = self.GRAVITY
            fall = (-vy0 + math.sqrt(vy0 * vy0 + 2 * g * max(1.0, row - start_y))) / g
            style = self.rng.choice(PRESENT_STYLES)
            p = Present(w, h, row, c0, style, start_x, start_y, self.rng.uniform(0, 4), vy=vy0,
                        vx=(c0 - start_x) / fall, base=base, depth=depth)
            p.cells, p.bow_c = _present_cells(fw, body, depth, style)
            p.sprite = (np.array([c[0] for c in p.cells], np.float32),
                        np.array([c[1] for c in p.cells], np.float32),
                        np.array([ord(c[2]) - FIRST + (N_GLYPHS if c[4] else 0) for c in p.cells], np.intp),
                        np.array([c[3] for c in p.cells], np.float32),
                        np.array([c[5] or (0, 0, 0) for c in p.cells], np.float32))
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

        for p in self.presents:                               # in order: bases before what's on them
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
            if t >= self.next_dust:                       # magic dust drifting down from it
                self.next_dust = t + self.rng.uniform(0.08, 0.2)
                sr, sc = self.star_center
                self.particles.append(Particle(sc + self.rng.uniform(-6, 6), sr + self.rng.uniform(0, 3),
                                               self.rng.uniform(-3, 3), self.rng.uniform(1, 4), 1.4, 1.4,
                                               self.rng.choice([GOLD, STAR_LIGHT, WHITE])))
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
        if p.vy > 5.0:
            p.vy = -p.vy * self.BOUNCE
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
            # A soft gust of light ripples across the needles now and then.
            shimmer = 1.0 + 0.07 * np.sin(t * 1.3 - self.tree_wave) * (0.5 + 0.5 * math.sin(t * 0.31))
            tinted = np.minimum(colors * lit * shimmer, 255) * (1 - cap) + np.array(SNOW, np.float32) * cap
            body = self.tree_bg * lit * shimmer * (1 - cap) + np.array(scale(SNOW, 0.55), np.float32) * cap
            grid.blit(on, chars, tinted, self.tree_bold, body)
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
        spill = np.zeros((R, C, 3), np.float32) if self.progress > 0 else None
        for it in self.items:
            if it.shown_at is None or not on[it.r, it.c]:
                continue
            flash = max(0.0, 1 - (t - it.shown_at) / 0.5)
            if it.kind == "tinsel":
                hi = max(0.0, math.cos(it.u * 60 - t * 3)) ** 6
                col = mix(scale(it.color, 0.65 + 0.35 * hi), WHITE, 0.4 * hi)
                grid.put(it.r, it.c, it.ch, col, 0.08 + 0.35 * hi + flash, bold=True)
            elif it.kind == "wire":
                grid.put(it.r, it.c, ".", it.color)
            elif it.kind == "bulb":
                b0, c0 = self._bulb(it, prev)
                b1, c1 = self._bulb(it, cur)
                b, col = b0 + (b1 - b0) * fade, mix(c0, c1, fade)
                b = min(1.0, b + 0.8 * self.star_flash())       # a clap flares every light
                col = mix(scale(col, 0.45 + 0.55 * b), WHITE, 0.6 * flash)
                grow = min(1.0, (t - it.shown_at) / 0.25)         # fades up as it's lit
                grow = grow * grow * (3 - 2 * grow)
                grid.put(it.r, it.c, "o", scale(col, 0.3 + 0.7 * grow),
                         (0.3 + 0.7 * b) * grow + 0.7 * flash, bold=True)
                if spill is not None:                     # its light falls on the branches
                    spill[it.r, it.c] += np.array(col, np.float32) * (0.35 + 0.65 * b) * grow
            else:  # fairy sparkle, fading smoothly in and out
                b = max(0.0, math.sin(t * it.speed * 0.5 + it.phase)) ** 2
                if b > 0.03:
                    grid.put(it.r, it.c, "+", scale(it.color, b), 0.35 * b, bold=True)

        for o in self.ornaments:
            if o.shown_at is not None and on[o.r, o.c]:
                self._draw_ornament(grid, o, t)

        if spill is not None and spill.any():            # coloured light pooling on the needles
            halo = cv2.GaussianBlur(spill, (0, 0), sigmaX=1.6, sigmaY=0.9)
            grid.bg[on] += halo[on] * 0.55

        # --- presents, snow, star
        for p in self.presents:
            if self._settled(p):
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
            if not self._settled(p) and p.sprite:
                dr, dc = p.sprite[0], p.sprite[1]
                cc = np.round(p.x + dc).astype(int)
                for rr in (np.floor(p.y + dr).astype(int), np.floor(p.y + dr).astype(int) + 1):
                    ok = (rr >= 0) & (rr < R) & (cc >= 0) & (cc < C)
                    grid.chars[rr[ok], cc[ok]] = 0
                    grid.colors[rr[ok], cc[ok]] = 0
                    grid.glow[rr[ok], cc[ok]] = 0
                    grid.bg[rr[ok], cc[ok]] = 0

        if self.toast_text and t - self.toast_t < 1.8:
            a = 1.0 - max(0.0, (t - self.toast_t - 1.2) / 0.6)
            grid.text(1, 2, f" {self.toast_text} ", scale(GOLD, a), 0.5 * a, opaque_spaces=True, bold=True)

    # ================================================================ sprites

    def sprites(self, cell_w: int, cell_h: int) -> Sprites | None:
        """Everything in motion this frame, as free-moving glyphs (positions in cells)."""
        t = self.now
        parts: list[tuple] = []        # (x, y, glyph idx, colors (n,3), glow (n,3))

        def add(x, y, idx, col, glow=None, bg=None):
            x = np.atleast_1d(np.asarray(x, np.float32))
            n = len(x)
            col = np.broadcast_to(np.asarray(col, np.float32), (n, 3))
            glow = np.zeros((n, 3), np.float32) if glow is None else np.broadcast_to(
                np.asarray(glow, np.float32), (n, 3))
            bg = np.zeros((n, 3), np.float32) if bg is None else np.broadcast_to(
                np.asarray(bg, np.float32), (n, 3))
            parts.append((x, np.broadcast_to(np.asarray(y, np.float32), (n,)),
                          np.broadcast_to(np.asarray(idx, np.intp), (n,)), col, glow, bg))

        self._flight_sprites(add)
        self._vortex_sprites(add)
        self._path_sprites(add)
        self._star_sprites(add)
        for p in self.presents:                       # presents in motion glide, not hop
            if not self._settled(p) and p.sprite:
                dr, dc, idx, col, bg = p.sprite
                add(p.x + dc, p.y + dr, idx, col, None, bg)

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
        xs, ys, idx, cols, glows, bgs = (np.concatenate(z) for z in zip(*parts))
        return Sprites(xs * cell_w, ys * cell_h, idx, cols, glows, bgs if bgs.any() else None)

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
        settle = np.clip((s - 0.82) / 0.18, 0, 1)            # its green body fades in as it lands
        add(x, y, idx, col, glow, f["bg"][sel] * (settle * settle * alpha)[:, None])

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
        gph = ((t + o.phase) % o.period) / 0.35                    # a smooth glint, not a blink
        glint = math.sin(math.pi * gph) ** 2 if gph < 1 else 0.0
        if o.kind == "bauble":
            swing = math.sin(t * 1.3 + o.phase) if age > 0.8 else math.sin(age * 22)
            hook = "/" if swing > 0.6 else ("\\" if swing < -0.6 else "'")
            grid.put(o.r - 1, o.c, hook, scale(GOLD_DIM, 0.9))
            grid.put(o.r, o.c - 1, "(", scale(o.color, 0.55))
            grid.put(o.r, o.c + 1, ")", scale(o.color, 0.55))
            grid.put(o.r, o.c, "O", mix(o.color, WHITE, 0.7 * glint), 0.15 + 0.9 * glint + flash, bold=True)
        elif o.kind == "small":
            grid.put(o.r, o.c, "o", mix(o.color, WHITE, 0.6 * glint), 0.12 + 0.5 * glint + flash, bold=True)
        elif o.kind == "cane":
            stripe = 0.5 + 0.5 * math.sin(t * 2.4 + o.phase)
            grid.put(o.r, o.c, "J", mix(RED, WHITE, stripe), 0.08 + flash, bold=True)
        elif o.kind == "bow":
            grid.put(o.r, o.c - 1, ">", o.color, 0.05 + flash, bold=True)
            grid.put(o.r, o.c, "o", scale(o.color, 0.7), 0.05 + flash)
            grid.put(o.r, o.c + 1, "<", o.color, 0.05 + flash, bold=True)
        else:  # gingerbread
            grid.put(o.r, o.c, "8", o.color, 0.05 + flash, bold=True)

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
        flip = math.cos(2 * math.pi * (k * k * (3 - 2 * k)))
        flip *= math.cos(0.22 * math.sin(t * 0.7))                      # slow idle wobble
        light = math.radians(-125 + 25 * math.sin(t * 0.9))              # light drifts: facets shimmer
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
