"""The ASCII Christmas scene: tree, lights, ornaments, star, presents and snow.

Everything lives on a character grid (rows x cols). `Scene.draw(grid)` paints the
current state; gestures call `add_lights`, `pop_star`, `spawn_present`, `snow`.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np

from ascii_render import FIRST, Grid


def rgb(r: float, g: float, b: float) -> tuple[float, float, float]:
    """Colours are written as RGB for readability but stored BGR for OpenCV."""
    return (float(b), float(g), float(r))


def scale(color, k: float):
    return (color[0] * k, color[1] * k, color[2] * k)


def mix(a, b, k: float):
    return tuple(a[i] * (1 - k) + b[i] * k for i in range(3))


GREENS = [rgb(16, 66, 30), rgb(26, 104, 42), rgb(40, 142, 54), rgb(66, 182, 72), rgb(130, 222, 110)]
BARK = [rgb(82, 46, 20), rgb(122, 76, 36), rgb(156, 102, 54)]
GOLD = rgb(255, 196, 60)
GOLD_DIM = rgb(196, 136, 36)
STAR_CORE = rgb(255, 246, 196)
WHITE = rgb(255, 250, 236)
SNOW = rgb(232, 240, 255)
LIGHT_COLORS = [rgb(255, 54, 54), rgb(255, 190, 30), rgb(60, 140, 255),
                rgb(255, 80, 214), rgb(40, 230, 230), rgb(110, 255, 100)]
ORNAMENTS = [
    ("O", rgb(225, 36, 48)), ("O", rgb(56, 104, 240)), ("O", rgb(196, 76, 224)),
    ("O", rgb(226, 228, 242)), ("o", rgb(255, 186, 44)), ("J", rgb(244, 64, 64)),
    ("&", rgb(236, 36, 60)), ("%", rgb(255, 204, 72)),
]
PRESENT_STYLES = [  # box, ribbon, wrapping-paper pattern
    (rgb(214, 40, 52), rgb(255, 206, 72), "."),
    (rgb(38, 164, 72), rgb(232, 48, 48), ":"),
    (rgb(62, 112, 232), rgb(216, 226, 242), "*"),
    (rgb(162, 72, 214), rgb(255, 202, 72), "'"),
    (rgb(236, 236, 242), rgb(222, 40, 52), "+"),
    (rgb(240, 178, 40), rgb(36, 150, 70), "."),
]
FOLIAGE = "^^^^^^^^'\""
PRESENT_SIZES = [(6, 3), (6, 4), (8, 4), (8, 5), (10, 4), (10, 5)]

STAR_SMALL = [
    "\\|/",
    "-*-",
    "/|\\",
]
STAR_BIG = [
    "     A     ",
    "    /#\\    ",
    "___/###\\___",
    "`.#######.'",
    "  /##.##\\  ",
    " /.'   '.\\ ",
]


@dataclass
class Item:
    """A light, a strand of tinsel or an ornament, revealed by twirl progress."""
    r: int
    c: int
    ch: str
    color: tuple
    threshold: float
    kind: str                 # bulb / fairy / tinsel / ornament
    phase: float = 0.0
    speed: float = 0.0
    shown_at: float | None = None


@dataclass
class Present:
    w: int
    h: int
    row: int                  # target top row
    col: int                  # target left column
    cells: list
    x: float
    y: float
    vy: float = 0.0
    landed_at: float | None = None
    base: "Present | None" = None
    has_top: bool = False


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
    ch: str
    bright: float


class Scene:
    MAX_PRESENTS = 14
    MAX_FLAKES = 450
    MAX_DRIFT = 2.6

    def __init__(self, rows: int, cols: int, seed: int = 7):
        self.R, self.C = rows, cols
        self.seed = seed
        self.rng = random.Random(seed)
        self.ground = rows - 3
        self.fb = self.ground - 3                       # foliage bottom row
        self.cx = cols // 2
        self.H = max(10, min(self.fb - 7, int(cols * 0.36)))
        self.top = self.fb - self.H + 1
        self.star_center = (self.top - 3.5, float(self.cx))
        self.now = 0.0
        self._build_tree()
        self._build_decorations()
        self.reset()

    # ------------------------------------------------------------------ build

    def _build_tree(self) -> None:
        R, C, H, cx, top = self.R, self.C, self.H, self.cx, self.top
        rng = random.Random(self.seed)
        self.tree_chars = np.zeros((R, C), np.uint8)
        self.tree_colors = np.zeros((R, C, 3), np.float32)
        self.tree_mask = np.zeros((R, C), bool)
        self.cap_mask = np.zeros((R, C), bool)       # where snow can settle
        self.interior = np.zeros((R, C), bool)       # where ornaments can hang
        self.hw = np.full(R, -1, int)                # silhouette half-width per row

        def put(r, c, ch, color, cap=False, inner=False):
            if 0 <= r < R and 0 <= c < C:
                self.tree_chars[r, c] = ord(ch) - FIRST
                self.tree_colors[r, c] = color
                self.tree_mask[r, c] = True
                self.cap_mask[r, c] = cap
                self.interior[r, c] = inner

        # (start, end) as fractions of the height, (top, bottom) half-widths as fractions of H
        tiers = [(0.00, 0.30, 0.00, 0.34), (0.20, 0.52, 0.12, 0.50),
                 (0.42, 0.76, 0.22, 0.66), (0.66, 1.00, 0.34, 0.84)]
        spans = [(top + round(a * (H - 1)), top + round(b * (H - 1)), w0 * H, w1 * H)
                 for a, b, w0, w1 in tiers]

        for ti in reversed(range(len(spans))):          # bottom tier first; upper tiers overhang
            r0, r1, w0, w1 = spans[ti]
            above_hem = spans[ti - 1][1] if ti > 0 else None
            for r in range(r0, r1 + 1):
                f = (r - r0) / max(1, r1 - r0)
                hw = int(round(w0 + (w1 - w0) * f))
                hem = r == r1
                if hem:
                    hw += 1
                self.hw[r] = max(self.hw[r], hw)
                for c in range(cx - hw, cx + hw + 1):
                    if hw == 0:
                        put(r, c, "^", GREENS[4], cap=True)
                        continue
                    u = (c - cx) / hw                    # -1 (left) .. 1 (right)
                    if c == cx - hw:
                        put(r, c, "/", GREENS[3], cap=True)
                    elif c == cx + hw:
                        put(r, c, "\\", GREENS[2], cap=True)
                    elif hem and (c == cx - hw + 1 or c == cx + hw - 1):
                        put(r, c, "_", GREENS[2], cap=True)
                    elif hem:
                        ch = rng.choice("~^~^'")
                        put(r, c, ch, GREENS[1 if u > 0.2 else 2], cap=True)
                    else:
                        shade = 2.3 - 1.2 * u + 0.7 * f + rng.uniform(-0.9, 0.9)
                        if above_hem is not None and 0 < r - above_hem <= 2:
                            shade -= 1.4 / (r - above_hem)    # shadow under the tier above
                        idx = max(0, min(4, int(shade)))
                        ch = rng.choice(FOLIAGE) if idx < 4 else rng.choice("^A*")
                        put(r, c, ch, GREENS[idx], inner=abs(u) < 0.8)

        # Trunk, flaring into roots on the ground row.
        self.tw = tw = max(2, round(H * 0.08))
        for r in range(self.fb + 1, self.ground + 1):
            for c in range(cx - tw, cx + tw + 1):
                if c in (cx - tw, cx + tw):
                    ch, col = "|", BARK[0]
                else:
                    ch = "|" if (c - cx) % 2 == 0 else ":"
                    col = BARK[2] if c < cx else BARK[1]
                put(r, c, ch, col)
        put(self.ground, cx - tw - 1, "/", BARK[1])
        put(self.ground, cx + tw + 1, "\\", BARK[0])
        put(self.ground, cx - tw - 2, "_", BARK[0])
        put(self.ground, cx + tw + 2, "_", BARK[0])

    def _helix(self, phase: float, turns: float, u0: float = 0.07, u1: float = 0.97):
        """Front-facing cells of a spiral wrapped around the tree, top to bottom."""
        cells, seen = [], set()
        n = 5000
        for i in range(n):
            u = u0 + (u1 - u0) * i / (n - 1)
            a = phase + u * turns * 2 * math.pi
            if math.cos(a) < 0.1:                       # behind the tree
                continue
            # Sag toward the front so each pass reads as a draped swag.
            r = int(round(self.top + u * (self.H - 1) + 1.4 * math.cos(a) * min(1.0, u * 4)))
            if not 0 <= r < self.R:
                continue
            hw = self.hw[r]
            if hw <= 1:
                continue
            c = int(round(self.cx + (hw - 1.2) * math.sin(a)))
            if (r, c) in seen or not self.tree_mask[r, c]:
                continue
            seen.add((r, c))
            cells.append((r, c, (u - u0) / (u1 - u0)))
        return cells

    def _build_decorations(self) -> None:
        rng = random.Random(self.seed + 1)
        turns = 3.2
        self.items: list[Item] = []
        used: set[tuple[int, int]] = set()

        def thr(u):
            return 0.02 + 0.93 * u

        for i, (r, c, u) in enumerate(self._helix(0.0, turns)):
            ch = "~"
            self.items.append(Item(r, c, ch, GOLD if i % 2 else GOLD_DIM, thr(u), "tinsel"))
            used.add((r, c))

        for k, phase in enumerate((2 * math.pi / 3, 4 * math.pi / 3)):
            for i, (r, c, u) in enumerate(self._helix(phase, turns)):
                used.add((r, c))
                if i % 2:
                    continue
                color = LIGHT_COLORS[(i // 2 + 3 * k) % len(LIGHT_COLORS)]
                self.items.append(Item(r, c, "o", color, thr(u), "bulb",
                                       rng.uniform(0, 2 * math.pi), rng.uniform(1.5, 4.0)))

        # Ornaments: spaced out, away from the garlands.
        candidates = [(r, c) for r, c in zip(*np.nonzero(self.interior)) if (r, c) not in used]
        rng.shuffle(candidates)
        placed: list[tuple[int, int]] = []
        want = int(self.H * 1.1)
        for r, c in candidates:
            if len(placed) >= want:
                break
            if any(abs(r - pr) <= 1 and abs(c - pc) <= 3 for pr, pc in placed):
                continue
            if any((r, c + d) in used for d in (-1, 1)):
                continue
            placed.append((r, c))
        order = list(range(len(placed)))
        rng.shuffle(order)
        for k, (r, c) in zip(order, placed):
            ch, color = rng.choice(ORNAMENTS)
            self.items.append(Item(int(r), int(c), ch, color,
                                   0.3 + 0.65 * k / max(1, len(placed)), "ornament"))
            used.add((r, c))

        # Fairy sparkles: tiny white twinkles that come in during the second half.
        free = [(r, c) for r, c in candidates if (r, c) not in used]
        for r, c in free[: int(self.H * 1.2)]:
            self.items.append(Item(int(r), int(c), ".", WHITE, 0.45 + 0.55 * rng.random(),
                                   "fairy", rng.uniform(0, 2 * math.pi), rng.uniform(3.0, 7.0)))

    # ---------------------------------------------------------------- events

    def reset(self) -> None:
        self.progress = 0.0
        self.star_t: float | None = None
        self.presents: list[Present] = []
        self.particles: list[Particle] = []
        self.flakes: list[Flake] = []
        self.spawn_acc = 0.0
        self.snow_level = 0.0
        self.drift = np.zeros(self.C, np.float32)
        self.caps = np.zeros((self.R, self.C), np.float32)
        self.present_cap = np.zeros((self.R, self.C), bool)
        self.toast_text: str | None = None
        self.toast_t = -10.0
        for it in self.items:
            it.shown_at = None

    def toast(self, text: str) -> None:
        self.toast_text, self.toast_t = text, self.now

    def add_lights(self, amount: float) -> None:
        before = self.progress
        self.progress = min(1.0, self.progress + amount)
        for it in self.items:
            if it.shown_at is None and it.threshold <= self.progress:
                it.shown_at = self.now
        if before < 1.0 <= self.progress:
            self.toast("* fully lit! *")

    def pop_star(self) -> None:
        first = self.star_t is None
        self.star_t = self.now
        sr, sc = self.star_center
        for _ in range(56):
            a = self.rng.uniform(0, 2 * math.pi)
            spd = self.rng.uniform(5, 20)
            life = self.rng.uniform(0.7, 1.5)
            self.particles.append(Particle(sc, sr, math.cos(a) * spd * 1.8, math.sin(a) * spd,
                                           life, life, self.rng.choice([GOLD, STAR_CORE, WHITE])))
        self.toast("* STAR! *" if first else "* sparkle! *")

    def snow(self, dt: float) -> None:
        if self.snow_level == 0:
            self.toast("* let it snow *")
        self.snow_level = min(1.0, self.snow_level + dt * 0.4)

    def toggle_snow(self) -> None:
        if self.snow_level > 0:
            self.snow_level = 0.0
        else:
            self.snow(0.0)
            self.snow_level = 0.6

    def spawn_present(self, col: float) -> bool:
        if len(self.presents) >= self.MAX_PRESENTS:
            return False
        sizes = PRESENT_SIZES[:]
        first = self.rng.choice(sizes)
        sizes.sort(key=lambda s: (s != first, s[0] * s[1]))  # chosen size, else smallest first
        for w, h in sizes:
            spot = self._find_spot(w, h, col)
            if spot is None:
                continue
            row, c0, base = spot
            cells = _present_cells(w, h, self.rng.choice(PRESENT_STYLES))
            start_x = float(min(max(col - w / 2, 0), self.C - w))
            p = Present(w, h, row, c0, cells, start_x, float(-h - 1), base=base)
            if base is not None:
                base.has_top = True
            self.presents.append(p)
            self.toast("+1 present")
            return True
        return False

    def _find_spot(self, w: int, h: int, pref_col: float):
        cx, tw = self.cx, self.tw
        area = int(self.hw[self.fb] + 14)
        lo, hi = max(1, cx - area), min(self.C - 1, cx + area)
        t0, t1 = cx - tw - 3, cx + tw + 3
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
        bases = [p for p in self.presents if p.base is None and not p.has_top and p.w >= w + 2]
        if not bases:
            return None
        p = min(bases, key=lambda p: abs(p.col + p.w / 2 - pref_col))
        return p.row - h + 1, p.col + (p.w - w) // 2, p

    # ---------------------------------------------------------------- update

    def update(self, t: float) -> None:
        dt = min(0.1, max(0.0, t - self.now)) if self.now else 0.0
        self.now = t

        for p in self.presents:
            if p.landed_at is not None:
                continue
            p.vy += 45 * dt
            p.y += p.vy * dt
            p.x += (p.col - p.x) * min(1.0, 8 * dt)
            if p.y >= p.row:
                p.y, p.x, p.landed_at = float(p.row), float(p.col), t
                for dr, dc, _ch, _col in p.cells:
                    if dr == 0 and 0 <= p.row < self.R and 0 <= p.col + dc < self.C:
                        self.present_cap[p.row, p.col + dc] = True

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

        self._update_snow(dt)

    def _update_snow(self, dt: float) -> None:
        rng = self.rng
        if self.snow_level > 0:
            self.spawn_acc += self.snow_level * self.C * 0.5 * dt
            while self.spawn_acc >= 1:
                self.spawn_acc -= 1
                if len(self.flakes) >= self.MAX_FLAKES:
                    continue
                depth = rng.random()                     # 0 = far away, 1 = close
                ch = "." if depth < 0.45 else ("+" if depth < 0.8 else "*")
                self.flakes.append(Flake(rng.uniform(0, self.C - 1), -1.0, 3 + 6 * depth,
                                         rng.uniform(0, 2 * math.pi), ch, 0.5 + 0.5 * depth))
        keep = []
        for f in self.flakes:
            f.y += f.vy * dt
            f.x += math.sin(self.now * 1.4 + f.phase) * 1.5 * dt
            c = int(round(f.x))
            if not 0 <= c < self.C:
                continue
            r = int(f.y)
            if r >= 0:
                if r >= self.ground - int(self.drift[c]):
                    self._settle_ground(c)
                    continue
                if (self.cap_mask[r, c] or self.present_cap[r, c]) and rng.random() < 0.05:
                    self.caps[r, c] = min(1.0, self.caps[r, c] + 0.34)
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

    # ------------------------------------------------------------------ draw

    def draw(self, grid: Grid) -> None:
        grid.clear()
        t = self.now
        R, C = self.R, self.C

        # Ground line and snow drifts.
        for c in range(C):
            grid.put(self.ground, c, "_", scale(SNOW, 0.42))
        for c in np.nonzero(self.drift > 0.05)[0]:
            d = float(self.drift[c])
            full, frac = int(d), d - int(d)
            for k in range(full):
                grid.put(self.ground - k, int(c), "=", scale(SNOW, 0.7 + 0.1 * k))
            if frac > 0.15:
                ch = "." if frac < 0.45 else "~"
                grid.put(self.ground - full, int(c), ch, scale(SNOW, 0.9))

        # Tree body, whitened where snow has settled, slightly brighter once lit.
        m = self.tree_mask
        cap = (np.clip(self.caps, 0, 1) * 0.85)[..., None]
        lit = 1.0 + 0.25 * self.progress
        colors = np.minimum(self.tree_colors * lit, 255) * (1 - cap) + np.array(SNOW, np.float32) * cap
        grid.chars[m] = self.tree_chars[m]
        grid.colors[m] = colors[m]
        grid.occupied |= m

        # Lights, tinsel and ornaments.
        for it in self.items:
            if it.shown_at is None:
                continue
            age = t - it.shown_at
            flash = max(0.0, 1 - age / 0.5)
            if it.kind == "tinsel":
                shimmer = 0.8 + 0.2 * math.sin(t * 3 + it.c * 0.7)
                grid.put(it.r, it.c, it.ch, scale(it.color, shimmer), 0.1 + flash)
            elif it.kind == "ornament":
                ch = "." if age < 0.15 else it.ch
                grid.put(it.r, it.c, ch, it.color, 0.12 + 0.8 * flash)
            else:
                b = 0.5 + 0.5 * math.sin(t * it.speed + it.phase)
                if it.kind == "bulb":
                    ch = "*" if b > 0.94 else "o"
                    col = mix(scale(it.color, 0.55 + 0.45 * b), WHITE, 0.6 * flash)
                    grid.put(it.r, it.c, ch, col, 0.35 + 0.55 * b + 1.2 * flash)
                else:  # fairy sparkle
                    if b < 0.35:
                        continue
                    ch = "+" if b > 0.9 else "."
                    grid.put(it.r, it.c, ch, scale(it.color, b), 0.4 * b)

        # Presents that have landed.
        for p in self.presents:
            if p.landed_at is not None:
                self._draw_present(grid, p)

        # Falling snow.
        for f in self.flakes:
            r, c = int(f.y), int(round(f.x))
            if 0 <= r < R and 0 <= c < C:
                grid.put(r, c, f.ch, scale(SNOW, f.bright), 0.15 if f.ch == "*" else 0.0)

        self._draw_star(grid)

        for q in self.particles:
            k = q.life / q.max_life
            ch = "*" if k > 0.6 else ("+" if k > 0.3 else ".")
            grid.put(int(round(q.y)), int(round(q.x)), ch, scale(q.color, 0.4 + 0.6 * k), 0.9 * k)

        for p in self.presents:
            if p.landed_at is None:
                self._draw_present(grid, p)

        if self.toast_text and t - self.toast_t < 1.8:
            a = 1.0 - max(0.0, (t - self.toast_t - 1.2) / 0.6)
            grid.text(1, 2, f" {self.toast_text} ", scale(GOLD, a), 0.5 * a, opaque_spaces=True)

    def _draw_present(self, grid: Grid, p: Present) -> None:
        off = 0
        if p.landed_at is not None and 0.05 < self.now - p.landed_at < 0.2:
            off = -1                                        # little bounce on landing
        r0, c0 = int(round(p.y)) + off, int(round(p.x))
        for dr, dc, ch, col in p.cells:
            r, c = r0 + dr, c0 + dc
            if 0 <= r < self.R and 0 <= c < self.C:
                k = self.caps[r, c] if p.landed_at is not None else 0.0
                if k > 0.2:
                    col = mix(col, SNOW, min(0.85, k))
                grid.put(r, c, ch, col)

    def _draw_star(self, grid: Grid) -> None:
        if self.star_t is None:
            return
        t = self.now
        age = t - self.star_t
        if age < 0.12:
            art = ["*"]
        elif age < 0.28:
            art = STAR_SMALL
        else:
            art = STAR_BIG
        boost = 1.0 + 2.5 * max(0.0, 1 - age / 0.7)         # overshoot glow on the pop
        pulse = 1.0 + 0.25 * math.sin(t * 3.0)
        cy = self.star_center[0]
        r_start = int(round(cy - (len(art) - 1) / 2))
        for i, line in enumerate(art):
            c0 = self.cx - len(line) // 2
            for j, ch in enumerate(line):
                if ch == " ":
                    continue
                body = ch in "#*"
                color = STAR_CORE if body else GOLD
                grid.put(r_start + i, c0 + j, ch, color, (0.4 if body else 0.25) * pulse * boost)

        if art is STAR_BIG:
            # Rays sweeping around the upper half of the star.
            rays = [(180, "-"), (225, "\\"), (270, "|"), (315, "/"), (0, "-")]
            for k, (deg, ch) in enumerate(rays):
                b = 0.25 + 0.75 * (0.5 + 0.5 * math.sin(t * 2.5 - k * 0.9))
                a = math.radians(deg)
                for rad in (4.0, 5.0):
                    r = int(round(cy + math.sin(a) * rad))
                    c = int(round(self.cx + math.cos(a) * rad * 1.8))
                    grid.put(r, c, ch, scale(GOLD, b), 0.7 * b)


def _present_cells(w: int, h: int, style) -> list:
    """Cells (dr, dc, ch, color) for a wrapped box with a ribbon and a bow."""
    box, ribbon, pattern = style
    paper = scale(box, 0.7)
    k = (w - 4) // 2
    cells = []
    for dc, ch in enumerate(" " + "_" * k + "\\/" + "_" * k + " "):
        if ch != " ":
            cells.append((0, dc, ch, ribbon if ch in "\\/" else box))
    band = h // 2
    mid = (w // 2 - 1, w // 2)
    for dr in range(1, h):
        bottom = dr == h - 1
        for dc in range(w):
            if dc in (0, w - 1):
                ch, col = "|", box
            elif dc in mid:
                ch, col = "|", ribbon
            elif dr == band:
                ch, col = "=", ribbon
            elif bottom:
                ch, col = "_", box
            else:
                ch, col = (pattern if (dr + dc) % 2 == 0 else " "), paper
            cells.append((dr, dc, ch, col))
    return cells
