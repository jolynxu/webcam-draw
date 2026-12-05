"""A 3D Christmas fir drawn in ASCII over a smooth, per-pixel shaded body.

The tree is a cloud of surface samples on a natural fir: about twenty loose whorls of
drooping boughs (with smaller boughs between them), each a flat spray of needles that leaves
the trunk, arcs out and down and lifts a little at the tip, with side branchlets angled
forwards in a herringbone and ragged edges. Behind them a dim inner cone gives the gaps
between boughs shadowed depth. Then come a trunk and a wooden tub.

Each frame the samples are turned by the tree's spin, projected through the `Camera` and
z-buffered at a finer resolution than the character grid (`SX` x `SY` sub-cells a cell). That
fine raster gives:

- the **body**: every sub-cell shaded (lit from the upper left, with a cool moonlit rim,
  darker deep inside the crown and in screen-space crevices between boughs), with soft,
  anti-aliased edges. The scene upsamples it smoothly to pixels and paints it under the
  characters, so the tree has no blocks and its outline is ragged, not stair-stepped.
- the **characters**: each cell takes the sample in front of it, and draws thin strokes along
  the bough's axis and its branchlets as seen on screen, with short needle marks. They are
  densest where the light falls and sparse in the shade, so the body shows through there.

The lighting is worked out per frame in the world, so as the tree turns its branches move
through the light rather than carrying it round with them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from ascii_render import FIRST, N_GLYPHS
from camera import Camera


def _bgr(r, g, b):
    return np.array([b, g, r], np.float32)


# Deep, low-saturation fir greens, shadow to highlight.
GREENS = np.array([_bgr(2, 8, 7), _bgr(6, 19, 14), _bgr(13, 36, 23), _bgr(25, 59, 35),
                   _bgr(48, 90, 52), _bgr(98, 130, 80)], np.float32)
TEAL = _bgr(20, 62, 60)
OLIVE = _bgr(70, 92, 36)
MOONLIT = _bgr(110, 150, 205)
FROST = _bgr(170, 200, 190)
BARK = [_bgr(70, 40, 18), _bgr(112, 70, 34), _bgr(152, 100, 54)]
WOOD = [_bgr(110, 62, 28), _bgr(160, 100, 52), _bgr(200, 140, 80)]
METAL = _bgr(150, 158, 172)
SOIL = _bgr(70, 46, 30)

K_NEEDLE, K_BRANCH, K_VALLEY, K_HEM, K_TRUNK, K_TUB, K_RIM, K_SOIL, K_BAND = range(9)
FOLIAGE_KINDS = (K_NEEDLE, K_BRANCH, K_VALLEY, K_HEM)

SX, SY = 2, 3            # sub-cells per character cell (across, down) for the body raster


def _g(ch: str) -> int:
    return ord(ch) - FIRST


def line_glyphs(deg: np.ndarray, flat: str = "-") -> np.ndarray:
    """Vectorised: the ASCII stroke closest to a line at `deg` (screen, y down)."""
    d = np.mod(deg, 180.0)
    out = np.full(d.shape, _g("/"), np.intp)
    out[d < 112.5] = _g("|")
    out[d < 67.5] = _g("\\")
    out[(d < 22.5) | (d >= 157.5)] = _g(flat)
    return out


def _norm(v):
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)


def _hash(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).random(n).astype(np.float32)


def _rot_y(v: np.ndarray, a: float) -> np.ndarray:
    """Turn a vector about the vertical axis (the same sense as the tree's spin)."""
    c, s = math.cos(a), math.sin(a)
    return np.array([c * v[0] - s * v[2], v[1], s * v[0] + c * v[2]], np.float32)


def _ramp(idx: np.ndarray) -> np.ndarray:
    """The green ramp at fractional positions 0..5."""
    lo = np.floor(idx).astype(np.intp)
    hi = np.minimum(lo + 1, 5)
    return GREENS[lo] + (GREENS[hi] - GREENS[lo]) * (idx - lo)[:, None]


# Fixed in the world: the key light from the upper left and in front, and the moon's rim.
LIGHT = np.array([-0.5, 0.8, -0.55], np.float32) / np.linalg.norm([-0.5, 0.8, -0.55])
RIM = np.array([-0.85, 0.35, 0.4], np.float32) / np.linalg.norm([-0.85, 0.35, 0.4])


@dataclass
class Raster:
    """The tree as seen by the camera right now: one sample per covered cell, plus the
    body at sub-cell resolution over the cell box (r0, c0, nr, nc)."""
    mask: np.ndarray        # (R, C) bool
    zbuf: np.ndarray        # (R, C) depth of the front sample (inf where empty)
    rr: np.ndarray          # occupied cells...
    cc: np.ndarray
    wi: np.ndarray          # ...and the sample in front at each
    chars: np.ndarray       # (n,) glyph index (bold added)
    colors: np.ndarray      # (n, 3)
    hw: np.ndarray          # (R,) silhouette half-width per row, in columns (-1 = none)
    top_row: int
    bottom_row: int
    version: object
    box: tuple = (0, 0, 0, 0)          # (r0, c0, nr, nc) in cells
    body: np.ndarray | None = None     # (nr*SY, nc*SX, 3) premultiplied by alpha
    alpha: np.ndarray | None = None    # (nr*SY, nc*SX)
    sub_up: np.ndarray | None = None   # how much each sub-cell faces up (snow), 0..1
    sub_thr: np.ndarray | None = None  # snow threshold per sub-cell


class TreeModel:
    TIERS = 7                  # height bands of whorls (they lock in one by one as it forms)
    WHORLS = 20
    R_BASE = 0.54              # radius at the bottom, as a fraction of the foliage height
    SPACING = 0.19             # sample spacing on the boughs, world units

    def __init__(self, height: float = 30.0, seed: int = 7):
        rng = np.random.default_rng(seed)
        self.H = H = height
        self.y_bot = 12.0                    # lowest bough tips
        self.y_top = self.y_bot + H
        self.tub_r, self.tub_h = 4.9, 3.5
        self.RB = self.R_BASE * H

        boughs = self._plan_boughs(rng)
        parts = [self._foliage(boughs, rng), self._core(rng), self._trunk_and_tub(rng)]
        f = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        self.P, self.N, self.Ts, self.Tp, self.Tn = f["P"], f["N"], f["Ts"], f["Tp"], f["Tn"]
        self.kind, self.tier, self.s = f["kind"], f["tier"], f["s"]
        self.stroke, self.hash = f["stroke"], f["hash"]
        self.col, self.bg = f["col"], f["bg"]
        self.ao, self.bh = f["ao"], f["bh"]
        self.n = len(self.kind)
        self.up = self.N[:, 1].copy()
        # The crown's own normal (its cone, not the bough): shading with both rounds the
        # whole tree into one lit volume as well as modelling each spray.
        ph = np.arctan2(self.P[:, 2], self.P[:, 0])
        self.Nc = _norm(np.stack([np.cos(ph), np.full(self.n, 0.55), np.sin(ph)], 1)).astype(np.float32)
        # Snow settles first on the tops of the outer sprays, then creeps inwards.
        self.snow_thr = (0.06 + 0.5 * (1 - self.s) ** 0.7 + 0.25 * f["lat"] + 0.15 * _hash(self.n, seed + 9))
        self.snow_thr = np.where(np.isin(self.kind, (K_RIM, K_SOIL)), 0.3, self.snow_thr).astype(np.float32)
        self.foliage = np.isin(self.kind, FOLIAGE_KINDS)

        # Height bands, in the shape the scene expects: (top, lowest tip, radius at the top,
        # widest tip, boughs, 0), top band first.
        tiers = []
        for i in range(self.TIERS):
            sel = [b for b in boughs if b["band"] == i]
            yt = self.y_top - i / self.TIERS * H
            yh = min(b["y_tip"] for b in sel)
            rh = max(b["Rt"] for b in sel)
            tiers.append([yt, yh, float(self.envelope(yt)[0]), rh, len(sel), 0.0])
        self.tiers = tiers
        self.R_HEM = tuple(t[3] / H for t in tiers)

        # Build order: tub and trunk first, then the foliage from the bottom up.
        y = self.P[:, 1]
        j = _hash(self.n, seed + 3)
        hf = np.clip((y - self.y_bot) / H, 0, 1)
        delay = np.where(self.foliage, 0.10 + 0.55 * hf + 0.04 * j, 0.07 * np.clip(y / 6, 0, 1) + 0.02 * j)
        self.delay = (delay / delay.max()).astype(np.float32)        # scaled by the scene
        self.phi = np.arctan2(self.P[:, 2], self.P[:, 0]).astype(np.float32)
        self.rho = np.hypot(self.P[:, 0], self.P[:, 2]).astype(np.float32)

    # ------------------------------------------------------------ geometry

    def envelope(self, y):
        """Mean outer radius of the crown at height y (where the bough tips reach)."""
        y = np.atleast_1d(np.asarray(y, np.float64))
        u = (self.y_top - y) / self.H
        ok = (u >= 0) & (u <= 1)
        out = np.zeros_like(y)
        uu = u[ok]
        out[ok] = self.RB * uu ** 0.9 * (1 + 0.03 * np.sin(uu * 11.0))
        return out

    def _plan_boughs(self, rng) -> list[dict]:
        """Where every bough goes: loose whorls, top to bottom, plus smaller ones between."""
        H, out = self.H, []
        us = np.linspace(0.035, 1.0, self.WHORLS)
        us[1:-1] += rng.uniform(-0.012, 0.012, self.WHORLS - 2)

        def add(u, phi, scale):
            u = float(min(1.0, max(0.02, u)))
            y_tip = self.y_top - u * H
            Rt = max(0.45, float(self.envelope(y_tip)[0]) * scale)
            droop = 0.25 + 3.4 * u ** 1.3
            out.append({"u": u, "phi": phi, "y_tip": y_tip, "Rt": Rt, "droop": droop,
                        "W": float(np.clip(0.36 * Rt, 0.3, 3.1) * rng.uniform(0.85, 1.15)),
                        "band": min(self.TIERS - 1, int(u * self.TIERS)),
                        "hue": float(rng.random())})

        for k, u in enumerate(us):
            nb = int(round(3 + 5.5 * u ** 0.7)) + int(rng.integers(0, 2))
            phase = rng.uniform(0, 2 * math.pi)
            for b in range(nb):
                add(u, phase + 2 * math.pi * (b + rng.uniform(-0.22, 0.22)) / nb, rng.uniform(0.86, 1.08))
            if k + 1 < len(us):                              # smaller boughs filling in between
                for _ in range(int(rng.integers(1, 3 + int(2 * u)))):
                    add(u + (us[k + 1] - u) * rng.uniform(0.3, 0.7), rng.uniform(0, 2 * math.pi),
                        rng.uniform(0.55, 0.8))
        return out

    def _foliage(self, boughs: list[dict], rng):
        """Every bough as a drooping, arched spray of needles with a herringbone of branchlets."""
        sp = self.SPACING
        cols = {k: [] for k in ("P", "N", "Ts", "Tp", "Tn", "s", "lat", "tier", "q", "ao", "bh")}
        for b in boughs:
            phi, Rt, D, W, u = b["phi"], b["Rt"], b["droop"], b["W"], b["u"]
            r0 = 0.25 + 0.15 * u
            Lr = Rt - r0
            c1 = 0.18 * Lr * (1 - u) + 0.1                  # young boughs set off upwards
            curl = 0.45 * D * u                              # old ones lift their tips again
            c2 = c1 + D + curl
            y_a = b["y_tip"] + D
            arc = math.hypot(Lr, D + 0.5 * c1)
            ns = max(4, int(arc / sp) + 1)
            nt = max(3, int(2 * W / sp) + 1)
            s = (np.arange(ns)[:, None] + 0.5 + rng.uniform(-0.35, 0.35, (ns, nt))) / ns
            t = np.linspace(-1, 1, nt)[None, :] + rng.uniform(-0.4, 0.4, (ns, nt)) / nt
            s, t = s.ravel().clip(0.0, 1.0), t.ravel().clip(-1, 1)
            # Width along the spray: narrow at the trunk, widest past the middle, to a point.
            w = (s ** 0.45 * (1 - s) ** 0.35) / 0.62
            q = (s * arc - np.abs(t) * W * 0.9) / 0.55        # branchlet rows (herringbone)
            notch = 1 - 0.28 * np.mod(q, 1.0)                # ragged, toothed edges
            keep = (np.abs(t) <= w * notch) & (s > 0.04)
            s, t, q = s[keep], t[keep], q[keep]
            lat = t * W
            n = len(s)
            cp, sn = math.cos(phi), math.sin(phi)
            rho = r0 + Lr * s
            y = y_a + c1 * s - c2 * s ** 2 + curl * s ** 6
            arch = 0.32
            y = y - arch * lat ** 2 / W + rng.normal(0, 0.05, n)
            P = np.stack([rho * cp - lat * sn, y, rho * sn + lat * cp], 1)
            dy = c1 - 2 * c2 * s + 6 * curl * s ** 5
            T = _norm(np.stack([np.full(n, Lr * cp), dy, np.full(n, Lr * sn)], 1))
            B = np.tile([-sn, 0.0, cp], (n, 1))
            N = _norm(np.cross(B, T))
            N = _norm(N + B * (2 * arch * lat / W)[:, None] * np.abs(N[:, 1:2]))
            N[(N[:, 0] * cp + N[:, 2] * sn + N[:, 1]) < 0] *= -1
            side = np.sign(lat + 1e-6)[:, None]
            cols["P"].append(P)
            cols["N"].append(N)
            cols["Ts"].append(T)
            cols["Tp"].append(B)
            cols["Tn"].append(_norm(T * 0.75 + B * side * 0.66))
            cols["s"].append(s)
            cols["lat"].append(np.abs(t))
            cols["tier"].append(np.full(n, b["band"]))
            cols["q"].append(q)
            # Deep in the crown it's dark; the outer sprays catch the light.
            cols["ao"].append((0.28 + 0.72 * s ** 0.8) * (1 - 0.18 * t ** 2))
            cols["bh"].append(np.full(n, b["hue"]))
        P, N, Ts, Tp, Tn, s, lat, tier, q, ao, bh = (np.concatenate(cols[k]) for k in
                                                       ("P", "N", "Ts", "Tp", "Tn", "s", "lat", "tier", "q", "ao", "bh"))
        keep = N[:, 1] > -0.6                                 # undersides never show from above
        P, N, Ts, Tp, Tn, s, lat, tier, q, ao, bh = (a[keep] for a in (P, N, Ts, Tp, Tn, s, lat, tier, q, ao, bh))
        n = len(s)
        kind = np.full(n, K_NEEDLE, np.int8)
        kind[s > 0.88] = K_HEM
        kind[(lat < 0.09) & (s < 0.97)] = K_BRANCH           # the bough's own stem
        stroke = (np.mod(q, 1.0) < 0.34).astype(np.int8)     # on a branchlet
        z3 = np.zeros((n, 3), np.float32)
        return {"P": P.astype(np.float32), "N": N.astype(np.float32), "Ts": Ts.astype(np.float32),
                "Tp": Tp.astype(np.float32), "Tn": Tn.astype(np.float32), "kind": kind,
                "tier": tier.astype(np.int8), "s": s.astype(np.float32), "stroke": stroke,
                "hash": _hash(n, 11), "col": z3, "bg": z3.copy(), "lat": lat.astype(np.float32),
                "ao": ao.astype(np.float32), "bh": bh.astype(np.float32)}

    def _core(self, rng):
        """A dim inner cone, so the gaps between boughs look into shadow, not through."""
        P = []
        for y in np.arange(self.y_bot + 0.6, self.y_top - 1.5, 0.3):
            r = 0.5 * float(self.envelope(y)[0])
            if r < 0.3:
                continue
            n = max(8, int(2 * math.pi * r / 0.3))
            phi = (np.arange(n) + rng.random(n)) / n * 2 * math.pi
            P.append(np.stack([r * np.cos(phi), np.full(n, y), r * np.sin(phi)], 1))
        P = np.concatenate(P)
        n = len(P)
        phi = np.arctan2(P[:, 2], P[:, 0])
        out = np.stack([np.cos(phi), np.zeros(n), np.sin(phi)], 1)
        N = _norm(out + np.array([0.0, 0.6, 0.0]))
        Tp = np.stack([-np.sin(phi), np.zeros(n), np.cos(phi)], 1)
        u = (self.y_top - P[:, 1]) / self.H
        z3 = np.zeros((n, 3), np.float32)
        return {"P": P.astype(np.float32), "N": N.astype(np.float32), "Ts": _norm(out - [0, 1.5, 0]).astype(np.float32),
                "Tp": Tp.astype(np.float32), "Tn": Tp.astype(np.float32), "kind": np.full(n, K_VALLEY, np.int8),
                "tier": np.clip((u * self.TIERS).astype(int), 0, self.TIERS - 1).astype(np.int8),
                "s": np.full(n, 0.15, np.float32), "stroke": np.zeros(n, np.int8), "hash": _hash(n, 13),
                "col": z3, "bg": z3.copy(), "lat": np.zeros(n, np.float32),
                "ao": np.full(n, 0.32, np.float32), "bh": _hash(n, 17)}

    def _trunk_and_tub(self, rng):
        P, N, Ts, Tp, kind = [], [], [], [], []

        def ring(r, y, k, step=0.3, normal=None):
            n = max(12, int(2 * math.pi * r / step))
            phi = (np.arange(n) + 0.5 * rng.random(n)) / n * 2 * math.pi
            c, s = np.cos(phi), np.sin(phi)
            P.append(np.stack([r * c, np.full(n, y), r * s], 1))
            N.append(np.stack([c, np.zeros(n), s], 1) if normal is None else np.tile(normal, (n, 1)))
            Tp.append(np.stack([-s, np.zeros(n), c], 1))
            Ts.append(np.tile([0.0, -1.0, 0.0], (n, 1)))
            kind.append(np.full(n, k, np.int8))

        for y in np.arange(self.tub_h - 0.2, self.y_bot + 2.0, 0.3):      # trunk
            ring(1.4, y, K_TRUNK, step=0.22)
        for y in np.arange(0.05, self.tub_h, 0.24):                         # tub, slightly flared
            r = 4.4 + 0.5 * y / self.tub_h
            band = 0.5 < y < 0.95 or 2.45 < y < 2.9
            ring(r, y, K_BAND if band else K_TUB, step=0.22)
        for dr in (0.0, 0.25, 0.5):                                         # rim
            ring(self.tub_r + 0.05 - dr * 0.4, self.tub_h + 0.1, K_RIM, step=0.22,
                 normal=np.array([0.0, 1.0, 0.0]))
        for r in np.arange(0.3, self.tub_r - 0.35, 0.22):                   # soil
            ring(r, self.tub_h - 0.15, K_SOIL, step=0.24, normal=np.array([0.0, 1.0, 0.0]))
        P, N, Ts, Tp, kind = (np.concatenate(a) for a in (P, N, Ts, Tp, kind))
        n = len(kind)
        h = _hash(n, 21)
        phi = np.arctan2(P[:, 2], P[:, 0])
        slat = np.mod(phi * 26 / (2 * math.pi), 1.0) < 0.28
        col = np.zeros((n, 3), np.float32)          # unlit colours: _shade lights them
        bg = np.zeros((n, 3), np.float32)
        for k, fg, back in ((K_TRUNK, BARK[2], BARK[1] * 0.45), (K_TUB, WOOD[2], WOOD[1] * 0.5),
                            (K_BAND, METAL, METAL * 0.32), (K_RIM, WOOD[2] * 1.1, WOOD[2] * 0.45),
                            (K_SOIL, SOIL * 1.6, SOIL * 0.5)):
            sel = kind == k
            col[sel] = fg
            bg[sel] = back
        dark = (kind == K_TUB) & slat
        col[dark] = WOOD[0] * 1.2
        bg[dark] *= 0.8
        stroke = np.where(kind == K_TUB, slat, h < 0.5).astype(np.int8)
        return {"P": P.astype(np.float32), "N": N.astype(np.float32), "Ts": Ts.astype(np.float32),
                "Tp": Tp.astype(np.float32), "Tn": Ts.astype(np.float32), "kind": kind,
                "tier": np.full(n, -1, np.int8), "s": np.zeros(n, np.float32), "stroke": stroke,
                "hash": h, "col": col, "bg": bg, "lat": np.zeros(n, np.float32),
                "ao": np.ones(n, np.float32), "bh": np.zeros(n, np.float32)}

    # ------------------------------------------------------------ decorations

    def garland(self, phase: float, turns: float, spacing: float, u0=0.05, u1=0.97, out=0.45, sag=1.0):
        """A string draped round the tree from top to bottom, sagging between the points
        where it's hooked on. Returns (points (n, 3), u (n,) 0 at the top .. 1 at the bottom)."""
        uu = np.linspace(u0, u1, 20000)
        y = self.y_top - 1.5 - uu * (self.H - 2.2)
        a = phase + uu * turns * 2 * math.pi
        hook = np.abs(np.sin(a * 3)) ** 1.5             # 6 hooks a turn; it droops between them
        y = y - sag * (1 - hook) * np.minimum(1.0, uu * 5)
        r = self.envelope(y) + out
        pts = np.stack([r * np.cos(a), y, r * np.sin(a)], 1)
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        dist = np.concatenate([[0.0], np.cumsum(seg)])
        want = np.arange(0.0, dist[-1], spacing)
        idx = np.searchsorted(dist, want).clip(0, len(uu) - 1)
        return pts[idx].astype(np.float32), ((uu[idx] - u0) / (u1 - u0)).astype(np.float32)

    def surface_points(self, n: int, seed: int, min_gap: float, s_range=(0.3, 0.9)):
        """Spots out on the boughs (not deep in the crown) for ornaments and sparkles, spaced out."""
        rng = np.random.default_rng(seed)
        outer = self.rho >= 0.78 * self.envelope(self.P[:, 1])
        cand = np.nonzero((self.kind == K_NEEDLE) & (self.s > s_range[0]) & (self.s < s_range[1]) & outer)[0]
        rng.shuffle(cand)
        chosen: list[int] = []
        pts = np.empty((0, 3), np.float32)
        for i in cand:
            if len(chosen) >= n:
                break
            p = self.P[i]
            if len(pts) and np.min(np.sum((pts - p) ** 2, axis=1)) < min_gap * min_gap:
                continue
            chosen.append(int(i))
            pts = np.vstack([pts, p[None]])
        idx = np.array(chosen, np.intp)
        return self.P[idx] + self.N[idx] * 0.35, idx

    # ------------------------------------------------------------ raster

    def _shade(self, wi: np.ndarray, spin: float):
        """(glyph colours, body colours, luminance 0..1) of samples `wi`, lit by the fixed key
        light from the upper left and the cool moonlit rim, with the tree turned by `spin`."""
        Ll, Rl = _rot_y(LIGHT, -spin), _rot_y(RIM, -spin)          # the lights, in the tree's frame
        N = self.N[wi]
        d = np.clip(N @ Ll, -1, 1)
        fol = self.foliage[wi]
        n = len(wi)
        glyph = np.empty((n, 3), np.float32)
        body = np.empty((n, 3), np.float32)
        lum = np.empty(n, np.float32)
        nf = np.flatnonzero(~fol)                        # trunk and tub
        if len(nf):
            lit = 0.45 + 0.55 * np.clip(d[nf], 0, 1)
            glyph[nf] = self.col[wi[nf]] * lit[:, None]
            body[nf] = self.bg[wi[nf]] * lit[:, None]
            lum[nf] = lit
        f = np.flatnonzero(fol)
        if len(f):
            w = wi[f]
            dc = self.Nc[w] @ Ll
            diff = np.clip((0.4 * d[f] + 0.6 * dc + 0.05) / 0.78, 0, 1)
            # Needle texture: the branchlets catch the light, the gaps between them don't.
            tex = np.where(self.stroke[w] > 0, 0.4, -0.45) * (0.4 + 0.6 * diff) + (self.hash[w] - 0.5) * 0.9
            idx = np.clip((0.3 + 4.5 * diff ** 1.7) * self.ao[w] + tex, 0, 4.8)
            bh = self.bh[w]
            tint = np.where(bh[:, None] < 0.5, TEAL, OLIVE)
            tm = (np.abs(bh - 0.5) * 2)[:, None] * 0.12
            rim = (np.clip(N[f] @ Rl, 0, 1) ** 2)[:, None]
            b = _ramp(idx)
            b += (tint - b) * tm
            b += MOONLIT * (0.07 * rim)
            g = _ramp(np.clip(idx + 0.8, 0, 5))
            g += (tint - g) * tm
            g += MOONLIT * (0.16 * rim)
            k = self.kind[w]
            v = k == K_VALLEY
            b[v] *= 0.7
            g[v] *= 0.6
            hm = k == K_HEM                                  # frosty young tips
            g[hm] += (FROST - g[hm]) * (0.12 * (idx[hm] / 4.8))[:, None]
            glyph[f] = np.minimum(g, 255)
            body[f] = b
            lum[f] = idx / 4.8
        return glyph, body, lum

    def rasterize(self, cam: Camera, R: int, C: int, spin: float = 0.0) -> Raster:
        """Z-buffer the tree, turned by `spin` radians about its axis, into `SX` x `SY`
        sub-cells per character cell: the body comes from all of them, each cell's glyph from
        the nearest of its own."""
        yaw = cam._last[0] + spin                       # turning the tree = orbiting the camera
        pitch = cam.BASE_PITCH + cam._last[1]
        cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
        view = np.array([-cp * sy, sp, -cp * cy], np.float32)     # towards the camera, tree frame
        sub = np.flatnonzero(self.N @ view > -0.42)     # the far side can't win a cell anyway
        col, row, depth = cam.project(self.P[sub], yaw=yaw)
        Rs, Cs = R * SY, C * SX
        ci, ri = np.floor(col * SX).astype(np.intp), np.floor(row * SY).astype(np.intp)
        ok = (ci >= 0) & (ci < Cs) & (ri >= 0) & (ri < Rs)
        ids = np.flatnonzero(ok)
        flat = (ri[ids] * Cs + ci[ids]).astype(np.int64)
        d = depth[ids]
        dq = ((d - d.min()) * (1_000_000.0 / max(1e-6, float(np.ptp(d))))).astype(np.int64)
        BITS = 22
        big = np.iinfo(np.int64).max
        zk = np.full(Rs * Cs, big, np.int64)
        np.minimum.at(zk, flat, (dq << BITS) | ids)     # nearest sample in each sub-cell
        win = np.where(zk != big, zk & ((1 << BITS) - 1), -1).reshape(Rs, Cs)
        # Fill pinholes: an empty sub-cell between two covered ones takes its neighbour's sample.
        for axis in (1, 0, 1):
            m = win >= 0
            a = np.roll(win, 1, axis)
            b = np.roll(win, -1, axis)
            hole = ~m & (a >= 0) & (b >= 0)
            if axis == 1:
                hole[:, 0] = hole[:, -1] = False
            else:
                hole[0, :] = hole[-1, :] = False
            win[hole] = np.where(depth[a[hole]] < depth[b[hole]], a[hole], b[hole])
        m = win >= 0
        if not m.any():                                 # nothing of the tree in view
            e = np.zeros(0, np.intp)
            return Raster(np.zeros((R, C), bool), np.full((R, C), np.inf, np.float32), e, e, e, e,
                          np.zeros((0, 3), np.float32), np.full(R, -1, np.int32), 0, R - 1, cam.version)

        # The box of cells the tree covers (plus a margin for the soft edges).
        rows_any = np.flatnonzero(m.any(1))
        cols_any = np.flatnonzero(m.any(0))
        r0 = max(0, rows_any[0] // SY - 1)
        r1 = min(R, rows_any[-1] // SY + 2)
        c0 = max(0, cols_any[0] // SX - 1)
        c1 = min(C, cols_any[-1] // SX + 2)
        nr, nc = r1 - r0, c1 - c0
        win = win[r0 * SY:r1 * SY, c0 * SX:c1 * SX]
        m = m[r0 * SY:r1 * SY, c0 * SX:c1 * SX]
        sr, sc = np.nonzero(m)
        sw = win[sr, sc]                                # winners, indexing `sub`
        swi = sub[sw]                                   # ...and as sample ids
        D = np.full(m.shape, np.inf, np.float32)
        D[sr, sc] = depth[sw]

        # ---- the body, at sub-cell resolution
        _, sbody, _ = self._shade(swi, spin)
        body = np.zeros(m.shape + (3,), np.float32)
        body[sr, sc] = sbody
        mf = m.astype(np.float32)
        # Screen-space occlusion: whatever sits behind its neighbourhood is in a crevice
        # between boughs (or under the whorl above) and gets less light.
        Dz = np.where(m, D, 0).astype(np.float32)
        wsum = cv2.GaussianBlur(mf, (0, 0), 5.0) + 1e-4
        near = cv2.GaussianBlur(Dz, (0, 0), 5.0) / wsum
        wsum2 = cv2.GaussianBlur(mf, (0, 0), 1.6) + 1e-4
        near2 = cv2.GaussianBlur(Dz, (0, 0), 1.6) / wsum2
        occ = np.clip(1.0 - 0.24 * (Dz - near) - 0.32 * (Dz - near2), 0.22, 1.15)
        body *= occ[..., None]
        # Soft, anti-aliased edges: blur colour and coverage together (premultiplied).
        alpha = cv2.GaussianBlur(mf, (0, 0), 0.45)
        body = cv2.GaussianBlur(body, (0, 0), 0.45)
        sub_up = np.zeros(m.shape, np.float32)
        snow_ok = self.foliage[swi] | np.isin(self.kind[swi], (K_RIM, K_SOIL))
        sub_up[sr, sc] = np.where(snow_ok, np.clip(self.up[swi], 0, 1), 0)
        sub_thr = np.ones(m.shape, np.float32)
        sub_thr[sr, sc] = self.snow_thr[swi]

        # ---- the cells: each takes the nearest of its sub-cells
        Dc = D.reshape(nr, SY, nc, SX).transpose(0, 2, 1, 3).reshape(nr, nc, SY * SX)
        Wc = win.reshape(nr, SY, nc, SX).transpose(0, 2, 1, 3).reshape(nr, nc, SY * SX)
        cover = np.isfinite(Dc).sum(2)
        pick = np.argmin(Dc, axis=2)
        cmask = cover > 0
        rr_l, cc_l = np.nonzero(cmask)
        wl = Wc[rr_l, cc_l, pick[rr_l, cc_l]]
        rr, cc = rr_l + r0, cc_l + c0
        wi = sub[wl]
        mask = np.zeros((R, C), bool)
        mask[rr, cc] = True
        zbuf = np.full((R, C), np.inf, np.float32)
        zbuf[rr, cc] = depth[wl]
        solid = cover[rr_l, cc_l] >= (SX * SY) // 2   # enough of the cell is tree for a glyph

        # ---- glyphs
        kind = self.kind[wi]
        h = self.hash[wi]
        s = self.s[wi]
        colors, _, lum = self._shade(wi, spin)
        pc, pr = col[wl], row[wl]

        def angle(T):
            c1_, r1_, _ = cam.project(self.P[wi] + T[wi] * 0.6, yaw=yaw)
            return np.degrees(np.arctan2((r1_ - pr) * 14.0, (c1_ - pc) * 8.0))

        chars = np.full(len(wi), _g(" "), np.intp)
        bold = np.zeros(len(wi), bool)
        a_s, a_n, a_p = angle(self.Ts), angle(self.Tn), angle(self.Tp)
        code = self.stroke[wi]
        down = np.abs(np.mod(a_s, 360.0) - 90.0) < 30       # pointing down the screen

        sel = kind == K_BRANCH                               # the bough's stem, where lit
        show = sel & (lum > 0.3) & (h < 0.9)
        g = line_glyphs(a_s[show], "-")
        chars[show] = np.where(g == _g("|"), _g("!"), g)
        bold[show & (lum > 0.72)] = True
        sel = (kind == K_NEEDLE) | (kind == K_HEM)
        br = sel & (code == 1) & (h < 0.05 + 0.6 * lum ** 2)  # branchlets: densest in the light
        g = line_glyphs(a_n[br], "-")
        chars[br] = np.where(g == _g("|"), np.where(h[br] < 0.5, _g("'"), _g("!")), g)   # end-on: short
        nd = sel & (code == 0) & (h < 0.04 + 0.22 * lum)     # loose needles between them
        chars[nd] = np.select([h[nd] < 0.04 + 0.2 * lum[nd], h[nd] < 0.06 + 0.3 * lum[nd]],
                              [_g("'"), _g("`")], _g(","))
        tip = (kind == K_HEM) & (s > 0.95)                   # the very tips
        chars[tip & down] = _g(",")
        tl = tip & ~down & (lum > 0.25)
        chars[tl] = line_glyphs(a_s[tl], "-")
        sel = kind == K_VALLEY
        chars[sel] = np.where(h[sel] < 0.05, _g("."), _g(" "))
        sel = kind == K_TRUNK
        chars[sel] = np.where(h[sel] < 0.5, _g("|"), _g(":"))
        sel = kind == K_TUB
        st = self.stroke[wi][sel] > 0
        chars[sel] = np.where(st, _g("|"), _g(":"))
        bold[sel] = st
        sel = (kind == K_BAND) | (kind == K_RIM)
        chars[sel], bold[sel] = line_glyphs(a_p[sel], "="), True
        sel = kind == K_SOIL
        chars[sel] = np.select([h[sel] < 0.3, h[sel] < 0.55], [_g("."), _g(",")], _g(":"))
        chars[~solid & self.foliage[wi]] = _g(" ")          # wisps at the edge: body only

        hw = np.full(R, -1, np.int32)
        dist = np.abs(cc + 0.5 - cam.ct)
        np.maximum.at(hw, rr, np.ceil(dist).astype(np.int32))
        rows_on = np.nonzero(hw >= 0)[0]
        return Raster(mask, zbuf, rr, cc, wi, chars + bold * N_GLYPHS, colors, hw,
                      int(rows_on.min()) if len(rows_on) else 0,
                      int(rows_on.max()) if len(rows_on) else R - 1, cam.version,
                      (r0, c0, nr, nc), body, alpha, sub_up, sub_thr)


def visible(r: Raster, col: np.ndarray, row: np.ndarray, depth: np.ndarray, tol: float = 0.8):
    """Which projected points are in front of (or outside) the tree."""
    R, C = r.mask.shape
    ci, ri = np.floor(col).astype(np.intp), np.floor(row).astype(np.intp)
    inside = (ci >= 0) & (ci < C) & (ri >= 0) & (ri < R)
    out = np.zeros(len(col), bool)
    out[inside] = depth[inside] <= r.zbuf[ri[inside], ci[inside]] + tol
    return out, ri, ci, inside
