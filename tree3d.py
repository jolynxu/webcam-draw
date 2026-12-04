"""A 3D Christmas fir drawn in ASCII.

The tree is a cloud of surface samples: seven overlapping conical skirts of branches with
scalloped, drooping hems, a trunk and a wooden tub, all the way round. Each frame the
samples are turned by the tree's spin, projected through the `Camera` and z-buffered into
the character grid (only when the camera or the tree has actually moved; otherwise the
last raster is reused). Each visible cell takes its glyph from the sample in front:

- rows of branch tips run round each tier parallel to its hem, arching up between the
  branches: strokes following the row on screen, with v's where the tips droop,
- between the rows there are sparse needles, and the valleys between branches are dark,
- each hem is drawn along its scalloped curve,
- the silhouette gets outline strokes.

The cell's background colour is the shaded surface (lit from the upper left, darker in the
valleys and under each tier), so the tree reads as a solid, layered fir. The lighting is
worked out per frame in the world, so as the tree turns its branches move through the
light rather than carrying it round with them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ascii_render import FIRST, N_GLYPHS
from camera import Camera


def _bgr(r, g, b):
    return np.array([b, g, r], np.float32)


GREENS = np.array([_bgr(10, 54, 42), _bgr(18, 84, 48), _bgr(30, 120, 56), _bgr(46, 156, 62),
                   _bgr(80, 192, 72), _bgr(164, 228, 104)], np.float32)
TEAL = _bgr(30, 120, 110)
OLIVE = _bgr(120, 160, 40)
MOONLIT = _bgr(150, 200, 255)
BARK = [_bgr(70, 40, 18), _bgr(112, 70, 34), _bgr(152, 100, 54)]
WOOD = [_bgr(110, 62, 28), _bgr(160, 100, 52), _bgr(200, 140, 80)]
METAL = _bgr(150, 158, 172)
SOIL = _bgr(70, 46, 30)

K_NEEDLE, K_BRANCH, K_VALLEY, K_HEM, K_TRUNK, K_TUB, K_RIM, K_SOIL, K_BAND = range(9)
FOLIAGE_KINDS = (K_NEEDLE, K_BRANCH, K_VALLEY, K_HEM)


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
    """The tree as seen by the camera right now: one sample per covered cell."""
    mask: np.ndarray        # (R, C) bool
    zbuf: np.ndarray        # (R, C) depth of the front sample (inf where empty)
    rr: np.ndarray          # occupied cells...
    cc: np.ndarray
    wi: np.ndarray          # ...and the sample in front at each
    chars: np.ndarray       # (n,) glyph index (bold added)
    colors: np.ndarray      # (n, 3)
    bg: np.ndarray          # (n, 3)
    edge: np.ndarray        # (n,) on the silhouette
    hw: np.ndarray          # (R,) silhouette half-width per row, in columns (-1 = none)
    top_row: int
    bottom_row: int
    version: int


class TreeModel:
    TIERS = 7
    # (top, hem) heights as fractions from the top of the foliage, hem radius as a fraction
    # of the foliage height, branches per tier
    FRAC_TOP = (0.00, 0.11, 0.24, 0.38, 0.52, 0.66, 0.80)
    FRAC_HEM = (0.17, 0.31, 0.45, 0.59, 0.73, 0.87, 1.00)
    R_HEM = (0.13, 0.21, 0.28, 0.35, 0.42, 0.48, 0.54)
    BRANCHES = (7, 9, 11, 12, 14, 15, 17)
    FLARE = 1.35               # skirt profile: >1 flares out towards the hem

    def __init__(self, height: float = 30.0, seed: int = 7):
        rng = np.random.default_rng(seed)
        self.H = H = height
        self.y_bot = 12.0                    # foliage hem height at the bottom
        self.y_top = self.y_bot + H
        self.tub_r, self.tub_h = 4.9, 3.5
        tiers = []
        for i in range(self.TIERS):
            yt = self.y_top - self.FRAC_TOP[i] * H
            yh = self.y_top - self.FRAC_HEM[i] * H
            rh = self.R_HEM[i] * H
            tiers.append([yt, yh, 0.0, rh, self.BRANCHES[i], float(rng.uniform(0, 2 * math.pi))])
        for i in range(1, self.TIERS):      # each tier's top tucks in under the one above
            yt, yh_a, rt_a, rh_a = tiers[i][0], tiers[i - 1][1], tiers[i - 1][2], tiers[i - 1][3]
            ya = tiers[i - 1][0]
            s = (ya - yt) / max(1e-3, ya - yh_a)
            tiers[i][2] = 0.35 * (rt_a + (rh_a - rt_a) * s ** self.FLARE)
        self.tiers = tiers

        parts = [self._foliage(rng), self._trunk_and_tub(rng)]
        f = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        self.P, self.N, self.Ts, self.Tp, self.Tn = f["P"], f["N"], f["Ts"], f["Tp"], f["Tn"]
        self.kind, self.tier, self.s = f["kind"], f["tier"], f["s"]
        self.stroke, self.hash = f["stroke"], f["hash"]
        self.col, self.bg = f["col"], f["bg"]
        self.ao, self.bh = f["ao"], f["bh"]
        self.n = len(self.kind)
        self.up = self.N[:, 1].copy()
        # Snow settles first on the outer ends of the branches, then creeps inwards.
        lobe = f["lobe"]
        self.snow_thr = (0.06 + 0.55 * (1 - lobe) ** 0.7 + 0.35 * (1 - self.s) + 0.15 * _hash(self.n, seed + 9))
        self.snow_thr = np.where(np.isin(self.kind, (K_RIM, K_SOIL)), 0.3, self.snow_thr).astype(np.float32)
        self.foliage = np.isin(self.kind, FOLIAGE_KINDS)
        # Build order: tub and trunk first, then the foliage from the bottom up.
        y = self.P[:, 1]
        j = _hash(self.n, seed + 3)
        hf = np.clip((y - self.y_bot) / H, 0, 1)
        delay = np.where(self.foliage, 0.10 + 0.55 * hf + 0.04 * j, 0.07 * np.clip(y / 6, 0, 1) + 0.02 * j)
        self.delay = (delay / delay.max()).astype(np.float32)        # scaled by the scene
        self.phi = np.arctan2(self.P[:, 2], self.P[:, 0]).astype(np.float32)
        self.rho = np.hypot(self.P[:, 0], self.P[:, 2]).astype(np.float32)

    # ------------------------------------------------------------ geometry

    def _surface(self, phi, s, tier):
        T = np.asarray(self.tiers, np.float64)[tier]
        yt, yh, rt, rh, nb, off = (T[:, k] for k in range(6))
        w = np.abs(np.cos(nb * (phi - off) / 2))
        lobe = w ** 0.6
        rho = (rt + (rh - rt) * s ** self.FLARE) * (1 + 0.2 * s ** 2 * (lobe - 0.55))
        y = yt - (yt - yh) * s + 0.8 * s ** 3 * (1 - lobe) - 1.0 * s ** 4 * lobe
        return np.stack([rho * np.cos(phi), y, rho * np.sin(phi)], 1), lobe

    def envelope(self, y):
        """Mean outer radius of the foliage at height y (no branch lobes)."""
        y = np.atleast_1d(np.asarray(y, np.float64))
        out = np.zeros_like(y)
        for yt, yh, rt, rh, _nb, _off in self.tiers:
            s = (yt - y) / max(1e-3, yt - yh)
            ok = (s >= 0) & (s <= 1)
            out[ok] = np.maximum(out[ok], rt + (rh - rt) * s[ok] ** self.FLARE)
        return out

    def _foliage(self, rng):
        PHI, S, TI = [], [], []
        for i, (yt, yh, rt, rh, _nb, _off) in enumerate(self.tiers):
            slant = math.hypot(rh - rt, yt - yh)
            ns = int(slant / 0.36) + 2
            for j in range(ns):
                s = min(1.0, (j + 0.5 * rng.random()) / (ns - 1))
                rho = max(0.3, rt + (rh - rt) * s ** self.FLARE)
                nphi = max(10, int(2 * math.pi * rho / 0.34))
                PHI.append((np.arange(nphi) + 0.6 * rng.random(nphi)) / nphi * 2 * math.pi)
                S.append(np.full(nphi, s))
                TI.append(np.full(nphi, i))
        phi, s, tier = np.concatenate(PHI), np.concatenate(S), np.concatenate(TI)
        P, lobe = self._surface(phi, s, tier)
        e = 1e-3
        Ts = self._surface(phi, np.minimum(s + e, 1.0), tier)[0] - self._surface(phi, np.maximum(s - e, 0), tier)[0]
        Tp = self._surface(phi + e, s, tier)[0] - self._surface(phi - e, s, tier)[0]
        Ts, Tp = _norm(Ts), _norm(Tp)
        N = _norm(np.cross(Tp, Ts))
        out = N[:, 0] * np.cos(phi) + N[:, 2] * np.sin(phi) + N[:, 1]
        N[out < 0] *= -1
        # Downward-facing undersides never show from above: drop them. The rest goes all
        # the way round, since the tree turns (the far side is culled per frame).
        keep = N[:, 1] > -0.6
        P, N, Ts, Tp, phi, s, tier, lobe = (a[keep] for a in (P, N, Ts, Tp, phi, s, tier, lobe))
        n = len(s)

        T = np.asarray(self.tiers)[tier]
        nb, off = T[:, 4], T[:, 5]
        u = (phi - off) * nb / (2 * math.pi)
        a = 2 * (u - np.round(u))                       # -1..1 across a branch, 0 on its midline
        side = np.sign(a)
        h = _hash(n, 11)
        slant = np.hypot(T[:, 3] - T[:, 2], T[:, 0] - T[:, 1])
        rho = np.hypot(P[:, 0], P[:, 2])
        # Rows of drooping branch tips: scalloped contour lines running round each tier,
        # parallel to its hem (arching up between branches), a couple of units apart.
        q = s * slant + 1.0 * np.abs(a) ** 1.5 + 0.9 * tier
        band = (np.mod(q / 2.3, 1.0) < 0.36) & (s > 0.3)
        k = 1.5 * np.sqrt(np.abs(a)) * nb / (math.pi * np.maximum(rho, 0.5))
        Tn = _norm(Tp - (side * k)[:, None] * Ts)       # along the contour

        kind = np.full(n, K_NEEDLE, np.int8)
        kind[np.abs(a) > 0.8] = K_VALLEY
        kind[s > 0.91] = K_HEM
        band &= kind != K_VALLEY
        stroke = np.where(band, np.where(np.abs(a) < 0.16, 2, 1), 0)
        stroke = np.where(kind == K_HEM, np.where(np.abs(a) < 0.17, 2, 1), stroke).astype(np.int8)

        # Shading (see _shade, done per frame since the tree turns under a fixed light):
        # ambient occlusion in the valleys and in the band right under each tier above.
        ao = 0.70 + 0.30 * lobe
        for i in range(1, self.TIERS):
            yh_a, rh_a = self.tiers[i - 1][1], self.tiers[i - 1][3]
            sel = (tier == i)
            below = yh_a - P[:, 1]
            rho = np.hypot(P[:, 0], P[:, 2])
            under = sel & (below > -0.6) & (below < 4.5) & (rho < rh_a * 1.04)
            ao[under] *= 0.18 + 0.82 * np.clip(below[under] / 4.5, 0, 1) ** 0.7
        ao *= 0.85 + 0.15 * s
        # Each branch is a slightly different green, from blue-ish to yellow-ish.
        bh = np.mod(np.round(u) * 0.6180339 + tier * 0.37, 1.0)
        z3 = np.zeros((n, 3), np.float32)
        return {"P": P.astype(np.float32), "N": N.astype(np.float32), "Ts": Ts.astype(np.float32),
                "Tp": Tp.astype(np.float32), "Tn": Tn.astype(np.float32), "kind": kind,
                "tier": tier.astype(np.int8), "s": s.astype(np.float32), "stroke": stroke,
                "hash": h, "col": z3, "bg": z3.copy(), "lobe": lobe.astype(np.float32),
                "ao": ao.astype(np.float32), "bh": bh.astype(np.float32)}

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

        for y in np.arange(self.tub_h - 0.2, self.y_bot + 2.0, 0.4):      # trunk
            ring(1.4, y, K_TRUNK)
        for y in np.arange(0.05, self.tub_h, 0.36):                         # tub, slightly flared
            r = 4.4 + 0.5 * y / self.tub_h
            band = 0.5 < y < 0.95 or 2.45 < y < 2.9
            ring(r, y, K_BAND if band else K_TUB)
        for dr in (0.0, 0.25, 0.5):                                         # rim
            ring(self.tub_r + 0.05 - dr * 0.4, self.tub_h + 0.1, K_RIM, normal=np.array([0.0, 1.0, 0.0]))
        for r in np.arange(0.3, self.tub_r - 0.35, 0.3):                    # soil
            ring(r, self.tub_h - 0.15, K_SOIL, step=0.32, normal=np.array([0.0, 1.0, 0.0]))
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
        stroke = np.where(kind == K_TUB, slat, h < 0.5).astype(np.int8)
        return {"P": P.astype(np.float32), "N": N.astype(np.float32), "Ts": Ts.astype(np.float32),
                "Tp": Tp.astype(np.float32), "Tn": Ts.astype(np.float32), "kind": kind,
                "tier": np.full(n, -1, np.int8), "s": np.zeros(n, np.float32), "stroke": stroke,
                "hash": h, "col": col, "bg": bg, "lobe": np.zeros(n, np.float32),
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
        """Spots on the branches (not in the valleys) for ornaments and sparkles, spaced out."""
        rng = np.random.default_rng(seed)
        cand = np.nonzero((self.kind == K_NEEDLE) & (self.s > s_range[0]) & (self.s < s_range[1]))[0]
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
        """Glyph and background colours of samples `wi`, lit by the fixed key light from the
        upper left and the cool moonlit rim, with the tree turned by `spin`."""
        Ll, Rl = _rot_y(LIGHT, -spin), _rot_y(RIM, -spin)          # the lights, in the tree's frame
        N = self.N[wi]
        d = np.clip(N @ Ll, -1, 1)
        fol = self.foliage[wi]
        colors = np.empty((len(wi), 3), np.float32)
        bg = np.empty((len(wi), 3), np.float32)
        nf = np.flatnonzero(~fol)                        # trunk and tub
        if len(nf):
            lit = (0.45 + 0.55 * np.clip(d[nf], 0, 1))[:, None]
            colors[nf] = self.col[wi[nf]] * lit
            bg[nf] = self.bg[wi[nf]] * lit
        f = np.flatnonzero(fol)
        if len(f):
            w = wi[f]
            idx = np.clip((0.4 + 4.6 * (0.5 + 0.5 * d[f])) * self.ao[w] + (self.hash[w] - 0.5) * 0.4, 0, 5)
            bh = self.bh[w]
            tint = np.where(bh[:, None] < 0.5, TEAL, OLIVE)
            tm = (np.abs(bh - 0.5) * 2)[:, None]
            shade = _ramp(idx)
            shade += (tint - shade) * (0.18 * tm)
            glyph = _ramp(np.clip(idx + 0.9, 0, 5))
            glyph += (tint - glyph) * (0.14 * tm)
            glyph += MOONLIT * (0.22 * np.clip(N[f] @ Rl, 0, 1) ** 2)[:, None]
            c = np.minimum(glyph * 1.06, 255)
            b = shade * 0.34
            k = self.kind[w]
            v = k == K_VALLEY
            b[v] *= 0.72
            c[v] *= 0.7
            hm = k == K_HEM
            c[hm] = np.minimum(c[hm] * 1.3 + 12, 255)
            b[hm] *= 1.1
            colors[f] = c
            bg[f] = b
        return colors, bg

    def rasterize(self, cam: Camera, R: int, C: int, spin: float = 0.0) -> Raster:
        """Z-buffer the tree, turned by `spin` radians about its axis, into the grid."""
        yaw = cam._last[0] + spin                       # turning the tree = orbiting the camera
        pitch = cam.BASE_PITCH + cam._last[1]
        cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
        view = np.array([-cp * sy, sp, -cp * cy], np.float32)     # towards the camera, tree frame
        sub = np.flatnonzero(self.N @ view > -0.42)     # the far side can't win a cell anyway
        col, row, depth = cam.project(self.P[sub], yaw=yaw)
        ci, ri = np.floor(col).astype(np.intp), np.floor(row).astype(np.intp)
        ok = (ci >= 0) & (ci < C) & (ri >= 0) & (ri < R)
        ids = np.nonzero(ok)[0]
        flat = (ri[ids] * C + ci[ids]).astype(np.int64)
        d = depth[ids]
        dq = ((d - d.min()) * (60000.0 / max(1e-6, float(np.ptp(d))))).astype(np.int64)
        order = np.argsort(flat * 65536 + dq)          # by cell, nearest first within each
        sf = flat[order]
        first = np.concatenate([[0], np.flatnonzero(sf[1:] != sf[:-1]) + 1])
        win_flat = np.full(R * C, -1, np.intp)
        win_flat[sf[first]] = ids[order[first]]
        win = win_flat.reshape(R, C)
        # Fill pinholes: an empty cell between two covered ones takes its neighbour's sample.
        m = win >= 0
        for axis in (1, 0):
            a = np.roll(win, 1, axis)
            b = np.roll(win, -1, axis)
            hole = ~m & (a >= 0) & (b >= 0)
            if axis == 1:
                hole[:, 0] = hole[:, -1] = False
            else:
                hole[0, :] = hole[-1, :] = False
            win[hole] = np.where(depth[a[hole]] < depth[b[hole]], a[hole], b[hole])
            m = win >= 0
        zbuf = np.full((R, C), np.inf, np.float32)
        rr, cc = np.nonzero(m)
        wl = win[rr, cc]                                # winners, indexing `sub`
        zbuf[rr, cc] = depth[wl]
        wi = sub[wl]                                    # ...and as sample ids

        # Silhouette: cells with an empty 4-neighbour.
        pad = np.pad(m, 1)
        inner = pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
        edge = ~inner[rr, cc]

        kind = self.kind[wi]
        stroke = self.stroke[wi] > 0
        h = self.hash[wi]

        def angle(T):
            c1, r1, _ = cam.project(self.P[wi] + T[wi] * 0.6, yaw=yaw)
            return np.degrees(np.arctan2((r1 - row[wl]) * 14.0, (c1 - col[wl]) * 8.0))

        chars = np.full(len(wi), _g(" "), np.intp)
        bold = np.zeros(len(wi), bool)
        a_s, a_n, a_p = angle(self.Ts), angle(self.Tn), angle(self.Tp)

        code = self.stroke[wi]
        fol = np.isin(kind, (K_NEEDLE, K_VALLEY, K_HEM))
        vertical = np.abs(np.mod(a_s, 180.0) - 90.0) < 35
        sel = fol & (code == 2)                          # branch tips drooping towards us
        chars[sel] = np.where(vertical[sel], _g("v"), line_glyphs(a_s[sel]))
        sel = (kind == K_HEM) & (code == 1)
        chars[sel] = line_glyphs(a_p[sel], "_")
        sel = (kind != K_HEM) & fol & (code == 1)
        chars[sel] = line_glyphs(a_n[sel], "_")
        bold[fol & (code > 0)] = True
        sel = (kind == K_NEEDLE) & (code == 0)
        chars[sel] = np.select([h[sel] < 0.16, h[sel] < 0.24], [_g("'"), _g(".")], _g(" "))
        sel = kind == K_VALLEY
        chars[sel] = np.where(h[sel] < 0.14, _g(":"), _g(" "))
        sel = kind == K_TRUNK
        chars[sel] = np.where(h[sel] < 0.5, _g("|"), _g(":"))
        sel = kind == K_TUB
        chars[sel] = np.where(stroke[sel], _g("|"), _g(":"))
        bold[sel] = stroke[sel]
        sel = (kind == K_BAND) | (kind == K_RIM)
        chars[sel], bold[sel] = line_glyphs(a_p[sel], "="), True
        sel = kind == K_SOIL
        chars[sel] = np.select([h[sel] < 0.3, h[sel] < 0.55], [_g("."), _g(",")], _g(":"))

        colors, bg = self._shade(wi, spin)
        # Outline the foliage's silhouette with strokes following its edge.
        out = edge & np.isin(kind, (K_NEEDLE, K_VALLEY, K_BRANCH))
        if out.any():
            mf = m.astype(np.float32)
            gy = np.zeros_like(mf)
            gx = np.zeros_like(mf)
            gy[1:-1] = (mf[2:] - mf[:-2]) / 2
            gx[:, 1:-1] = (mf[:, 2:] - mf[:, :-2]) / 2
            ang = np.degrees(np.arctan2(gy[rr[out], cc[out]] / 14.0, gx[rr[out], cc[out]] / 8.0)) + 90
            chars[out] = line_glyphs(ang, "_")
            bold[out] = True
            colors[out] = np.minimum(colors[out] * 1.2 + 10, 255)
            bg[out] *= 0.6

        hw = np.full(R, -1, np.int32)
        ct = cam.ct
        dist = np.abs(cc + 0.5 - ct)
        np.maximum.at(hw, rr, np.ceil(dist).astype(np.int32))
        rows_on = np.nonzero(hw >= 0)[0]
        return Raster(m, zbuf, rr, cc, wi, chars + bold * N_GLYPHS, colors, bg, edge, hw,
                      int(rows_on.min()) if len(rows_on) else 0,
                      int(rows_on.max()) if len(rows_on) else R - 1, cam.version)


def visible(r: Raster, col: np.ndarray, row: np.ndarray, depth: np.ndarray, tol: float = 0.8):
    """Which projected points are in front of (or outside) the tree."""
    R, C = r.mask.shape
    ci, ri = np.floor(col).astype(np.intp), np.floor(row).astype(np.intp)
    inside = (ci >= 0) & (ci < C) & (ri >= 0) & (ri < R)
    out = np.zeros(len(col), bool)
    out[inside] = depth[inside] <= r.zbuf[ri[inside], ci[inside]] + tol
    return out, ri, ci, inside
