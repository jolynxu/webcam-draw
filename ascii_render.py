"""Character-grid rendering: glyph atlas, free-moving glyph sprites, glow and tree sway,
on a black background."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

FIRST, LAST = 32, 126          # printable ASCII range held in the atlas
N_GLYPHS = LAST - FIRST + 1

# (path, regular face index, bold path, bold face index)
FONT_CANDIDATES = [
    ("/System/Library/Fonts/Menlo.ttc", 0, "/System/Library/Fonts/Menlo.ttc", 1),
    ("/System/Library/Fonts/SF-Mono-Regular.otf", 0, "/System/Library/Fonts/SF-Mono-Bold.otf", 0),
    ("/System/Library/Fonts/Monaco.ttf", 0, None, 0),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 0,
     "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 0),
    ("/usr/share/fonts/TTF/DejaVuSansMono.ttf", 0, "/usr/share/fonts/TTF/DejaVuSansMono-Bold.ttf", 0),
    ("C:/Windows/Fonts/consola.ttf", 0, "C:/Windows/Fonts/consolab.ttf", 0),
]


class Grid:
    """A rows x cols layer of coloured characters, plus glow, bold and background layers.
    A cell's background colour fills the whole cell behind its glyph (like a terminal's
    background colour), which is how solid shapes are drawn."""

    def __init__(self, rows: int, cols: int):
        self.rows, self.cols = rows, cols
        self.chars = np.zeros((rows, cols), np.uint8)          # glyph index (0 = space)
        self.colors = np.zeros((rows, cols, 3), np.float32)    # BGR 0..255
        self.glow = np.zeros((rows, cols, 3), np.float32)      # BGR glow amount
        self.bg = np.zeros((rows, cols, 3), np.float32)        # BGR cell background
        self.bold = np.zeros((rows, cols), bool)
        self.occupied = np.zeros((rows, cols), bool)
        self.bgmask = np.zeros((rows, cols), bool)            # cells with their own background
        self.has_bg = False

    def clear(self) -> None:
        self.chars.fill(0)
        self.colors.fill(0)
        self.glow.fill(0)
        if self.has_bg:
            self.bg.fill(0)
            self.bgmask.fill(False)
            self.has_bg = False
        self.bold.fill(False)
        self.occupied.fill(False)

    def put(self, r: int, c: int, ch: str, color, glow: float = 0.0, bold: bool = False,
            bg=None) -> None:
        if 0 <= r < self.rows and 0 <= c < self.cols:
            self.chars[r, c] = ord(ch) - FIRST
            self.colors[r, c] = color
            self.occupied[r, c] = True
            self.bold[r, c] = bold
            if glow > 0:
                self.glow[r, c] = (color[0] * glow, color[1] * glow, color[2] * glow)
            if bg is not None:               # otherwise the glyph sits on what's there
                self.bg[r, c] = bg
                self.bgmask[r, c] = True
                self.has_bg = True

    def text(self, r: int, c: int, s: str, color, glow: float = 0.0,
             opaque_spaces: bool = False, bold: bool = False, bg=None) -> None:
        for i, ch in enumerate(s):
            if ch != " " or opaque_spaces:
                self.put(r, c + i, ch, color, glow, bold, bg)

    def blit(self, mask: np.ndarray, chars: np.ndarray, colors: np.ndarray,
             bold: np.ndarray | None = None, bg: np.ndarray | None = None) -> None:
        """Copy a whole pre-built layer (static scenery, the tree) in one go."""
        self.chars[mask] = chars[mask]
        self.colors[mask] = colors[mask]
        self.bold[mask] = bold[mask] if bold is not None else False
        if bg is not None:
            self.bg[mask] = bg[mask]
            self.bgmask |= mask
            self.has_bg = True
        self.occupied |= mask


def _fit_ttf(path: str, index: int, w: int, h: int):
    from PIL import ImageFont
    size = h
    while size > 4:
        font = ImageFont.truetype(path, size, index=index)
        asc, desc = font.getmetrics()
        if asc + desc <= h * 1.04 and font.getlength("M") <= w:
            return font
        size -= 1
    return ImageFont.truetype(path, 4, index=index)


def _ttf_tiles(path: str, index: int, cell_w: int, cell_h: int, ss: int) -> np.ndarray:
    from PIL import Image, ImageDraw
    W, H = cell_w * ss, cell_h * ss
    font = _fit_ttf(path, index, W, H)
    asc, desc = font.getmetrics()
    y = (H - (asc + desc)) / 2
    tiles = np.zeros((N_GLYPHS, cell_h, cell_w), np.float32)
    for i in range(N_GLYPHS):
        ch = chr(FIRST + i)
        img = Image.new("L", (W, H), 0)
        ImageDraw.Draw(img).text(((W - font.getlength(ch)) / 2, y), ch, fill=255, font=font)
        tiles[i] = cv2.resize(np.asarray(img), (cell_w, cell_h), interpolation=cv2.INTER_AREA) / 255.0
    return tiles


def _hershey_tiles(cell_w: int, cell_h: int, ss: int, thickness: int) -> np.ndarray:
    font = cv2.FONT_HERSHEY_DUPLEX
    W, H = cell_w * ss, cell_h * ss
    (_, th), base = cv2.getTextSize("Mg", font, 1.0, thickness)
    (sw, _), _ = cv2.getTextSize("#", font, 1.0, thickness)
    scale = min((H - 2 * ss) / (th + base), (W - ss) / sw)
    base_px = int(round(base * scale))
    tiles = np.zeros((N_GLYPHS, cell_h, cell_w), np.float32)
    for i in range(N_GLYPHS):
        ch = chr(FIRST + i)
        (tw, _), _ = cv2.getTextSize(ch, font, scale, thickness * ss)
        wide = np.zeros((H, W * 3), np.uint8)
        cv2.putText(wide, ch, ((wide.shape[1] - tw) // 2, H - ss - base_px), font, scale, 255,
                    thickness * ss, cv2.LINE_AA)
        tiles[i] = cv2.resize(wide[:, W:W * 2], (cell_w, cell_h), interpolation=cv2.INTER_AREA) / 255.0
    return tiles


class GlyphAtlas:
    """Pre-rendered glyph tiles (regular + bold) so a grid renders with numpy indexing."""

    def __init__(self, cell_w: int, cell_h: int, font_path: str | None = None, supersample: int = 3):
        self.w, self.h = cell_w, cell_h
        self.font_name = "Hershey (built-in)"
        regular = bold = None
        candidates = [(font_path, 0, None, 0)] if font_path else FONT_CANDIDATES
        for path, idx, bpath, bidx in candidates:
            if not path or not Path(path).exists():
                continue
            try:
                regular = _ttf_tiles(path, idx, cell_w, cell_h, supersample)
                if bpath and Path(bpath).exists():
                    bold = _ttf_tiles(bpath, bidx, cell_w, cell_h, supersample)
                self.font_name = Path(path).stem
                break
            except Exception:  # unreadable font file: try the next one
                regular = bold = None
        if regular is None:
            regular = _hershey_tiles(cell_w, cell_h, supersample, 1)
            bold = _hershey_tiles(cell_w, cell_h, supersample, 2)
        if bold is None:  # fake bold: smear the regular glyph one pixel sideways
            bold = np.maximum(regular, np.roll(regular, 1, axis=2))
        self.tiles = np.concatenate([regular, bold])        # index + N_GLYPHS = bold

    def render(self, chars: np.ndarray, colors: np.ndarray, bold: np.ndarray | None = None,
               bg: np.ndarray | None = None, bgmask: np.ndarray | None = None,
               under: np.ndarray | None = None) -> np.ndarray:
        """chars (R,C) + colors (R,C,3) [+ bold (R,C)] [+ cell backgrounds (R,C,3)]
        -> float32 image (R*h, C*w, 3). Glyphs are drawn over their background. With an
        `under` image (a backdrop the size of the output), cells without a background of
        their own (`bgmask` False) show it behind their glyph instead of black."""
        rows, cols = chars.shape
        idx = chars.astype(np.intp)
        if bold is not None:
            idx = idx + bold * N_GLYPHS
        g = self.tiles[idx].transpose(0, 2, 1, 3).reshape(rows * self.h, cols * self.w)
        size = (cols * self.w, rows * self.h)
        col = cv2.resize(colors, size, interpolation=cv2.INTER_NEAREST)
        g3 = cv2.merge([g, g, g])
        if under is not None:
            back = under.copy()
            if bg is not None and bgmask is not None and bgmask.any():
                m = cv2.resize(bgmask.view(np.uint8), size, interpolation=cv2.INTER_NEAREST)
                cv2.copyTo(cv2.resize(bg, size, interpolation=cv2.INTER_NEAREST), m, back)
        elif bg is not None:
            back = cv2.resize(bg, size, interpolation=cv2.INTER_NEAREST)
        else:
            return cv2.multiply(g3, col, dst=col)
        cv2.subtract(col, back, dst=col)                   # back*(1-g) + col*g, in place
        cv2.multiply(g3, col, dst=col)
        return cv2.add(col, back, dst=back)


def cell_view(img: np.ndarray, rows: int, cols: int, h: int, w: int) -> np.ndarray:
    """A (rows, cols, h, w[, 3]) view of an image made of character cells."""
    v = img.reshape(rows, h, cols, w, *img.shape[2:])
    return v.swapaxes(1, 2)


@dataclass
class Sprites:
    """Glyphs at free pixel positions (not snapped to the grid), blended additively.
    xs/ys: top-left pixel of each glyph; idx: atlas index (+ N_GLYPHS for bold);
    colors/glow: (N, 3) BGR."""
    xs: np.ndarray
    ys: np.ndarray
    idx: np.ndarray
    colors: np.ndarray
    glow: np.ndarray
    bg: np.ndarray | None = None     # (N, 3) cell background behind the glyph (0 = none)

    def __len__(self) -> int:
        return len(self.xs)


def merge_sprites(*parts: Sprites | None) -> Sprites | None:
    parts = [p for p in parts if p is not None and len(p)]
    if not parts:
        return None
    if len(parts) == 1:
        return parts[0]
    bg = None
    if any(p.bg is not None for p in parts):
        bg = np.concatenate([p.bg if p.bg is not None else np.zeros((len(p), 3), np.float32) for p in parts])
    return Sprites(np.concatenate([p.xs for p in parts]), np.concatenate([p.ys for p in parts]),
                   np.concatenate([p.idx for p in parts]), np.concatenate([p.colors for p in parts]),
                   np.concatenate([p.glow for p in parts]), bg)


def render_sprites(img: np.ndarray, atlas: GlyphAtlas, sp: Sprites, cov: np.ndarray | None = None) -> None:
    """Draw every sprite into img (float32, in place). Plain glyphs are added (light on
    light), with one bincount; sprites with a background are solid and replace what's
    under them (and mark it covered in `cov`)."""
    H, W = img.shape[:2]
    h, w = atlas.h, atlas.w
    x0 = np.round(sp.xs).astype(np.intp)
    y0 = np.round(sp.ys).astype(np.intp)
    has_bg = sp.bg.max(axis=1) > 0.5 if sp.bg is not None else np.zeros(len(x0), bool)
    keep = (x0 > -w) & (x0 < W) & (y0 > -h) & (y0 < H) & ((sp.colors.max(axis=1) > 1.0) | has_bg)
    if not keep.any():
        return
    x0, y0, idx, col = x0[keep], y0[keep], sp.idx[keep], sp.colors[keep]
    has_bg = has_bg[keep]
    back = sp.bg[keep] if sp.bg is not None else np.zeros_like(col)
    bx0, by0 = max(0, int(x0.min())), max(0, int(y0.min()))
    bx1, by1 = min(W, int(x0.max()) + w), min(H, int(y0.max()) + h)
    bw, bh = bx1 - bx0, by1 - by0
    tiles = atlas.tiles[idx]                                          # (N, h, w)
    yy = (y0 - by0)[:, None, None] + np.arange(h)[None, :, None]
    xx = (x0 - bx0)[:, None, None] + np.arange(w)[None, None, :]
    inside = (yy >= 0) & (yy < bh) & (xx >= 0) & (xx < bw)
    region = img[by0:by1, bx0:bx1]
    if has_bg.any():                         # solid sprites: paint them, in order
        sel = has_bg[:, None, None] & inside
        n = np.broadcast_to(np.arange(len(idx))[:, None, None], tiles.shape)[sel]
        a = tiles[sel][:, None]
        py, px = np.broadcast_to(yy, tiles.shape)[sel], np.broadcast_to(xx, tiles.shape)[sel]
        region[py, px] = back[n] + a * (col[n] - back[n])
        if cov is not None:
            cov[by0:by1, bx0:bx1][py, px] = 1.0
    valid = (tiles > 0.02) & ~has_bg[:, None, None] & inside
    if not valid.any():
        return
    n = np.broadcast_to(np.arange(len(idx))[:, None, None], tiles.shape)[valid]
    flat = ((yy * bw + xx) * 3)[valid]
    weights = (tiles[valid][:, None] * col[n]).ravel()
    flat3 = (flat[:, None] + np.arange(3)).ravel()
    acc = np.bincount(flat3, weights, minlength=bw * bh * 3).astype(np.float32)
    region += acc.reshape(bh, bw, 3)


def _sprite_glow(sp: Sprites, atlas: GlyphAtlas, shape) -> np.ndarray | None:
    """Splat sprite glow into a 1/4-resolution buffer (the glow pass's working size)."""
    H4, W4 = shape
    lit = sp.glow.max(axis=1) > 0.5
    if not lit.any():
        return None
    gx = ((sp.xs[lit] + atlas.w / 2) // 4).astype(np.intp)
    gy = ((sp.ys[lit] + atlas.h / 2) // 4).astype(np.intp)
    ok = (gx >= 0) & (gx < W4) & (gy >= 0) & (gy < H4)
    if not ok.any():
        return None
    flat3 = ((gy[ok] * W4 + gx[ok]) * 3)[:, None] + np.arange(3)
    # One 1/4-res pixel stands in for a whole cell (w*h/16 pixels at that scale).
    weights = (sp.glow[lit][ok] * (atlas.w * atlas.h / 16)).ravel()
    acc = np.bincount(flat3.ravel(), weights, minlength=H4 * W4 * 3)
    return acc.astype(np.float32).reshape(H4, W4, 3)


def compose(atlas: GlyphAtlas, grid: Grid, glow_strength: float = 1.0,
            sprites: Sprites | None = None, under: np.ndarray | None = None,
            sway: tuple | None = None, body: tuple | None = None) -> np.ndarray:
    """Render the grid over the `under` backdrop (float32, same size, or black), bend what's
    on the grid by `sway` (see apply_sway; the backdrop stays put), add the sprites and
    the glow. `body` = (image premultiplied by alpha, alpha, x0, y0) is a smooth layer
    painted over the backdrop and under the grid's characters (the tree's body)."""
    if body is not None:
        H, W = grid.rows * atlas.h, grid.cols * atlas.w
        under = np.zeros((H, W, 3), np.float32) if under is None else under.copy()
        bimg, ba, x0, y0 = body
        h, w = min(bimg.shape[0], H - y0), min(bimg.shape[1], W - x0)
        reg = under[y0:y0 + h, x0:x0 + w]
        a = cv2.merge([ba[:h, :w]] * 3)
        cv2.subtract(reg, cv2.multiply(reg, a), dst=reg)               # reg * (1 - a) + body
        cv2.add(reg, bimg[:h, :w], dst=reg)
    img = atlas.render(grid.chars, grid.colors, grid.bold, grid.bg if grid.has_bg else None,
                       grid.bgmask, under)
    if sway is not None:
        apply_sway(img, *sway, cells=grid.occupied if under is not None else None)
    extra = None
    if sprites is not None and len(sprites):
        H, W = img.shape[:2]
        render_sprites(img, atlas, sprites)
        extra = _sprite_glow(sprites, atlas, (H // 4, W // 4))
    _add_glow(img, grid.glow, glow_strength, extra)
    return cv2.convertScaleAbs(img)        # saturating float -> uint8 (values are >= 0)


_shift_cache: dict = {}


def shift_rows(img: np.ndarray, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """Slide each pixel row of img by its own (dx, dy) (float px), edges repeated."""
    H, W = img.shape[:2]
    if float(np.abs(dx).max()) < 0.05 and float(np.abs(dy).max()) < 0.05:
        return img
    key = (H, W)
    if key not in _shift_cache:
        _shift_cache[key] = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    bx, by = _shift_cache[key]
    return cv2.remap(img, bx - dx[:, None], by - dy[:, None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _add_glow(img: np.ndarray, glow: np.ndarray, strength: float,
              extra: np.ndarray | None = None) -> None:
    """Bloom in three radii. The wide halos are blurred at reduced resolution, which
    looks the same (they are smooth anyway) and is much cheaper. `extra` is more glow
    already at 1/4 resolution (from sprites)."""
    if not glow.any() and extra is None:
        return
    H, W = img.shape[:2]
    q = cv2.resize(glow, (W // 4, H // 4), interpolation=cv2.INTER_NEAREST)     # 1/4 res
    if extra is not None:
        q += extra
    tight = cv2.GaussianBlur(q, (0, 0), 1.4)
    e = cv2.resize(q, (W // 16, H // 16), interpolation=cv2.INTER_AREA)          # 1/16 res
    wide = cv2.resize(cv2.GaussianBlur(e, (0, 0), 1.25), (W // 4, H // 4), interpolation=cv2.INTER_LINEAR)
    s = cv2.resize(e, (W // 32, H // 32), interpolation=cv2.INTER_AREA)          # 1/32 res
    pool = cv2.resize(cv2.GaussianBlur(s, (0, 0), 2.0), (W // 4, H // 4), interpolation=cv2.INTER_LINEAR)
    bloom = cv2.addWeighted(tight, 0.7 * strength, wide, 1.1 * strength, 0)
    bloom = cv2.scaleAdd(pool, 1.2 * strength, bloom)
    cv2.add(img, cv2.resize(bloom, (W, H), interpolation=cv2.INTER_LINEAR), dst=img)


_sway_cache: dict = {}


def apply_sway(img: np.ndarray, offset_px: float, x0: int, x1: int, y0: int, y1: int,
               cells: np.ndarray | None = None) -> None:
    """Bend the region [y0:y1, x0:x1] sideways, in place: `offset_px` at the top row,
    easing to 0 at y1 (the ground) and fading out towards the left/right edges. With
    `cells` (a rows x cols mask), only those cells bend (softly feathered), so a backdrop
    behind them stays still."""
    if abs(offset_px) < 0.05:
        return
    H, W = img.shape[:2]
    x0, x1, y0, y1 = max(0, x0), min(W, x1), max(0, y0), min(H, y1)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return
    key = (x0, x1, y0, y1)
    if key not in _sway_cache:
        h, w = y1 - y0, x1 - x0
        ys = np.linspace(1.0, 0.0, h, dtype=np.float32) ** 2              # 1 at top, 0 at ground
        xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)
        fade = np.clip((1 - np.abs(xs)) * 4, 0, 1)                          # 0 at the box edges
        base_x, base_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        _sway_cache[key] = (np.outer(ys, fade).astype(np.float32), base_x, base_y)
    weight, base_x, base_y = _sway_cache[key]
    region = img[y0:y1, x0:x1]
    if cells is not None:
        m = cv2.GaussianBlur(cells.astype(np.float32), (0, 0), 0.8)
        m = cv2.resize(np.minimum(m * 1.6, 1.0), (W, H), interpolation=cv2.INTER_LINEAR)
        weight = weight * m[y0:y1, x0:x1]
    map_x = base_x - weight * offset_px
    region[:] = cv2.remap(region, map_x, base_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
