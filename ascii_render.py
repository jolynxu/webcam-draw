"""Character-grid rendering: glyph atlas, glow and tree sway, on a black background."""

from __future__ import annotations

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
    """A rows x cols layer of coloured characters, plus glow and bold layers."""

    def __init__(self, rows: int, cols: int):
        self.rows, self.cols = rows, cols
        self.chars = np.zeros((rows, cols), np.uint8)          # glyph index (0 = space)
        self.colors = np.zeros((rows, cols, 3), np.float32)    # BGR 0..255
        self.glow = np.zeros((rows, cols, 3), np.float32)      # BGR glow amount
        self.bold = np.zeros((rows, cols), bool)
        self.occupied = np.zeros((rows, cols), bool)

    def clear(self) -> None:
        self.chars.fill(0)
        self.colors.fill(0)
        self.glow.fill(0)
        self.bold.fill(False)
        self.occupied.fill(False)

    def put(self, r: int, c: int, ch: str, color, glow: float = 0.0, bold: bool = False) -> None:
        if 0 <= r < self.rows and 0 <= c < self.cols:
            self.chars[r, c] = ord(ch) - FIRST
            self.colors[r, c] = color
            self.occupied[r, c] = True
            self.bold[r, c] = bold
            if glow > 0:
                self.glow[r, c] = (color[0] * glow, color[1] * glow, color[2] * glow)

    def text(self, r: int, c: int, s: str, color, glow: float = 0.0,
             opaque_spaces: bool = False, bold: bool = False) -> None:
        for i, ch in enumerate(s):
            if ch != " " or opaque_spaces:
                self.put(r, c + i, ch, color, glow, bold)

    def blit(self, mask: np.ndarray, chars: np.ndarray, colors: np.ndarray,
             bold: np.ndarray | None = None) -> None:
        """Copy a whole pre-built layer (static scenery, the tree) in one go."""
        self.chars[mask] = chars[mask]
        self.colors[mask] = colors[mask]
        self.bold[mask] = bold[mask] if bold is not None else False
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

    def render(self, chars: np.ndarray, colors: np.ndarray, bold: np.ndarray | None = None) -> np.ndarray:
        """chars (R,C) + colors (R,C,3) [+ bold (R,C)] -> float32 image (R*h, C*w, 3)."""
        rows, cols = chars.shape
        idx = chars.astype(np.intp)
        if bold is not None:
            idx = idx + bold * N_GLYPHS
        g = self.tiles[idx].transpose(0, 2, 1, 3).reshape(rows * self.h, cols * self.w)
        col = cv2.resize(colors, (cols * self.w, rows * self.h), interpolation=cv2.INTER_NEAREST)
        return cv2.multiply(cv2.merge([g, g, g]), col)


def compose(atlas: GlyphAtlas, grid: Grid, glow_strength: float = 1.0) -> np.ndarray:
    """Render the grid on black (empty cells are glyph 0 / colour 0) and add glow."""
    img = atlas.render(grid.chars, grid.colors, grid.bold)
    _add_glow(img, grid.glow, glow_strength)
    return cv2.convertScaleAbs(img)        # saturating float -> uint8 (values are >= 0)


def _add_glow(img: np.ndarray, glow: np.ndarray, strength: float) -> None:
    """Bloom in three radii. The wide halos are blurred at reduced resolution, which
    looks the same (they are smooth anyway) and is much cheaper."""
    if not glow.any():
        return
    H, W = img.shape[:2]
    q = cv2.resize(glow, (W // 4, H // 4), interpolation=cv2.INTER_NEAREST)     # 1/4 res
    tight = cv2.GaussianBlur(q, (0, 0), 1.4)
    e = cv2.resize(q, (W // 16, H // 16), interpolation=cv2.INTER_AREA)          # 1/16 res
    wide = cv2.resize(cv2.GaussianBlur(e, (0, 0), 1.25), (W // 4, H // 4), interpolation=cv2.INTER_LINEAR)
    s = cv2.resize(e, (W // 32, H // 32), interpolation=cv2.INTER_AREA)          # 1/32 res
    pool = cv2.resize(cv2.GaussianBlur(s, (0, 0), 2.0), (W // 4, H // 4), interpolation=cv2.INTER_LINEAR)
    bloom = cv2.addWeighted(tight, 0.7 * strength, wide, 1.1 * strength, 0)
    bloom = cv2.scaleAdd(pool, 1.2 * strength, bloom)
    cv2.add(img, cv2.resize(bloom, (W, H), interpolation=cv2.INTER_LINEAR), dst=img)


_sway_cache: dict = {}


def apply_sway(img: np.ndarray, offset_px: float, x0: int, x1: int, y0: int, y1: int) -> None:
    """Bend the region [y0:y1, x0:x1] sideways, in place: `offset_px` at the top row,
    easing to 0 at y1 (the ground) and fading out towards the left/right edges."""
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
    map_x = base_x - weight * offset_px
    region[:] = cv2.remap(region, map_x, base_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
