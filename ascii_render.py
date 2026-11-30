"""Character-grid rendering: glyph atlas and glow, on a black background."""

from __future__ import annotations

import cv2
import numpy as np

FIRST, LAST = 32, 126          # printable ASCII range held in the atlas


class Grid:
    """A rows x cols layer of coloured characters, plus a glow layer."""

    def __init__(self, rows: int, cols: int):
        self.rows, self.cols = rows, cols
        self.chars = np.zeros((rows, cols), np.uint8)          # glyph index (0 = space)
        self.colors = np.zeros((rows, cols, 3), np.float32)    # BGR 0..255
        self.glow = np.zeros((rows, cols, 3), np.float32)      # BGR glow amount
        self.occupied = np.zeros((rows, cols), bool)           # hides the background

    def clear(self) -> None:
        self.chars.fill(0)
        self.colors.fill(0)
        self.glow.fill(0)
        self.occupied.fill(False)

    def put(self, r: int, c: int, ch: str, color, glow: float = 0.0) -> None:
        if 0 <= r < self.rows and 0 <= c < self.cols:
            self.chars[r, c] = ord(ch) - FIRST
            self.colors[r, c] = color
            self.occupied[r, c] = True
            if glow > 0:
                self.glow[r, c] = (color[0] * glow, color[1] * glow, color[2] * glow)

    def text(self, r: int, c: int, s: str, color, glow: float = 0.0,
             opaque_spaces: bool = False) -> None:
        for i, ch in enumerate(s):
            if ch != " " or opaque_spaces:
                self.put(r, c + i, ch, color, glow)


class GlyphAtlas:
    """Pre-rendered glyph tiles so a whole grid can be drawn with numpy indexing."""

    def __init__(self, cell_w: int, cell_h: int, font: int = cv2.FONT_HERSHEY_DUPLEX,
                 thickness: int = 1):
        self.w, self.h = cell_w, cell_h
        (_, th), base = cv2.getTextSize("Mg", font, 1.0, thickness)
        (sw, _), _ = cv2.getTextSize("#", font, 1.0, thickness)
        scale = min((cell_h - 2) / (th + base), (cell_w - 1) / sw)
        base_px = int(round(base * scale))

        n = LAST - FIRST + 1
        tiles = np.zeros((n, cell_h, cell_w), np.float32)
        for i in range(n):
            ch = chr(FIRST + i)
            (tw, _), _ = cv2.getTextSize(ch, font, scale, thickness)
            wide = np.zeros((cell_h, cell_w * 3), np.uint8)   # draw wide, crop centre
            x = (wide.shape[1] - tw) // 2
            cv2.putText(wide, ch, (x, cell_h - 1 - base_px), font, scale, 255,
                        thickness, cv2.LINE_AA)
            tiles[i] = wide[:, cell_w:cell_w * 2] / 255.0
        self.tiles = tiles

    def render(self, chars: np.ndarray, colors: np.ndarray) -> np.ndarray:
        """chars (R,C) glyph indices + colors (R,C,3) -> float32 image (R*h, C*w, 3)."""
        rows, cols = chars.shape
        g = self.tiles[chars].transpose(0, 2, 1, 3).reshape(rows * self.h, cols * self.w)
        col = cv2.resize(colors, (cols * self.w, rows * self.h), interpolation=cv2.INTER_NEAREST)
        return g[..., None] * col


def compose(atlas: GlyphAtlas, grid: Grid) -> np.ndarray:
    """Render the grid on black (empty cells are glyph 0 / colour 0) and add glow."""
    img = atlas.render(grid.chars, grid.colors)
    _add_glow(img, grid.glow)
    return np.clip(img, 0, 255).astype(np.uint8)


def _add_glow(img: np.ndarray, glow: np.ndarray) -> None:
    if not glow.any():
        return
    H, W = img.shape[:2]
    small = cv2.resize(glow, (W // 4, H // 4), interpolation=cv2.INTER_NEAREST)
    tight = cv2.GaussianBlur(small, (0, 0), 1.6)
    wide = cv2.GaussianBlur(small, (0, 0), 6.0)
    img += cv2.resize(tight * 0.8 + wide * 1.4, (W, H), interpolation=cv2.INTER_LINEAR)
