"""Make OpenCV windows resizable on macOS.

OpenCV's Cocoa backend doesn't scale the image when you resize a window: it keeps the
image at its own size and pins it to a corner, and it can't tell us how big the window
really is. So we ask macOS directly (through the Objective-C runtime via ctypes, no extra
dependency) for each window's content size, and render each frame at exactly that size,
letterboxed to keep its aspect ratio. Cocoa then draws it 1:1 and it fills the window.

On other platforms OpenCV scales WINDOW_NORMAL windows itself, so `content_size` returns
None and frames are shown as they are.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import platform
import sys

import cv2
import numpy as np


class _NSRect(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double),
                ("w", ctypes.c_double), ("h", ctypes.c_double)]


class WindowSizer:
    def __init__(self):
        self.ok = False
        if sys.platform != "darwin":
            return
        try:
            self.objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
            ctypes.cdll.LoadLibrary(ctypes.util.find_library("AppKit"))
            self.objc.objc_getClass.restype = ctypes.c_void_p
            self.objc.objc_getClass.argtypes = [ctypes.c_char_p]
            self.objc.sel_registerName.restype = ctypes.c_void_p
            self.objc.sel_registerName.argtypes = [ctypes.c_char_p]
            self._send = ctypes.cast(self.objc.objc_msgSend, ctypes.c_void_p).value
            # Big structs come back through objc_msgSend_stret on Intel Macs.
            stret = platform.machine() == "x86_64"
            self._send_rect = ctypes.cast(self.objc.objc_msgSend_stret if stret else self.objc.objc_msgSend,
                                          ctypes.c_void_p).value
            self._stret = stret
            self.app = self._msg(ctypes.c_void_p, self.objc.objc_getClass(b"NSApplication"), "sharedApplication")
            self.ok = bool(self.app)
        except Exception:
            self.ok = False

    def _msg(self, restype, obj, sel, *args, argtypes=()):
        fn = ctypes.CFUNCTYPE(restype, ctypes.c_void_p, ctypes.c_void_p, *argtypes)(self._send)
        return fn(obj, self.objc.sel_registerName(sel.encode()), *args)

    def _rect(self, obj, sel) -> _NSRect:
        if self._stret:
            fn = ctypes.CFUNCTYPE(None, ctypes.POINTER(_NSRect), ctypes.c_void_p, ctypes.c_void_p)(self._send_rect)
            r = _NSRect()
            fn(ctypes.byref(r), obj, self.objc.sel_registerName(sel.encode()))
            return r
        fn = ctypes.CFUNCTYPE(_NSRect, ctypes.c_void_p, ctypes.c_void_p)(self._send_rect)
        return fn(obj, self.objc.sel_registerName(sel.encode()))

    def _window(self, title: str):
        windows = self._msg(ctypes.c_void_p, self.app, "windows")
        n = self._msg(ctypes.c_ulong, windows, "count")
        for i in range(n):
            w = self._msg(ctypes.c_void_p, windows, "objectAtIndex:", i, argtypes=(ctypes.c_ulong,))
            t = self._msg(ctypes.c_void_p, w, "title")
            s = self._msg(ctypes.c_char_p, t, "UTF8String") if t else None
            if s is not None and s.decode("utf-8", "replace") == title:
                return w
        return None

    def content_size(self, title: str) -> tuple[int, int, float] | None:
        """(width, height) in points of the window's drawable area, plus its backing scale
        (2.0 on Retina screens), or None if unknown."""
        if not self.ok:
            return None
        try:
            w = self._window(title)
            if not w:
                return None
            view = self._msg(ctypes.c_void_p, w, "contentView")
            r = self._rect(view, "frame")
            scale = self._msg(ctypes.c_double, w, "backingScaleFactor")
            return (int(r.w), int(r.h), float(scale or 1.0)) if r.w >= 32 and r.h >= 32 else None
        except Exception:
            return None

    def window_number(self, title: str) -> int | None:
        if not self.ok:
            return None
        w = self._window(title)
        return int(self._msg(ctypes.c_long, w, "windowNumber")) if w else None

    def screen_size(self) -> tuple[int, int] | None:
        """Usable size (points) of the main screen, without the menu bar and Dock."""
        if not self.ok:
            return None
        try:
            screen = self._msg(ctypes.c_void_p, self.objc.objc_getClass(b"NSScreen"), "mainScreen")
            r = self._rect(screen, "visibleFrame")
            return int(r.w), int(r.h)
        except Exception:
            return None


def fit(img: np.ndarray, size: tuple[int, int, float] | None) -> np.ndarray:
    """Scale img to fill a window of `size` (w, h, backing scale) keeping its aspect ratio,
    padding with black. The result has the window's exact aspect ratio, at up to the
    screen's pixel density (no more than the image's own resolution), so it stays sharp."""
    if size is None:
        return img
    h, w = img.shape[:2]
    pw, ph, backing = size
    k = min(backing, max(1.0, min(w / pw, h / ph)))
    W, H = round(pw * k), round(ph * k)
    if (w, h) == (W, H):
        return img
    s = min(W / w, H / h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    scaled = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    if (nw, nh) == (W, H):
        return scaled
    out = np.zeros((H, W, 3), img.dtype)
    x, y = (W - nw) // 2, (H - nh) // 2
    out[y:y + nh, x:x + nw] = scaled
    return out
