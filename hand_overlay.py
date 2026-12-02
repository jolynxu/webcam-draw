"""How the tracked hands are drawn: the webcam overlay and the hand cursor in the scene.

Webcam window: the camera picture dimmed and cooled so the overlay stands out, a glowing
"neon" skeleton per hand (one colour per finger, smoothed so it doesn't jitter), a pill
badge naming the current gesture, and feedback for each gesture: a comet trail and
progress ring for the twirl, a pulsing ring when a snap is armed and a burst when it
fires, a countdown ring while a fist is held, snowflakes round an open palm. Soft bands
along the edges light up when a hand is steering the camera.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from ascii_render import FIRST, N_GLYPHS, Sprites
from gestures import Hand

# Finger chains (landmark indices) and their colours (BGR).
FINGERS = (
    ((0, 1, 2, 3, 4), (70, 205, 255)),       # thumb: gold
    ((0, 5, 6, 7, 8), (175, 255, 150)),      # index: mint
    ((9, 10, 11, 12), (95, 95, 255)),        # middle: red
    ((13, 14, 15, 16), (255, 205, 140)),     # ring: ice blue
    ((0, 17, 18, 19, 20), (255, 130, 205)),  # pinky: violet
)
KNUCKLES = ((5, 9), (9, 13), (13, 17))
PALM = (0, 1, 5, 9, 13, 17)
TIPS = (4, 8, 12, 16, 20)
GOLD = (60, 196, 255)
MINT = (200, 255, 150)
SNOW = (255, 240, 232)
RED = (90, 90, 255)
WHITE = (255, 255, 255)

POSES = {   # pose -> (badge text, colour)
    "point": ("twirl it!", GOLD),
    "open": ("snowing", SNOW),
    "fist": ("hold to reset", RED),
    "other": ("snap for a present", (210, 200, 200)),
}


def _ramp(n: int, flip: bool) -> np.ndarray:
    r = np.linspace(1.0, 0.0, n, dtype=np.float32) ** 1.6
    return r[::-1] if flip else r


class HandOverlay:
    def __init__(self):
        self.smooth: dict[str, np.ndarray] = {}
        self.badge: dict[str, list] = {}           # key -> [x, y, label, changed_at]
        self.fps = 30.0
        self.last = None

    # ------------------------------------------------------------ webcam window

    def draw(self, frame: np.ndarray, result, hands: list[Hand], twirls: dict, snaps: dict,
             snapped: dict[str, float], now: float, *, fist_progress: float | None,
             progress: float, progress_label: str, steer: tuple[float, float]) -> np.ndarray:
        h, w = frame.shape[:2]
        if self.last is not None and now > self.last:
            self.fps += (1.0 / (now - self.last) - self.fps) * 0.1
        self.last = now
        out = cv2.multiply(frame, (0.72, 0.60, 0.55, 0))       # dim and cool (BGR)
        glow = np.zeros((h // 2, w // 2, 3), np.uint8)
        self._edges(out, steer)

        seen = set()
        for lm, hand in zip(result.hand_landmarks, hands):
            seen.add(hand.key)
            raw = np.array([(p.x * w, p.y * h) for p in lm], np.float32)
            prev = self.smooth.get(hand.key)
            if prev is None or np.abs(prev - raw).max() > 0.25 * w:
                prev = raw
            pts = prev + (raw - prev) * 0.65
            self.smooth[hand.key] = pts
            P = [tuple(int(v) for v in p) for p in pts]
            col = POSES[hand.pose][1]

            # Palm: a translucent fill in the gesture's colour.
            x0, y0 = np.maximum(pts.min(0).astype(int) - 12, 0)
            x1, y1 = np.minimum(pts.max(0).astype(int) + 12, (w - 1, h - 1))
            if x1 > x0 and y1 > y0:
                roi = out[y0:y1, x0:x1]
                layer = roi.copy()
                cv2.fillPoly(layer, [np.array([P[i] for i in PALM], np.int32) - (x0, y0)], col, cv2.LINE_AA)
                cv2.addWeighted(layer, 0.22, roi, 0.78, 0, dst=roi)

            # Neon bones: thick and blurred on the glow layer, tapered and crisp on top.
            for chain, fc in FINGERS:
                for k, (a, b) in enumerate(zip(chain, chain[1:])):
                    t = k / max(1, len(chain) - 2)
                    cv2.line(glow, (P[a][0] // 2, P[a][1] // 2), (P[b][0] // 2, P[b][1] // 2), fc, 6, cv2.LINE_AA)
                    cv2.line(out, P[a], P[b], fc, max(2, int(round(6 - 3.5 * t))), cv2.LINE_AA)
            for a, b in KNUCKLES:
                cv2.line(out, P[a], P[b], (150, 150, 150), 2, cv2.LINE_AA)
            for i, p in enumerate(P):
                if i in TIPS:
                    continue
                cv2.circle(out, p, 5, (40, 30, 30), -1, cv2.LINE_AA)
                cv2.circle(out, p, 2, WHITE, -1, cv2.LINE_AA)
            for (chain, fc), tip in zip(FINGERS, TIPS):
                cv2.circle(glow, (P[tip][0] // 2, P[tip][1] // 2), 7, fc, -1, cv2.LINE_AA)
                cv2.circle(out, P[tip], 8, fc, 2, cv2.LINE_AA)
                cv2.circle(out, P[tip], 3, WHITE, -1, cv2.LINE_AA)

            self._gesture_fx(out, glow, hand, P, twirls, snaps, snapped, now, fist_progress,
                             progress, progress_label)
            self._badge(out, hand, pts, snaps, snapped, now)

        for key in [k for k in self.smooth if k not in seen]:
            del self.smooth[key]
            self.badge.pop(key, None)

        if hands:
            g = cv2.GaussianBlur(glow, (0, 0), 5)
            cv2.add(out, cv2.resize(g, (w, h), interpolation=cv2.INTER_LINEAR), dst=out)
        self._hud(out, len(hands))
        return out

    def _gesture_fx(self, out, glow, hand, P, twirls, snaps, snapped, now, fist_progress, progress, label):
        if hand.pose == "point":
            det = twirls.get(hand.key)
            trail = det.trail if det else []
            n = len(trail)
            for i in range(1, n):                         # comet trail, fattening to the head
                k = i / n
                a = tuple(int(v) for v in trail[i - 1])
                b = tuple(int(v) for v in trail[i])
                c = tuple(int(GOLD[j] * (0.25 + 0.75 * k)) for j in range(3))
                cv2.line(out, a, b, c, max(1, int(1 + 5 * k)), cv2.LINE_AA)
                cv2.line(glow, (a[0] // 2, a[1] // 2), (b[0] // 2, b[1] // 2), c, int(2 + 5 * k), cv2.LINE_AA)
            tip = P[8]
            rad = 24
            cv2.circle(out, tip, rad, (70, 70, 70), 2, cv2.LINE_AA)
            if progress > 0.005:                          # how grown / how lit
                col = MINT if label == "tree" else GOLD
                cv2.ellipse(out, tip, (rad, rad), -90, 0, 360 * min(1.0, progress), col, 3, cv2.LINE_AA)
                cv2.ellipse(glow, (tip[0] // 2, tip[1] // 2), (rad // 2, rad // 2), -90, 0,
                            360 * min(1.0, progress), col, 3, cv2.LINE_AA)
        snap = snaps.get(hand.key)
        mid = ((P[4][0] + P[12][0]) // 2, (P[4][1] + P[12][1]) // 2)
        if snap is not None and snap.armed:               # ready to snap: a pulsing ring
            r = int(14 + 4 * math.sin(now * 18))
            cv2.circle(out, mid, r, GOLD, 2, cv2.LINE_AA)
            cv2.circle(glow, (mid[0] // 2, mid[1] // 2), r // 2, GOLD, 2, cv2.LINE_AA)
        tau = (now - snapped.get(hand.key, -10.0)) / 0.45
        if 0 <= tau < 1:                                   # snap! an expanding burst
            for k, sc in enumerate((1.0, 0.65)):
                r = int((12 + 110 * (1 - (1 - tau) ** 2)) * sc)
                c = tuple(int(v * (1 - tau)) for v in (WHITE if k else GOLD))
                cv2.circle(out, mid, r, c, 3 - k, cv2.LINE_AA)
                cv2.circle(glow, (mid[0] // 2, mid[1] // 2), r // 2, c, 3, cv2.LINE_AA)
            for i in range(8):
                a = i * math.pi / 4
                r0, r1 = 20 + 60 * tau, 34 + 90 * tau
                p0 = (int(mid[0] + r0 * math.cos(a)), int(mid[1] + r0 * math.sin(a)))
                p1 = (int(mid[0] + r1 * math.cos(a)), int(mid[1] + r1 * math.sin(a)))
                cv2.line(out, p0, p1, tuple(int(v * (1 - tau)) for v in GOLD), 2, cv2.LINE_AA)
        palm = (int(hand.palm[0]), int(hand.palm[1]))
        if hand.pose == "fist" and fist_progress is not None:
            r = int(hand.size * 1.1)
            cv2.circle(out, palm, r, (60, 60, 90), 3, cv2.LINE_AA)
            cv2.ellipse(out, palm, (r, r), -90, 0, 360 * fist_progress, RED, 5, cv2.LINE_AA)
            cv2.ellipse(glow, (palm[0] // 2, palm[1] // 2), (r // 2, r // 2), -90, 0, 360 * fist_progress, RED, 4,
                        cv2.LINE_AA)
        if hand.pose == "open":                            # flakes swirling round the palm
            for i in range(7):
                a = now * 0.9 + i * 2 * math.pi / 7
                fall = (now * 0.35 + i / 7) % 1.0
                rr = hand.size * (1.3 + 0.25 * math.sin(now * 2 + i))
                p = (int(palm[0] + rr * math.cos(a)), int(palm[1] + rr * 0.8 * math.sin(a) + 30 * fall))
                s = 5
                c = tuple(int(v * (0.5 + 0.5 * (1 - fall))) for v in SNOW)
                for d in range(3):
                    ang = d * math.pi / 3 + now
                    dx, dy = int(s * math.cos(ang)), int(s * math.sin(ang))
                    cv2.line(out, (p[0] - dx, p[1] - dy), (p[0] + dx, p[1] + dy), c, 1, cv2.LINE_AA)
                cv2.circle(glow, (p[0] // 2, p[1] // 2), 3, c, -1, cv2.LINE_AA)

    def _badge(self, out, hand, pts, snaps, snapped, now):
        text, col = POSES[hand.pose]
        snap = snaps.get(hand.key)
        if now - snapped.get(hand.key, -10.0) < 0.6:
            text, col = "* SNAP! *", GOLD
        elif snap is not None and snap.armed:
            text, col = "ready... snap!", GOLD
        tx, ty = float(pts[:, 0].mean()), float(pts[:, 1].min()) - 34
        b = self.badge.get(hand.key)
        if b is None:
            b = self.badge[hand.key] = [tx, ty, text, now]
        b[0] += (tx - b[0]) * 0.3
        b[1] += (ty - b[1]) * 0.3
        if b[2] != text:
            b[2], b[3] = text, now
        pop = min(1.0, (now - b[3]) / 0.18)
        font, fs = cv2.FONT_HERSHEY_DUPLEX, 0.55 + 0.1 * (1 - pop)
        (tw, th), base = cv2.getTextSize(text, font, fs, 1)
        h, w = out.shape[:2]
        x = int(min(max(b[0] - tw / 2, 14), w - tw - 14))
        y = int(min(max(b[1], th + 12), h - 12))
        x0, y0, x1, y1 = x - 12, y - th - 8, x + tw + 12, y + base + 4
        roi = out[max(0, y0):y1, max(0, x0):x1]
        if roi.size:
            dark = np.full_like(roi, (28, 20, 20))
            cv2.addWeighted(dark, 0.75, roi, 0.25, 0, dst=roi)
        r = (y1 - y0) // 2
        cv2.ellipse(out, (x0 + r, y0 + r), (r, r), 0, 90, 270, col, 1, cv2.LINE_AA)
        cv2.ellipse(out, (x1 - r, y0 + r), (r, r), 0, -90, 90, col, 1, cv2.LINE_AA)
        cv2.line(out, (x0 + r, y0), (x1 - r, y0), col, 1, cv2.LINE_AA)
        cv2.line(out, (x0 + r, y1), (x1 - r, y1), col, 1, cv2.LINE_AA)
        c = tuple(int(v * (0.6 + 0.4 * pop)) for v in col)
        cv2.putText(out, text, (x, y), font, fs, c, 1, cv2.LINE_AA)

    def _edges(self, out, steer):
        """Bands on the edges: faint guides, glowing where a hand steers the camera."""
        h, w = out.shape[:2]
        ex, ey = steer
        bw, bh = int(w * 0.12), int(h * 0.12)
        for side, amt in (("l", -ex), ("r", ex), ("t", -ey), ("b", ey)):
            a = max(0.0, amt)
            if side in "lr":
                region = out[:, :bw] if side == "l" else out[:, w - bw:]
                ramp = _ramp(bw, side == "r")[None, :, None]
                mid = (bw // 3 if side == "l" else w - bw // 3, h // 2)
                d = -1 if side == "l" else 1
                pts = [[(mid[0] - d * 6 + d * k * 12, mid[1] - 14), (mid[0] + d * 6 + d * k * 12, mid[1]),
                         (mid[0] - d * 6 + d * k * 12, mid[1] + 14)] for k in range(2)]
            else:
                region = out[:bh] if side == "t" else out[h - bh:]
                ramp = _ramp(bh, side == "b")[:, None, None]
                mid = (w // 2, bh // 3 if side == "t" else h - bh // 3)
                d = -1 if side == "t" else 1
                pts = [[(mid[0] - 14, mid[1] - d * 6 + d * k * 12), (mid[0], mid[1] + d * 6 + d * k * 12),
                         (mid[0] + 14, mid[1] - d * 6 + d * k * 12)] for k in range(2)]
            if a > 0.02:
                tint = np.array(MINT, np.float32) * (0.55 * a)
                region[:] = np.clip(region.astype(np.float32) + ramp * tint, 0, 255).astype(np.uint8)
            c = tuple(int(v * (0.25 + 0.75 * a)) for v in MINT)
            for poly in pts:
                cv2.polylines(out, [np.array(poly, np.int32)], False, c, 2, cv2.LINE_AA)

    def _hud(self, out, n_hands):
        text = f"{n_hands} hand{'s' if n_hands != 1 else ''}  |  {self.fps:4.1f} fps"
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), base = cv2.getTextSize(text, font, 0.5, 1)
        roi = out[8:8 + th + base + 10, 8:8 + tw + 16]
        cv2.addWeighted(np.full_like(roi, (28, 20, 20)), 0.7, roi, 0.3, 0, dst=roi)
        cv2.putText(out, text, (16, 12 + th), font, 0.5, (200, 210, 220), 1, cv2.LINE_AA)


# ---------------------------------------------------------------- scene cursor

def cursor_sprites(hands: list[Hand], twirls: dict, sx: float, sy: float, now: float,
                   cell_w: int, cell_h: int) -> Sprites | None:
    """Each hand as a glowing cursor in the scene (sx, sy: webcam px -> cells): a sparkle
    with a smooth fading trail on a pointing finger, a pose icon at the palm otherwise."""
    xs, ys, idx, cols, glows = [], [], [], [], []

    def add(x, y, ch, col, glow, bold=True):
        xs.append(x - 0.5)
        ys.append(y - 0.5)
        idx.append(ord(ch) - FIRST + (N_GLYPHS if bold else 0))
        cols.append(col)
        glows.append(glow)

    gold, mint = (60.0, 196.0, 255.0), (200.0, 255.0, 150.0)
    for hand in hands:
        if hand.pose == "point":
            det = twirls.get(hand.key)
            trail = det.trail[-28:] if det else []
            for i, (x, y) in enumerate(trail):
                k = (i + 1) / len(trail)
                c = tuple(v * (0.15 + 0.6 * k) for v in gold)
                add(x * sx, y * sy, "." if k < 0.6 else "+", c, tuple(v * 0.3 * k for v in c), False)
            x, y = hand.tip[0] * sx, hand.tip[1] * sy
            add(x, y, "*", (255.0, 250.0, 240.0), tuple(v * 1.2 for v in gold))
            for k in range(4):                         # tiny sparks orbiting the tip
                a = now * 5 + k * math.pi / 2
                add(x + 1.6 * math.cos(a), y + 0.9 * math.sin(a), "+" if k % 2 else ".",
                    tuple(v * 0.8 for v in mint), tuple(v * 0.25 for v in mint), False)
        else:
            ch, col = {"open": ("*", (255.0, 240.0, 232.0)), "fist": ("@", (90.0, 90.0, 255.0))}.get(
                hand.pose, ("o", (200.0, 200.0, 200.0)))
            x, y = hand.palm[0] * sx, hand.palm[1] * sy
            pulse = 0.75 + 0.25 * math.sin(now * 4)
            add(x, y, ch, col, tuple(v * 0.6 * pulse for v in col))
            for k in range(6):
                a = now * 1.5 + k * math.pi / 3
                add(x + 2.4 * math.cos(a), y + 1.3 * math.sin(a), ".", tuple(v * 0.45 for v in col),
                    (0.0, 0.0, 0.0), False)
    if not xs:
        return None
    return Sprites(np.array(xs, np.float32) * cell_w, np.array(ys, np.float32) * cell_h,
                   np.array(idx, np.intp), np.array(cols, np.float32), np.array(glows, np.float32))
