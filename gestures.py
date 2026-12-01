"""Hand poses and gesture detectors built on MediaPipe hand landmarks."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

# Landmark indices (MediaPipe hand model)
WRIST = 0
THUMB_TIP, THUMB_IP = 4, 3
INDEX_TIP = 8
FINGER_TIPS = (8, 12, 16, 20)   # index, middle, ring, pinky
FINGER_PIPS = (6, 10, 14, 18)
INDEX_MCP, MIDDLE_MCP, PINKY_MCP = 5, 9, 17


def fingers_up(lm) -> list[bool]:
    """Return [thumb, index, middle, ring, pinky] extended flags.

    Uses distance-from-wrist so it works regardless of hand rotation.
    """
    def d(a, b):
        return math.hypot(lm[a].x - lm[b].x, lm[a].y - lm[b].y)

    up = []
    # Thumb: tip farther from pinky base than the thumb IP joint is.
    up.append(d(THUMB_TIP, PINKY_MCP) > d(THUMB_IP, PINKY_MCP) * 1.1)
    for tip, pip in zip(FINGER_TIPS, FINGER_PIPS):
        up.append(d(tip, WRIST) > d(pip, WRIST) * 1.1)
    return up


def classify_pose(up: list[bool]) -> str:
    _thumb, index, middle, ring, pinky = up
    if index and middle and ring and pinky:
        return "open"
    if index and not middle and not ring and not pinky:
        return "point"
    if not (index or middle or ring or pinky):
        return "fist"
    return "other"


@dataclass
class Hand:
    key: str                       # stable-ish id (handedness label)
    pose: str                      # open / point / fist / other
    tip: tuple[float, float]       # index fingertip, pixels
    palm: tuple[float, float]      # palm centre, pixels
    wrist: tuple[float, float]
    size: float                    # wrist -> middle knuckle, pixels


def _dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def hands_from_result(result, w: int, h: int) -> list[Hand]:
    hands: list[Hand] = []
    seen: set[str] = set()
    for i, lm in enumerate(result.hand_landmarks):
        label = str(i)
        if result.handedness and i < len(result.handedness) and result.handedness[i]:
            label = result.handedness[i][0].category_name
        key = label if label not in seen else f"{label}{i}"
        seen.add(key)

        def px(j):
            return (lm[j].x * w, lm[j].y * h)

        knuckles = [px(WRIST), px(INDEX_MCP), px(MIDDLE_MCP), px(PINKY_MCP)]
        palm = (sum(p[0] for p in knuckles) / 4, sum(p[1] for p in knuckles) / 4)
        size = max(_dist(px(WRIST), px(MIDDLE_MCP)), 1.0)
        hands.append(Hand(key, classify_pose(fingers_up(lm)), px(INDEX_TIP), palm, px(WRIST), size))
    return hands


class TwirlDetector:
    """Turns circular index-finger motion into 'progress' (fraction of the tree to light)."""

    def __init__(self, window: float = 0.8, min_radius: float = 0.22, turns_for_full: float = 3.0):
        self.window = window
        self.min_radius = min_radius
        self.turns_for_full = turns_for_full
        self.hist: deque[tuple[float, float, float]] = deque()
        self.prev_angle: float | None = None
        self.trend = 0.0

    def reset(self) -> None:
        self.hist.clear()
        self.prev_angle = None
        self.trend = 0.0

    @property
    def trail(self) -> list[tuple[float, float]]:
        return [(x, y) for _, x, y in self.hist]

    @property
    def direction(self) -> int:
        """+1 if the finger is going round clockwise on screen, -1 if anticlockwise."""
        return 1 if self.trend >= 0 else -1

    def update(self, t: float, hand: Hand | None) -> float:
        if hand is None or hand.pose != "point":
            self.reset()
            return 0.0
        self.hist.append((t, *hand.tip))
        while self.hist and t - self.hist[0][0] > self.window:
            self.hist.popleft()
        if len(self.hist) < 5:
            return 0.0

        n = len(self.hist)
        cx = sum(p[1] for p in self.hist) / n
        cy = sum(p[2] for p in self.hist) / n
        sx = math.sqrt(sum((p[1] - cx) ** 2 for p in self.hist) / n)
        sy = math.sqrt(sum((p[2] - cy) ** 2 for p in self.hist) / n)
        dx, dy = hand.tip[0] - cx, hand.tip[1] - cy
        # Ignore jitter and straight-line motion: need a real loop.
        if math.hypot(dx, dy) < self.min_radius * hand.size or min(sx, sy) < 0.12 * hand.size:
            self.prev_angle = None
            return 0.0

        angle = math.atan2(dy, dx)
        if self.prev_angle is None:
            self.prev_angle = angle
            return 0.0
        d = (angle - self.prev_angle + math.pi) % (2 * math.pi) - math.pi
        self.prev_angle = angle
        if abs(d) > 1.5:
            return 0.0
        self.trend = 0.8 * self.trend + 0.2 * d
        if d * self.trend <= 0:      # only count motion that keeps going the same way
            return 0.0
        return abs(d) / (2 * math.pi) / self.turns_for_full


class ClapDetector:
    """Two palms that were apart come together quickly."""

    def __init__(self, open_dist: float = 2.0, closed_dist: float = 1.0,
                 window: float = 0.5, cooldown: float = 0.8):
        self.open_dist = open_dist
        self.closed_dist = closed_dist
        self.window = window
        self.cooldown = cooldown
        self.hist: deque[tuple[float, float]] = deque()
        self.last_pair: tuple[float, float] | None = None
        self.ready_at = 0.0

    def _fire(self, t: float) -> bool:
        self.hist.clear()
        self.last_pair = None
        self.ready_at = t + self.cooldown
        return True

    def update(self, t: float, hands: list[Hand]) -> bool:
        while self.hist and t - self.hist[0][0] > self.window:
            self.hist.popleft()
        was_open = any(d > self.open_dist for _, d in self.hist)

        if len(hands) >= 2:
            a, b = hands[0], hands[1]
            d = _dist(a.palm, b.palm) / ((a.size + b.size) / 2)
            self.hist.append((t, d))
            self.last_pair = (t, d)
            if d < self.closed_dist and was_open and t >= self.ready_at:
                return self._fire(t)
            return False

        # MediaPipe often drops one hand as the palms overlap: count that as a clap.
        if (self.last_pair and t - self.last_pair[0] < 0.2 and self.last_pair[1] < 2.2
                and len(self.hist) >= 2 and self.hist[-1][1] < self.hist[-2][1]   # was closing
                and was_open and t >= self.ready_at):
            return self._fire(t)
        return False


class MotionMeter:
    """Accumulates hand movement energy; each time it fills up, a present is earned."""

    def __init__(self, floor: float = 2.0, threshold: float = 5.0, decay: float = 0.5):
        self.floor = floor            # hand-sizes per second that count as "still"
        self.threshold = threshold
        self.decay = decay
        self.energy = 0.0
        self.prev: dict[str, tuple[float, float, float]] = {}

    @property
    def level(self) -> float:
        return min(1.0, self.energy / self.threshold)

    def update(self, t: float, dt: float, hands: list[Hand]) -> list[float]:
        """Return x positions (pixels) where presents should spawn."""
        spawned: list[float] = []
        self.energy = max(0.0, self.energy - self.decay * dt)
        current = {}
        for h in hands:
            current[h.key] = (t, *h.wrist)
            p = self.prev.get(h.key)
            if p is None or h.pose in ("point", "fist"):
                continue
            pdt = t - p[0]
            if pdt <= 0 or pdt > 0.2:
                continue
            speed = _dist(h.wrist, p[1:]) / h.size / pdt
            if speed > self.floor:
                self.energy += (speed - self.floor) * pdt
            if self.energy >= self.threshold:
                self.energy = 0.0
                spawned.append(h.palm[0])
        self.prev = current
        return spawned


class HoldTimer:
    """Fires once when a condition has been held for `duration` seconds."""

    def __init__(self, duration: float):
        self.duration = duration
        self.since: float | None = None
        self.fired = False

    def update(self, t: float, active: bool) -> bool:
        if not active:
            self.since = None
            self.fired = False
            return False
        if self.since is None:
            self.since = t
        if not self.fired and t - self.since >= self.duration:
            self.fired = True
            return True
        return False

    def remaining(self, t: float) -> float | None:
        if self.since is None or self.fired:
            return None
        return max(0.0, self.duration - (t - self.since))
