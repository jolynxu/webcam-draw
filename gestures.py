"""Hand poses and gesture detectors built on MediaPipe hand landmarks.

The detectors run on the tracking thread (see tracking.py) at the camera's frame rate, with
each frame's capture time, so fast moves (claps, quick twirls) are sampled densely. They
tolerate the odd frame where MediaPipe loses a hand or misreads its pose in motion blur.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

# Landmark indices (MediaPipe hand model)
WRIST = 0
THUMB_TIP, THUMB_IP = 4, 3
INDEX_TIP = 8
MIDDLE_TIP = 12
FINGER_TIPS = (8, 12, 16, 20)   # index, middle, ring, pinky
FINGER_PIPS = (6, 10, 14, 18)
INDEX_MCP, MIDDLE_MCP, PINKY_MCP = 5, 9, 17


def fingers_up(P: np.ndarray) -> list[bool]:
    """Return [thumb, index, middle, ring, pinky] extended flags from the 21 landmarks
    (pixels, (21, 2)). Uses distance-from-wrist so it works regardless of hand rotation.
    """
    def d(a, b):
        return math.hypot(P[a, 0] - P[b, 0], P[a, 1] - P[b, 1])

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
    thumb: tuple[float, float] = (0.0, 0.0)    # thumb tip
    middle: tuple[float, float] = (0.0, 0.0)   # middle fingertip


def _dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def palm_of(P: np.ndarray) -> tuple[float, float]:
    """Palm centre: the mean of the wrist and three knuckles (pixels)."""
    k = P[[WRIST, INDEX_MCP, MIDDLE_MCP, PINKY_MCP]].mean(0)
    return float(k[0]), float(k[1])


def make_hand(key: str, pose: str, P: np.ndarray) -> Hand:
    """A Hand from its 21 landmarks in pixels (21, 2)."""
    def px(j):
        return float(P[j, 0]), float(P[j, 1])

    size = max(_dist(px(WRIST), px(MIDDLE_MCP)), 1.0)
    return Hand(key, pose, px(INDEX_TIP), palm_of(P), px(WRIST), size, px(THUMB_TIP), px(MIDDLE_TIP))


class TwirlDetector:
    """Turns circular index-finger motion into 'progress' (fraction of the tree to light)."""

    def __init__(self, window: float = 0.8, min_radius: float = 0.2, turns_for_full: float = 3.0,
                 grace: float = 0.3):
        self.window = window
        self.min_radius = min_radius
        self.turns_for_full = turns_for_full
        self.grace = grace            # a lost or misread hand this briefly doesn't break the loop
        self.hist: deque[tuple[float, float, float]] = deque()
        self.prev_angle: float | None = None
        self.trend = 0.0
        self.lost_at: float | None = None

    def reset(self) -> None:
        self.hist.clear()
        self.prev_angle = None
        self.trend = 0.0
        self.lost_at = None

    @property
    def trail(self) -> list[tuple[float, float]]:
        return [(x, y) for _, x, y in self.hist]

    @property
    def direction(self) -> int:
        """+1 if the finger is going round clockwise on screen, -1 if anticlockwise."""
        return 1 if self.trend >= 0 else -1

    def update(self, t: float, hand: Hand | None) -> float:
        if hand is None or hand.pose != "point":
            if self.lost_at is None:
                self.lost_at = t
            elif t - self.lost_at > self.grace:
                self.reset()
            return 0.0
        gap = self.lost_at is not None                 # back after a dropout: bridge it
        self.lost_at = None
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
        if math.hypot(dx, dy) < self.min_radius * hand.size or min(sx, sy) < 0.1 * hand.size:
            self.prev_angle = None
            return 0.0

        angle = math.atan2(dy, dx)
        if self.prev_angle is None:
            self.prev_angle = angle
            return 0.0
        d = (angle - self.prev_angle + math.pi) % (2 * math.pi) - math.pi
        self.prev_angle = angle
        if abs(d) > (2.6 if gap else 1.5):            # a jump, not a turn
            return 0.0
        self.trend = 0.8 * self.trend + 0.2 * d
        if d * self.trend <= 0:      # only count motion that keeps going the same way
            return 0.0
        return abs(d) / (2 * math.pi) / self.turns_for_full


class ClapDetector:
    """Two palms that were apart come together quickly."""

    def __init__(self, open_dist: float = 1.7, closed_dist: float = 1.15,
                 window: float = 0.6, cooldown: float = 0.7):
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

        # MediaPipe often drops one hand (or both) as the palms meet: if they were closing in
        # fast and close when it lost them, count that as a clap. A quick clap covers a hand
        # width or more per frame, so judge by where they were headed, not just the last gap.
        if (self.last_pair and t - self.last_pair[0] < 0.25 and len(self.hist) >= 2
                and was_open and t >= self.ready_at):
            (t0, d0), (t1, d1) = self.hist[-2], self.hist[-1]
            v = (d1 - d0) / max(1e-3, t1 - t0)                     # hand sizes / s (< 0: closing)
            if v < 0 and (d1 < 2.6 or d1 + v * (t - t1) * 1.5 < self.closed_dist):
                return self._fire(t)
        return False


class SnapDetector:
    """A finger snap: thumb and middle fingertip pressed together, then flicked apart in a
    split second while the middle finger slaps down into the palm.

    The slap (middle tip ending up closer to the wrist) is what tells a snap apart from
    just opening the hand. MediaPipe often loses the hand for a frame in the blur of a
    snap, so a missing hand keeps the detector armed for the short window."""

    def __init__(self, touch: float = 0.40, apart: float = 0.65, window: float = 0.22,
                 cooldown: float = 0.45):
        self.touch = touch            # thumb-middle distance (hand sizes) that counts as pressed
        self.apart = apart            # ...and as flicked apart
        self.window = window          # seconds from the last pressed frame to the flick
        self.cooldown = cooldown
        self.pressed_frames = 0
        self.armed_at: float | None = None
        self.arm_reach = 0.0          # middle tip -> wrist while pressed (hand sizes)
        self.ready_at = 0.0

    @property
    def armed(self) -> bool:
        return self.armed_at is not None

    def update(self, t: float, hand: Hand | None) -> bool:
        if self.armed_at is not None and t - self.armed_at > self.window:
            self.armed_at = None
        if hand is None:
            self.pressed_frames = 0
            return False
        gap = _dist(hand.thumb, hand.middle) / hand.size
        reach = _dist(hand.middle, hand.wrist) / hand.size
        if gap < self.touch:
            self.pressed_frames += 1
            if self.pressed_frames >= 2:              # held for a moment, not a passing touch
                self.armed_at, self.arm_reach = t, reach
            return False
        self.pressed_frames = 0
        if (self.armed_at is not None and gap > self.apart and reach < self.arm_reach * 0.9
                and t >= self.ready_at):
            self.armed_at = None
            self.ready_at = t + self.cooldown
            return True
        return False


class HoldTimer:
    """Fires once when a condition has been held for `duration` seconds."""

    def __init__(self, duration: float, grace: float = 0.4):
        self.duration = duration
        self.grace = grace            # a blip this short (a misread frame) doesn't restart it
        self.since: float | None = None
        self.fired = False
        self.last_active = -1e9

    def update(self, t: float, active: bool) -> bool:
        if not active:
            if t - self.last_active > self.grace:
                self.since = None
                self.fired = False
            return False
        self.last_active = t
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
