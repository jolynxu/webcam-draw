"""Camera capture and hand tracking on their own threads.

The render loop is far slower than the camera (it draws two windows), so if it also read
the camera and ran the hand model, gestures would be sampled at its rate, behind a queue of
stale frames. Here instead:

- a capture thread keeps only the newest camera frame (stale frames are dropped, so the
  picture is never behind),
- a tracking thread runs MediaPipe on every new frame and feeds the gesture detectors with
  each frame's capture time, at the camera's full rate,
- the render loop calls `poll()` for the latest snapshot and the gestures fired since.

Hands keep a stable id by following their position from frame to frame (MediaPipe's
Left/Right label can swap, especially as hands cross in a clap), their landmarks pass
through a One Euro filter (steady when still, no lag when moving fast), and a new pose
has to show in two frames running before it counts (motion blur misreads single frames).
"""

from __future__ import annotations

import itertools
import math
import threading
import time
from dataclasses import dataclass, field

import cv2
import mediapipe as mp
import numpy as np

from gestures import (ClapDetector, Hand, SnapDetector, TwirlDetector, classify_pose, fingers_up,
                      make_hand, palm_of)


class OneEuro:
    """One Euro filter over an array of points: a low-pass whose cutoff rises with speed."""

    def __init__(self, mincutoff: float = 1.4, beta: float = 5.0, dcutoff: float = 1.2):
        self.mincutoff, self.beta, self.dcutoff = mincutoff, beta, dcutoff
        self.x: np.ndarray | None = None
        self.dx: np.ndarray | None = None
        self.t = 0.0

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, t: float, x: np.ndarray) -> np.ndarray:
        if self.x is None:
            self.x, self.dx, self.t = x.copy(), np.zeros_like(x), t
            return x
        dt = max(1e-3, t - self.t)
        self.t = t
        self.dx += self._alpha(self.dcutoff, dt) * ((x - self.x) / dt - self.dx)
        speed = np.linalg.norm(self.dx, axis=-1, keepdims=True)
        self.x += self._alpha(self.mincutoff + self.beta * speed, dt) * (x - self.x)
        return self.x.copy()


@dataclass
class Track:
    id: str
    palm: tuple[float, float]           # normalised 0..1
    seen: float
    filt: OneEuro = field(default_factory=OneEuro)
    pose: str | None = None
    cand: str | None = None
    cand_n: int = 0

    def settle_pose(self, raw: str) -> str:
        """Debounce: a new pose takes over once it shows two frames running."""
        if self.pose is None or raw == self.pose:
            self.pose, self.cand, self.cand_n = raw, None, 0
            return self.pose
        if raw == self.cand:
            self.cand_n += 1
        else:
            self.cand, self.cand_n = raw, 1
        if self.cand_n >= 2:
            self.pose, self.cand, self.cand_n = raw, None, 0
        return self.pose


@dataclass
class Snapshot:
    """What the tracker saw last: everything the render loop draws from."""
    frame: np.ndarray                   # mirrored camera frame (BGR)
    t: float                            # its capture time
    hands: list[Hand]
    landmarks: list[np.ndarray]         # (21, 2) pixels each, filtered, matching `hands`
    trails: dict[str, list[tuple[float, float]]]
    armed: dict[str, bool]              # a snap is armed on this hand
    snapped: dict[str, float]           # when each hand last snapped
    fps: float                          # tracking rate


class HandTracker:
    TRACK_TTL = 0.5         # a hand unseen this long is gone (its gestures are dropped)
    MATCH_DIST = 0.3        # how far (fraction of the width) a hand may move between sightings

    def __init__(self, cap: cv2.VideoCapture, landmarker, size: tuple[int, int]):
        self.cap, self.landmarker = cap, landmarker
        self.w, self.h = size
        self.cond = threading.Condition()
        self.lock = threading.Lock()
        self.latest: tuple[np.ndarray, float] | None = None
        self.seq = 0
        self.running = True
        self.failed = False
        self.snapshot: Snapshot | None = None
        self.events: list[tuple] = []
        self.tracks: dict[str, Track] = {}
        self.ids = itertools.count(1)
        self.twirls: dict[str, TwirlDetector] = {}
        self.snaps: dict[str, SnapDetector] = {}
        self.snapped: dict[str, float] = {}
        self.clap = ClapDetector()
        self.fps = 30.0
        self.t0 = time.monotonic()
        self.last_ts = -1
        self.threads = [threading.Thread(target=self._capture, daemon=True),
                        threading.Thread(target=self._track, daemon=True)]
        for th in self.threads:
            th.start()

    # ------------------------------------------------------------ threads

    def _capture(self) -> None:
        while self.running:
            ok, frame = self.cap.read()
            t = time.monotonic()
            with self.cond:
                if not ok:
                    self.failed = True
                    self.cond.notify_all()
                    return
                self.latest = (frame, t)
                self.seq += 1
                self.cond.notify_all()

    def _track(self) -> None:
        done = 0
        prev_t = None
        while self.running:
            with self.cond:
                self.cond.wait_for(lambda: self.seq != done or not self.running or self.failed, 0.5)
                if not self.running or self.failed:
                    return
                if self.seq == done:
                    continue
                frame, t = self.latest
                done = self.seq
            if prev_t is not None and t > prev_t:
                self.fps += (1.0 / (t - prev_t) - self.fps) * 0.1
            prev_t = t
            self._process(frame, t)

    # ------------------------------------------------------------ per frame

    def _process(self, frame: np.ndarray, t: float) -> None:
        frame = cv2.flip(frame, 1)                       # mirror so movement feels natural
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        ts = max(self.last_ts + 1, int((t - self.t0) * 1000))
        self.last_ts = ts
        result = self.landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
        w, h = self.w, self.h
        raw = [np.array([(p.x, p.y) for p in lm], np.float64) for lm in result.hand_landmarks]

        # Follow each hand by where it is, not by MediaPipe's Left/Right label.
        live = [tr for tr in self.tracks.values() if t - tr.seen < self.TRACK_TTL]
        palms = [np.array(palm_of(r * (w, h))) / (w, h) for r in raw]
        assign: dict[int, Track] = {}
        best = None
        for perm in itertools.permutations(range(len(live)), min(len(live), len(raw))):
            pairs = [(d, k) for d, k in enumerate(perm)]
            cost = sum(math.dist(palms[d], live[k].palm) for d, k in pairs)
            if all(math.dist(palms[d], live[k].palm) < self.MATCH_DIST for d, k in pairs) and \
                    (best is None or cost < best[0]):
                best = (cost, pairs)
        if best:
            for d, k in best[1]:
                assign[d] = live[k]
        hands, lms = [], []
        for d, r in enumerate(raw):
            tr = assign.get(d)
            if tr is None:
                tr = Track(f"h{next(self.ids)}", tuple(palms[d]), t)
                self.tracks[tr.id] = tr
            tr.palm, tr.seen = tuple(palms[d]), t
            P = tr.filt(t, r) * (w, h)
            pose = tr.settle_pose(classify_pose(fingers_up(r * (w, h))))
            hands.append(make_hand(tr.id, pose, P))
            lms.append(P.astype(np.float32))
        for tid in [k for k, tr in self.tracks.items() if t - tr.seen >= self.TRACK_TTL]:
            del self.tracks[tid]
            self.twirls.pop(tid, None)
            self.snaps.pop(tid, None)

        # Gestures, at the camera's rate and with its timestamps.
        events = []
        by_id = {hd.key: hd for hd in hands}
        for tid in self.tracks:
            hand = by_id.get(tid)
            det = self.twirls.setdefault(tid, TwirlDetector())
            gain = det.update(t, hand)
            if gain:
                events.append(("twirl", gain, det.direction))
            if self.snaps.setdefault(tid, SnapDetector()).update(t, hand):
                self.snapped[tid] = t
                events.append(("snap", (hand.thumb[0] + hand.middle[0]) / 2))
        if self.clap.update(t, hands):
            events.append(("clap",))

        snap = Snapshot(frame, t, hands, lms,
                        {k: d.trail for k, d in self.twirls.items()},
                        {k: d.armed for k, d in self.snaps.items()},
                        dict(self.snapped), self.fps)
        with self.lock:
            self.snapshot = snap
            self.events.extend(events)

    # ------------------------------------------------------------ render side

    def poll(self) -> tuple[Snapshot | None, list[tuple]]:
        """The latest snapshot, and the gestures fired since the last poll."""
        with self.lock:
            ev, self.events = self.events, []
            return self.snapshot, ev

    def close(self) -> None:
        self.running = False
        with self.cond:
            self.cond.notify_all()
        for th in self.threads:
            th.join(timeout=1.0)
