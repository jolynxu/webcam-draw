"""Air drawing with your webcam.

Gestures
--------
  Index finger up only        -> draw
  Index + middle fingers up   -> move without drawing; hover the toolbar to pick a tool
  Open palm (all 5 fingers)   -> clear the canvas (hold for ~1 s)
  Anything else               -> pause

Keys
----
  q / Esc   quit
  c         clear canvas
  s         save drawing to ./drawings/
  + / -     brush size up / down
"""

from __future__ import annotations

import argparse
import math
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "hand_landmarker.task"
SAVE_DIR = ROOT / "drawings"

# Landmark indices (MediaPipe hand model)
WRIST = 0
THUMB_TIP, THUMB_IP = 4, 3
FINGER_TIPS = (8, 12, 16, 20)   # index, middle, ring, pinky
FINGER_PIPS = (6, 10, 14, 18)
INDEX_MCP, PINKY_MCP = 5, 17

TOOLBAR_H = 70
ERASER = "eraser"
CLEAR = "clear"


@dataclass
class Tool:
    name: str
    color: tuple[int, int, int] | None  # BGR; None for non-colour tools
    x0: int = 0
    x1: int = 0


TOOLS = [
    Tool("red", (40, 40, 230)),
    Tool("orange", (0, 140, 255)),
    Tool("yellow", (0, 220, 255)),
    Tool("green", (60, 200, 60)),
    Tool("blue", (230, 120, 30)),
    Tool("purple", (200, 60, 160)),
    Tool("white", (255, 255, 255)),
    Tool(ERASER, None),
    Tool(CLEAR, None),
]


def ensure_model() -> Path:
    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading hand model to {MODEL_PATH} ...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH


def layout_toolbar(width: int) -> None:
    slot = width // len(TOOLS)
    for i, tool in enumerate(TOOLS):
        tool.x0, tool.x1 = i * slot, (i + 1) * slot


def draw_toolbar(img: np.ndarray, active: Tool, hover: Tool | None) -> None:
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (img.shape[1], TOOLBAR_H), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)
    pad = 8
    for tool in TOOLS:
        x0, x1 = tool.x0 + pad, tool.x1 - pad
        y0, y1 = pad, TOOLBAR_H - pad
        if tool.color is not None:
            cv2.rectangle(img, (x0, y0), (x1, y1), tool.color, -1)
        else:
            cv2.rectangle(img, (x0, y0), (x1, y1), (90, 90, 90), -1)
            label = "ERASE" if tool.name == ERASER else "CLEAR"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.putText(img, label, ((x0 + x1 - tw) // 2, (y0 + y1 + th) // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        if tool is active:
            cv2.rectangle(img, (x0 - 4, y0 - 4), (x1 + 4, y1 + 4), (255, 255, 255), 3)
        elif tool is hover:
            cv2.rectangle(img, (x0 - 2, y0 - 2), (x1 + 2, y1 + 2), (180, 180, 180), 2)


def tool_at(x: int) -> Tool | None:
    for tool in TOOLS:
        if tool.x0 <= x < tool.x1:
            return tool
    return None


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


def merge_canvas(frame: np.ndarray, canvas: np.ndarray) -> np.ndarray:
    mask = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY) > 0
    out = frame.copy()
    out[mask] = canvas[mask]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw in the air with your webcam.")
    parser.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--smoothing", type=float, default=0.5,
                        help="0 = raw fingertip, closer to 1 = smoother but laggier")
    args = parser.parse_args()

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(ensure_model())),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.5,
    )
    landmarker = vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit(
            "Could not read from the webcam. On macOS, grant camera access to your "
            "terminal in System Settings > Privacy & Security > Camera."
        )

    h, w = frame.shape[:2]
    layout_toolbar(w)
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    active = TOOLS[0]
    brush = 8
    eraser_size = 50
    smooth_pt: tuple[float, float] | None = None
    prev_pt: tuple[int, int] | None = None
    palm_since: float | None = None
    start = time.monotonic()
    last_ts = -1

    window = "Webcam Draw"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)  # mirror so movement feels natural

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        ts = int((time.monotonic() - start) * 1000)
        if ts <= last_ts:
            ts = last_ts + 1
        last_ts = ts
        result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)

        mode = "no hand"
        hover = None
        cursor = None

        if result.hand_landmarks:
            lm = result.hand_landmarks[0]
            up = fingers_up(lm)

            raw = (lm[8].x * w, lm[8].y * h)
            if smooth_pt is None:
                smooth_pt = raw
            else:
                a = args.smoothing
                smooth_pt = (a * smooth_pt[0] + (1 - a) * raw[0],
                             a * smooth_pt[1] + (1 - a) * raw[1])
            cursor = (int(smooth_pt[0]), int(smooth_pt[1]))

            thumb, index, middle, ring, pinky = up
            if all(up):
                mode = "open palm"
                palm_since = palm_since or time.monotonic()
                prev_pt = None
                if time.monotonic() - palm_since > 1.0:
                    canvas[:] = 0
                    palm_since = None
            else:
                palm_since = None
                if index and middle and not ring and not pinky:
                    mode = "select"
                    prev_pt = None
                    if cursor[1] < TOOLBAR_H:
                        hover = tool_at(cursor[0])
                        if hover is not None:
                            if hover.name == CLEAR:
                                canvas[:] = 0
                            else:
                                active = hover
                elif index and not middle and not ring and not pinky:
                    mode = "draw"
                    if cursor[1] >= TOOLBAR_H:
                        if prev_pt is None:
                            prev_pt = cursor
                        if active.name == ERASER:
                            cv2.line(canvas, prev_pt, cursor, (0, 0, 0), eraser_size)
                        else:
                            cv2.line(canvas, prev_pt, cursor, active.color, brush, cv2.LINE_AA)
                        prev_pt = cursor
                    else:
                        prev_pt = None
                else:
                    mode = "paused"
                    prev_pt = None
        else:
            smooth_pt = None
            prev_pt = None
            palm_since = None

        out = merge_canvas(frame, canvas)
        draw_toolbar(out, active, hover)

        if cursor is not None:
            if active.name == ERASER:
                cv2.circle(out, cursor, eraser_size // 2, (255, 255, 255), 2)
            else:
                color = active.color if mode == "draw" else (255, 255, 255)
                cv2.circle(out, cursor, max(brush // 2, 4), color, -1 if mode == "draw" else 2)

        status = f"mode: {mode}   tool: {active.name}   brush: {brush}px   [c]lear [s]ave [+/-] size [q]uit"
        if palm_since is not None:
            status = f"hold open palm to clear... {max(0.0, 1.0 - (time.monotonic() - palm_since)):.1f}s"
        cv2.rectangle(out, (0, h - 34), (w, h), (30, 30, 30), -1)
        cv2.putText(out, status, (12, h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (240, 240, 240), 1, cv2.LINE_AA)

        cv2.imshow(window, out)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("c"):
            canvas[:] = 0
        elif key in (ord("+"), ord("=")):
            brush = min(brush + 2, 60)
        elif key in (ord("-"), ord("_")):
            brush = max(brush - 2, 2)
        elif key == ord("s"):
            SAVE_DIR.mkdir(exist_ok=True)
            stamp = time.strftime("%Y%m%d-%H%M%S")
            cv2.imwrite(str(SAVE_DIR / f"drawing-{stamp}.png"), canvas)
            cv2.imwrite(str(SAVE_DIR / f"drawing-{stamp}-overlay.png"), out)
            print(f"Saved drawings/drawing-{stamp}.png")
        if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    landmarker.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
