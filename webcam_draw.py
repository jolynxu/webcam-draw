"""ASCII Christmas tree you decorate with hand gestures.

Two windows: "Webcam" shows the camera with the tracked hands drawn on it, and
"ASCII Christmas" starts black. Twirl a finger and the tree swirls into existence. The
scene is seen from slightly above; move a hand towards an edge of the webcam picture and
the camera gently orbits that way.

Gestures
--------
  Twirl your index finger in circles  -> the tree swirls in, then lights cascade down it
  Clap                                -> pop a glowing star on top
  Snap your fingers                   -> a present pops in and drops under the tree
  Open palm                           -> make it snow
  Fist, held ~1 s                     -> the tree swirls away (reset)
  Hand near an edge of the picture    -> the camera looks around

Keys
----
  q / Esc   quit
  r         reset
  s         save a screenshot to ./screenshots/
  m         sound on/off
  c         camera look-around on/off
  l x p n   twirl +25% (grows the tree, then lights) / star / present / snow on-off
"""

from __future__ import annotations

import argparse
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

from ascii_render import GlyphAtlas, Grid, compose, merge_sprites
from camera import edge_target
from gestures import ClapDetector, Hand, HoldTimer, SnapDetector, TwirlDetector, hands_from_result
from hand_overlay import HandOverlay, cursor_sprites
from sfx import Sfx
from window_fit import WindowSizer, fit
from xmas_scene import Scene, rgb

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "hand_landmarker.task"
SAVE_DIR = ROOT / "screenshots"

POSE_HINT = {
    "point": "pointing - twirl it!",
    "open": "open palm - snowing",
    "fist": "fist - hold to reset",
    "other": "hand - snap for a present",
}
SCENE_WINDOW = "ASCII Christmas"
WEBCAM_WINDOW = "Webcam"
HELP = ("twirl finger: grow tree, then lights   clap: star   snap: present   open palm: snow   fist: reset   "
        "hand to an edge: look around   |   [r]eset [c]amera [m]ute [s]ave [q]uit")


def ensure_model() -> Path:
    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading hand model to {MODEL_PATH} ...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH


def bar(v: float, n: int = 10) -> str:
    k = int(round(max(0.0, min(1.0, v)) * n))
    return "#" * k + "-" * (n - k)


def draw_status(grid: Grid, scene: Scene, hands: list[Hand], fist_left: float | None) -> None:
    r = grid.rows - 1
    black = (2.0, 2.0, 2.0)
    grid.text(r, 0, " " * grid.cols, (0, 0, 0), opaque_spaces=True, bg=black)
    if fist_left is not None:
        text = f"keep holding your fist to clear the tree... {fist_left:.1f}s"
        grid.text(r, 1, text, rgb(255, 120, 120))
        return
    gesture = " / ".join(sorted({POSE_HINT[h.pose] for h in hands})) or "show your hands"
    stage = (f"tree [{bar(scene.build)}]" if scene.build < 1 or scene.dismantling
             else f"lights [{bar(scene.progress)}]")
    text = (f"{stage}  snow [{bar(scene.snow_level)}]  "
            f"presents {len(scene.presents)}/{scene.MAX_PRESENTS}  |  {gesture}")
    grid.text(r, 1, text[: grid.cols - 2], rgb(215, 215, 215))
    grid.text(r - 1, 0, " " * grid.cols, (0, 0, 0), opaque_spaces=True, bg=black)
    grid.text(r - 1, 1, HELP[: grid.cols - 2], rgb(120, 130, 150))


def main() -> None:
    parser = argparse.ArgumentParser(description="Decorate an ASCII Christmas tree with hand gestures.")
    parser.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--scene-size", type=int, nargs=2, default=(1600, 900), metavar=("W", "H"),
                        help="ASCII window size in pixels (default 1600 900)")
    parser.add_argument("--cell", type=int, nargs=2, default=(8, 14), metavar=("W", "H"),
                        help="character cell size in pixels; smaller = more detail (default 8 14)")
    parser.add_argument("--font", help="path to a monospace .ttf/.ttc font (default: Menlo / SF Mono / DejaVu)")
    parser.add_argument("--mute", action="store_true", help="start with sound off")
    parser.add_argument("--volume", type=float, default=0.8, help="sound volume 0..1 (default 0.8)")
    args = parser.parse_args()

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(ensure_model())),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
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
    cw, ch = args.cell
    rows, cols = args.scene_size[1] // ch, args.scene_size[0] // cw
    sx, sy = cols / w, rows / h            # webcam pixels -> scene cells
    atlas = GlyphAtlas(cw, ch, args.font)
    print(f"Scene: {cols}x{rows} characters, font: {atlas.font_name}")
    scene = Scene(rows, cols)
    sfx = Sfx(volume=args.volume)
    if args.mute:
        sfx.toggle_mute()
    grid = Grid(rows, cols)

    twirls: dict[str, TwirlDetector] = {}
    clap = ClapDetector()
    snaps: dict[str, SnapDetector] = {}
    snapped: dict[str, float] = {}      # when each hand last snapped (for the webcam label)
    sizer = WindowSizer()
    overlay = HandOverlay()
    steering = True                      # hands near the edges move the camera
    fist_hold = HoldTimer(1.2)
    start = prev = time.monotonic()
    last_ts = -1

    # Lay the two windows out side by side so they fit on the screen. Both can be
    # resized freely afterwards; each frame is fitted to whatever size they are.
    scene_px = (cols * cw, rows * ch)
    cam_size, scene_win = (w // 2, h // 2), scene_px
    screen = sizer.screen_size()
    if screen:
        sw, sh = screen
        cam_w = int(sw * 0.28)
        cam_size = (cam_w, cam_w * h // w)
        avail_w, avail_h = sw - cam_w - 12, sh - 40
        k = min(1.0, avail_w / scene_px[0], avail_h / scene_px[1])
        scene_win = (int(scene_px[0] * k), int(scene_px[1] * k))
    cv2.namedWindow(WEBCAM_WINDOW, cv2.WINDOW_NORMAL)
    cv2.namedWindow(SCENE_WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WEBCAM_WINDOW, *cam_size)
    cv2.resizeWindow(SCENE_WINDOW, *scene_win)
    cv2.moveWindow(WEBCAM_WINDOW, 0, 40)
    cv2.moveWindow(SCENE_WINDOW, cam_size[0] + 12, 40)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)   # mirror so movement feels natural

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        ts = int((time.monotonic() - start) * 1000)
        if ts <= last_ts:
            ts = last_ts + 1
        last_ts = ts
        result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame), ts)

        now = time.monotonic()
        dt = min(0.1, now - prev)
        prev = now
        hands = hands_from_result(result, w, h)

        # Gestures -> scene events.
        seen = set()
        for hand in hands:
            seen.add(hand.key)
            gain = twirls.setdefault(hand.key, TwirlDetector()).update(now, hand)
            if gain:
                scene.add_twirl(gain, twirls[hand.key].direction)
        for key, det in twirls.items():
            if key not in seen:
                det.reset()
        for hand in hands:
            if snaps.setdefault(hand.key, SnapDetector()).update(now, hand):
                snapped[hand.key] = now
                scene.spawn_present((hand.thumb[0] + hand.middle[0]) / 2 * sx)
        for key, det in snaps.items():
            if key not in seen:
                det.update(now, None)
        if clap.update(now, hands):
            scene.pop_star()
        if any(hd.pose == "open" for hd in hands):
            scene.snow(dt)
        if fist_hold.update(now, bool(hands) and all(hd.pose == "fist" for hd in hands)):
            scene.dismantle()
        steer = edge_target([hd.palm for hd in hands], w, h) if steering else (0.0, 0.0)
        scene.set_camera_target(*steer)

        scene.update(now)
        for name, kw in scene.drain_events():
            sfx.handle(name, kw)
        sfx.set_wind(scene.snow_level)
        scene.draw(grid)
        fist_left = fist_hold.remaining(now)
        draw_status(grid, scene, hands, fist_left)
        sprites = merge_sprites(scene.sprites(cw, ch), cursor_sprites(hands, twirls, sx, sy, now, cw, ch))
        out = compose(atlas, grid, sprites=sprites, under=scene.backdrop(atlas), sway=scene.sway(cw, ch))
        building = scene.build < 1 or scene.dismantling
        cam = overlay.draw(frame, result, hands, twirls, snaps, snapped, now,
                           fist_progress=None if fist_left is None else 1 - fist_left / fist_hold.duration,
                           progress=scene.build if building else scene.progress,
                           progress_label="tree" if building else "lights", steer=steer)

        cv2.imshow(SCENE_WINDOW, fit(out, sizer.content_size(SCENE_WINDOW)))
        cv2.imshow(WEBCAM_WINDOW, fit(cam, sizer.content_size(WEBCAM_WINDOW)))
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("r"):
            scene.dismantle()
        elif key == ord("l"):
            scene.add_twirl(0.25)
        elif key == ord("x"):
            scene.pop_star()
        elif key == ord("p"):
            scene.spawn_present(scene.rng.uniform(0, cols))
        elif key == ord("n"):
            scene.toggle_snow()
        elif key == ord("c"):
            steering = not steering
            scene.toast("camera look-around on" if steering else "camera fixed")
        elif key == ord("m"):
            scene.toast("sound off" if sfx.toggle_mute() else "sound on")
        elif key == ord("s"):
            SAVE_DIR.mkdir(exist_ok=True)
            stamp = time.strftime("%Y%m%d-%H%M%S")
            cv2.imwrite(str(SAVE_DIR / f"xmas-{stamp}.png"), out)
            cv2.imwrite(str(SAVE_DIR / f"xmas-{stamp}-webcam.png"), cam)
            print(f"Saved screenshots/xmas-{stamp}.png and xmas-{stamp}-webcam.png")
        if any(cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1
               for win in (SCENE_WINDOW, WEBCAM_WINDOW)):
            break

    cap.release()
    landmarker.close()
    sfx.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
