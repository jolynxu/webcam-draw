# ASCII Christmas

Decorate an ASCII-art Christmas tree with hand gestures. It uses MediaPipe hand tracking and OpenCV.

It opens two windows side by side:

- **Webcam**: your camera with the tracked hand skeleton, the current gesture and the twirl trail
- **ASCII Christmas**: the tree, lights, star, presents and snow as coloured ASCII art on black

## Setup

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python webcam_draw.py
```

The first time it runs, it downloads the hand model (~8 MB) to `models/`.
On macOS, give your terminal camera access in System Settings → Privacy & Security → Camera.

## Gestures

| Gesture | Effect |
|---|---|
| Twirl your index finger in circles | Lights and tinsel wind around the tree from the top down, then ornaments appear (~3 circles to fully light it) |
| Clap | A glowing star pops onto the top with a burst of sparkles |
| Wave / move your hand | Presents drop in and land under the tree |
| Open palm | It starts snowing; snow piles up on the ground, the branches and the presents |
| Fist, held ~1 s | Reset to a bare tree |

Effects build up and stay until you reset.

## Keys

Keys work with either window focused. Closing either window quits.

`q`/`Esc` quit · `r` reset · `s` save both windows to `screenshots/`

Without gestures: `l` lights +25% · `x` star · `p` present · `n` snow on/off

Options: `--camera N`, `--width`, `--height`, `--cell W H` (character cell size in pixels, default `10 18`)

## Files

- `webcam_draw.py`: camera, hand tracking, the two windows and the main loop
- `gestures.py`: hand poses plus twirl, clap, motion and hold detection
- `xmas_scene.py`: the tree, lights, ornaments, star, presents and snow
- `ascii_render.py`: the glyph atlas, grid rendering and the glow
