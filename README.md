# ASCII Christmas

Decorate an ASCII-art Christmas tree with hand gestures. It uses MediaPipe hand tracking and OpenCV.

It opens two windows side by side:

- **Webcam**: your camera with the tracked hand skeleton, the current gesture and the twirl trail
- **ASCII Christmas**: the tree, lights, star, presents and snow as coloured ASCII art in a night
  scene with a crescent moon, twinkling stars, shooting stars and snowy hills with little pines

The art is drawn with a real monospace font (Menlo on macOS, else SF Mono or DejaVu Sans Mono)
through Pillow. If none of those fonts exists, it falls back to OpenCV's built-in font.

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

## Animations

- The tree sways gently, more in the wind while it's snowing.
- Once lit, the lights cycle every ~12 s between twinkle, chase, alternate and a rainbow wave.
- While you twirl, a spark races along the light string to each newly lit bulb.
- Tinsel shimmers, baubles swing and glint, and candy canes flash.
- The star's rays turn, sparkles orbit it, and a lens flare pulses.
- Presents squash and bounce when they land, and their bows wiggle now and then.
- Snowflakes tumble in three layers of depth, drift with the wind and puff up when they land.

## Keys

Keys work with either window focused. Closing either window quits.

`q`/`Esc` quit · `r` reset · `s` save both windows to `screenshots/`

Without gestures: `l` lights +25% · `x` star · `p` present · `n` snow on/off

Options:

- `--camera N`: which camera to use
- `--width`, `--height`: webcam capture size
- `--scene-size W H`: size of the ASCII window in pixels (default `1600 900`)
- `--cell W H`: character cell size in pixels; smaller means more detail (default `8 14`, a 200×64 grid)
- `--font PATH`: use a different monospace `.ttf`/`.ttc` font

## Files

- `webcam_draw.py`: camera, hand tracking, the two windows and the main loop
- `gestures.py`: hand poses plus twirl, clap, motion and hold detection
- `xmas_scene.py`: the scenery, tree, lights, ornaments, star, presents, snow and their animations
- `ascii_render.py`: the font glyph atlas, grid rendering, the glow and the tree sway
