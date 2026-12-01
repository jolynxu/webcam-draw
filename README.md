# ASCII Christmas

Decorate an ASCII-art Christmas tree with hand gestures. It uses MediaPipe hand tracking and OpenCV.

It opens two windows side by side:

- **Webcam**: your camera with the tracked hand skeleton, the current gesture and the twirl trail
- **ASCII Christmas**: starts black. Twirl a finger and the tree swirls into existence: its
  characters whirl in on a vortex and land from the ground up, while a night scene (crescent
  moon, twinkling stars, shooting stars, snowy hills with little pines) fades in around it.
  Keep twirling and the lights cascade down from the top.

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
| Twirl your index finger in circles | About half a circle sets the tree swirling into existence (~2.5 s, in the direction you twirl). Once it stands, keep twirling: lights, tinsel and ornaments cascade down from the top (~3 circles to fully light it) |
| Clap | A glowing star pops onto the top with a burst of sparkles (once the tree stands) |
| Wave / move your hand | Presents drop in and land under the tree (once the tree stands) |
| Open palm | It starts snowing; snow piles up on the ground, the branches and the presents |
| Fist, held ~1 s | The tree swirls back up and away, and the screen goes black again |

Effects build up and stay until you reset.

## Animations

- The tree forms from a whirlwind: every character flies in on its own spiral, as a glyph that
  moves pixel by pixel instead of hopping between cells. Rows land as spinning rings from the
  ground up, each tier flashes as it locks in, and the finished tree lands with a shockwave and a
  little wobble.
- The lights follow from the top down: each bulb pops with a few sparks, and ornaments drop onto
  their branches just behind them. When it's fully lit, a sparkle sweeps back up the string.
- The tree sways gently, more in the wind while it's snowing.
- Once lit, the lights cycle every ~12 s between twinkle, chase, alternate and a rainbow wave.
- While you twirl, a spark races along the light string to each newly lit bulb.
- Tinsel shimmers, baubles swing and glint, and candy canes flash.
- The star's rays turn, sparkles orbit it, and a lens flare pulses.
- Presents squash and bounce when they land, and their bows wiggle now and then.
- Snowflakes tumble in three layers of depth, drift with the wind and puff up when they land.

## Sound

Every gesture and animation has its own sound, synthesized when the app starts (no audio files):

- Winding up the twirl: rising glockenspiel notes. The tree then swirls in on a whoosh that
  circles between your speakers, sparkling more as it forms.
- Each tier locking in chimes a step higher, and the finished tree lands on a church-bell
  chord with sleigh bells and a soft boom.
- Each bulb plays a music-box note, high at the top of the tree and low at the bottom, so the
  lights cascade as a falling melody. Ornaments go *ting*, and a full tree gets a rising run.
- Clap: a pop, a fizz and a cascade of bells. Presents swoosh down and land with a thud and a
  jingle, panned to where they land.
- Snow starts with a wind chime over a soft wind that follows the snowfall. A shooting star
  glides across the speakers, and the reset whooshes everything away.

It uses `sounddevice`. Without it, or without an audio output, the app runs silently.

## Keys

Keys work with either window focused. Closing either window quits.

`q`/`Esc` quit · `r` reset · `m` sound on/off · `s` save both windows to `screenshots/`

Without gestures: `l` twirl +25% (the first press grows the tree, later ones add lights) · `x` star · `p` present · `n` snow on/off

Options:

- `--camera N`: which camera to use
- `--width`, `--height`: webcam capture size
- `--scene-size W H`: size of the ASCII window in pixels (default `1600 900`)
- `--cell W H`: character cell size in pixels; smaller means more detail (default `8 14`, a 200×64 grid)
- `--font PATH`: use a different monospace `.ttf`/`.ttc` font
- `--mute`: start with the sound off; `--volume V`: sound volume from 0 to 1 (default `0.8`)

## Files

- `webcam_draw.py`: camera, hand tracking, the two windows and the main loop
- `gestures.py`: hand poses plus twirl, clap, motion and hold detection
- `xmas_scene.py`: the scenery, tree, lights, ornaments, star, presents, snow and their animations
- `sfx.py`: the synthesized sound effects and the audio mixer
- `ascii_render.py`: the font glyph atlas, grid rendering, free-moving glyph sprites, the glow and the tree sway
