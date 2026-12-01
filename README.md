# ASCII Christmas

Decorate an ASCII-art Christmas tree with hand gestures. It uses MediaPipe hand tracking and OpenCV.

It opens two windows side by side:

- **Webcam**: your camera with the tracked hand skeleton, the current gesture and the twirl trail
- **ASCII Christmas**: starts black. Twirl a finger and the tree swirls into existence: its
  characters whirl in on a vortex and land from the ground up, while a night scene (crescent
  moon, twinkling stars, shooting stars, snowy hills with little pines) fades in around it.
  Keep twirling and the lights cascade down from the top.

Both windows open sized to fit your screen. You can resize either one freely, and the picture
scales to fill it while keeping its shape.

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
| Clap | A golden star pops onto the top with a flash, a shockwave and a burst of sparkles, and every light flares (once the tree stands). Clap again and it flips round |
| Snap your fingers | A present pops into being in a burst of glitter where you snapped and drops under the tree (once the tree stands) |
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
- The tree is a solid, shaded fir: bold ASCII needles (rows of `/` `\` strokes drooping outward
  and `^` tufts) over a filled green body, lit from the upper left, darker under each tier.
  Its lights cast soft coloured light onto the branches around them, and a gentle shimmer of
  light ripples across the needles.
- The tree sways gently, more in the wind while it's snowing.
- Once lit, the lights cycle every ~12 s between twinkle, chase, alternate and a rainbow wave.
- While you twirl, a spark races along the light string to each newly lit bulb.
- Everything fades smoothly rather than blinking: bulbs glow up as they're lit, tinsel shimmers,
  baubles swing and glint, candy-cane stripes cycle, and fairy sparkles fade in and out.
- The star is a solid, beveled 3D star whose facets catch a slowly moving light. It pops in with
  an elastic bounce while spinning into place, then breathes and wobbles gently. A sheen sweeps
  across it, glints flare on its tips, sparkles orbit it on a tilted ring, rays of light turn
  around it, a lens streak pulses, and magic dust drifts down onto the tree.
- Presents are solid wrapped 3D boxes (character cells with filled backgrounds) with a lit lid,
  a shaded side, patterned paper (stripes, gingham, dots or stars), a ribbon and a bow.
  They hop up where you snapped, fly in an arc under gravity trailing glitter, land with a puff
  of snow and bounce a couple of times before settling, stack on each other's lids (riding the
  one below if it's still moving), and now and then a glint runs along the ribbon or the bow wiggles.
- Snowflakes tumble in three layers of depth, drift with the wind and puff up when they land.

## Sound

Every gesture and animation has its own sound, synthesized when the app starts (no audio files):

- Winding up the twirl: rising glockenspiel notes. The tree then swirls in on a whoosh that
  circles between your speakers, sparkling more as it forms.
- Each tier locking in chimes a step higher, and the finished tree lands on a church-bell
  chord with sleigh bells and a soft boom.
- Each bulb plays a music-box note, high at the top of the tree and low at the bottom, so the
  lights cascade as a falling melody. Ornaments go *ting*, and a full tree gets a rising run.
- Clap: a pop, a fizz and a cascade of bells. A snap summons a present with a magic twinkle;
  it swooshes down and lands with a thud and a jingle, panned to where it lands.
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
- `--scene-size W H`: resolution the ASCII scene is drawn at, in pixels (default `1600 900`). The
  window itself can be any size.
- `--cell W H`: character cell size in pixels; smaller means more detail (default `8 14`, a 200×64 grid)
- `--font PATH`: use a different monospace `.ttf`/`.ttc` font
- `--mute`: start with the sound off; `--volume V`: sound volume from 0 to 1 (default `0.8`)

## Files

- `webcam_draw.py`: camera, hand tracking, the two windows and the main loop
- `gestures.py`: hand poses plus twirl, clap, snap and hold detection
- `window_fit.py`: makes the windows resizable on macOS (OpenCV's Cocoa windows don't scale
  their picture on their own)
- `xmas_scene.py`: the scenery, tree, lights, ornaments, star, presents, snow and their animations
- `sfx.py`: the synthesized sound effects and the audio mixer
- `ascii_render.py`: the font glyph atlas, grid rendering, free-moving glyph sprites, the glow and the tree sway
