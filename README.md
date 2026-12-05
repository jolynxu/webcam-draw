# ASCII Christmas

Decorate an ASCII-art Christmas tree with hand gestures. It uses MediaPipe hand tracking and OpenCV.

It opens two windows side by side:

- **Webcam**: your camera with a glowing skeleton on each tracked hand (one colour per finger),
  a badge naming the gesture, and live feedback for each gesture
- **ASCII Christmas**: starts black. Twirl a finger and the tree swirls into existence: its
  characters whirl in on a 3D vortex and land from the ground up, while a night scene fades in
  around it. Keep twirling and the lights cascade down from the top. The tree turns slowly on
  its own, and twirling spins it faster.

The scene is seen from slightly above. The tree is a real 3D model drawn in ASCII, standing on
a moonlit snowy plain that stretches away to a mountain range, with little pines, a sled track,
a crescent moon, twinkling stars and the odd shooting star. Move a hand towards an edge of the
webcam picture and the camera gently orbits that way: the tree turns and the world slides
past with parallax.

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
| Twirl your index finger in circles | About half a circle sets the tree swirling into existence (~2.5 s, in the direction you twirl). Once it stands, keep twirling: lights, tinsel and ornaments cascade down from the top (~3 circles to fully light it), and the tree spins faster in the direction you twirl, then coasts back to a slow turn |
| Clap | A golden star pops onto the top with a flash, a shockwave and a burst of sparkles, and every light flares (once the tree stands). Clap again and it flips round |
| Snap your fingers | Santa flies over in his sleigh, pulled by eight reindeer, and drops a present that falls under the tree near where you snapped (once the tree stands) |
| Open palm | It starts snowing; snow piles up on the ground, the branches and the presents |
| Fist, held 3.5 s | The tree spins up and swirls back up and away, and the screen goes black again |
| Hand near an edge of the webcam picture | The camera looks around: left/right orbits round the tree, up/down tilts the view. The middle of the picture is a dead zone, so the other gestures don't move it. With no hand near an edge it drifts back |

Effects build up and stay until you reset.

Hand tracking runs on its own threads at the camera's full frame rate, separate from
drawing, and always works on the newest frame, so fast moves like claps and quick twirls are
caught without lag. Hands are followed by position, so they keep their identity when they
cross. Their landmarks are smoothed without slowing fast moves, and a pose misread for a
single blurry frame, or a hand lost for a moment, doesn't break a twirl or a held fist.
The webcam window shows both rates: tracking fps and drawing fps.

The webcam window shows what it sees: a twirling finger leaves a golden comet trail, with a
ring round the fingertip filling up as the tree grows (then as it lights up). An armed snap
pulses between thumb and middle finger and bursts when it fires. A held fist shows a countdown
ring, and an open palm swirls snowflakes. The bands along the edges light up while your hand
is steering the camera. In the scene, your fingertip is a glowing sparkle with a trail.

## Animations

- The tree forms from a whirlwind that gathers pace: every character flies in on its own 3D
  spiral round the trunk, as a glyph that moves pixel by pixel instead of hopping between
  cells. Rows land as spinning rings from the ground up on a tree that is already turning. As
  each tier locks in, a band of light runs round its hem from the front to the back and sparks
  fly off it with the spin. The finished tree lands with a shockwave rolling out across the
  snow and a little wobble, then slows to its idle turn.
- The tree turns like a turntable, about once every 45 seconds. The light stays put while the
  branches move through it, so the lit side is always upper left. Twirling spins it faster
  (with momentum: twirl the other way to slow it or reverse it), and it coasts back down.
  Torn down, it spins up faster and faster and flings its characters away.
- The lights follow from the top down: each bulb pops with a few sparks, and ornaments drop onto
  their branches just behind them. When it's fully lit, a sparkle sweeps back up the string.
- The tree is a natural 3D fir: about twenty loose whorls of drooping boughs, with smaller ones
  between them. Each bough is a flat spray of needles that arcs out and down and lifts at the
  tip, with branchlets in a herringbone and ragged edges, over a shadowed inner crown. Its body
  is shaded per pixel under the characters: deep greens lit from the upper left with a cool
  moonlit rim, darker deep in the crown and in the crevices between boughs, with a soft, ragged
  outline. Every character comes from the bough in front of it: thin strokes along its stem
  and branchlets as seen on screen, and short needle marks. They are densest where the light
  falls, and each bough is a slightly different green. Its lights cast soft coloured light
  onto the branches around them, and a gentle shimmer of light ripples across the needles.
- Lights, tinsel and ornaments wrap all the way round the tree and turn with it. They fade in
  and out smoothly as they come round the edge, and the ones on the far side glow faintly
  through the branches. Each bulb's glow glides with it rather than stepping from character
  to character, and when the tree spins fast the bulbs streak. Baubles swing on their hooks
  when the spin changes and lean outwards while it spins.
- The tree sways gently, more in the wind while it's snowing.
- Once lit, the lights cycle every ~12 s between twinkle, chase, alternate and a rainbow wave.
- While you twirl, a spark races along the light string to each newly lit bulb.
- Everything fades smoothly rather than blinking: bulbs glow up as they're lit, tinsel shimmers,
  baubles swing and glint, candy-cane stripes cycle, and fairy sparkles fade in and out.
- The star is a solid, beveled 3D star whose facets catch a slowly moving light. It pops in with
  an elastic bounce while spinning into place, then breathes and wobbles gently. It turns with
  the tree (a bright sliver edge-on), and spun fast it throws sparks off its tips. A sheen sweeps
  across it, glints flare on its tips, sparkles orbit it on a tilted ring, rays of light turn
  around it, a lens streak pulses, and magic dust drifts down onto the tree.
- Santa delivers the presents. A snap calls his sleigh: it flies in high across the sky from
  the far side, pulled by eight reindeer galloping in pairs with jingling harness bells, and
  trails stardust off its runners. It swoops down over the spot and drops the present, then
  flies off the other side. Snap again while it's in the air and it drops that present on the
  same pass, if it hasn't flown past the spot yet; otherwise it comes round again.
- Presents are solid wrapped 3D boxes (character cells with filled backgrounds) with a lit lid,
  a shaded side, patterned paper (stripes, gingham, dots or stars), a ribbon and a bow.
  They fall from the sleigh in an arc under gravity, trailing glitter, their shadow
  gathering on the snow below. They land with a squash and a ring of snow dust, and bounce a
  couple of times before settling, stack on each other's lids (riding the
  one below if it's still moving), and now and then a glint runs along the ribbon or the bow wiggles.
  They go either side of the tub, in a front row or (small ones) a row behind the tree, which
  hides them partly.
- Snowflakes tumble in three layers of depth, drift with the wind and puff up where they land
  on the plain, near or far. Fresh snow slowly whitens the ground, and settles on the branch
  tips first, leaving the tree green underneath. A spinning tree drags the air round with it,
  so the flakes swirl past it, and spinning it hard flings the snow off its branches.

## Sound

Every gesture and animation has its own sound, synthesized when the app starts (no audio files):

- Winding up the twirl: rising glockenspiel notes. The tree then swirls in on a whoosh that
  circles between your speakers, sparkling more as it forms.
- Each tier locking in chimes a step higher, and the finished tree lands on a church-bell
  chord with sleigh bells and a soft boom.
- Each bulb plays a music-box note, high at the top of the tree and low at the bottom, so the
  lights cascade as a falling melody. Ornaments go *ting*, and a full tree gets a rising run.
- Clap: a pop, a fizz and a cascade of bells. A snap brings Santa's sleigh across your
  speakers with sleigh bells on every stride and soft hoofbeats. Each present leaves the sack
  with a magic twinkle and lands with a thud and a jingle, panned to where it lands.
- Snow starts with a wind chime over a soft wind that follows the snowfall. A shooting star
  glides across the speakers, and the reset whooshes everything away.

It uses `sounddevice`. Without it, or without an audio output, the app runs silently.

## Keys

Keys work with either window focused. Closing either window quits.

`q`/`Esc` quit · `r` reset · `c` camera look-around on/off · `m` sound on/off · `s` save both windows to `screenshots/`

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
- `tracking.py`: camera capture and hand tracking on their own threads (stable hand ids, landmark smoothing, pose debouncing), feeding the gesture detectors at the camera's frame rate
- `gestures.py`: hand poses plus twirl, clap, snap and hold detection
- `hand_overlay.py`: how the hands are drawn (the webcam overlay, and the cursor in the scene)
- `camera.py`: the orbiting, slightly overhead camera, and steering it from the hand's position
- `tree3d.py`: the 3D tree model and how it's drawn (turned, lit and z-buffered at sub-cell resolution into a smooth body and the characters on it)
- `window_fit.py`: makes the windows resizable on macOS (OpenCV's Cocoa windows don't scale
  their picture on their own)
- `xmas_scene.py`: the scenery, lights, ornaments, star, presents, snow and their animations
- `sfx.py`: the synthesized sound effects and the audio mixer
- `ascii_render.py`: the font glyph atlas, grid rendering over the backdrop and the tree's body, free-moving glyph sprites, the glow, the tree sway and the parallax shift
