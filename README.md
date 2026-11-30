# Webcam Draw

Draw in the air with your index finger. It uses MediaPipe hand tracking and OpenCV.

## Setup

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python webcam_draw.py
```

The first time it runs, it downloads the hand model (~8 MB) to `models/`.
On macOS, give your terminal camera access in System Settings → Privacy & Security → Camera.

## Gestures

| Gesture | Action |
|---|---|
| Index finger up | Draw |
| Index + middle up | Move without drawing; hover the top toolbar to pick a color, the eraser, or clear |
| Open palm, held ~1 s | Clear the canvas |
| Fist / anything else | Pause |

## Keys

`q`/`Esc` quit · `c` clear · `s` save to `drawings/` · `+`/`-` brush size

Options: `--camera N`, `--width`, `--height`, `--smoothing 0..1`
