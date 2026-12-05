"""Procedural Christmas sound effects, synced to scene events.

Every sound is synthesised with numpy at startup (no audio files): music-box notes,
glockenspiel and church bells, sleigh-bell jingles and filtered-noise whooshes, all with
a little baked-in reverb. A sounddevice output stream mixes them in a low-latency callback.

The scene emits events (`Scene.drain_events()`); `Sfx.handle()` turns each one into sound.
If sounddevice or an audio device is missing, `Sfx` quietly does nothing.
"""

from __future__ import annotations

import math
import re
import threading
import time

import numpy as np

SR = 48000
PENTA = (0, 2, 4, 7, 9)          # D major pentatonic: every note sounds good with every other


def midi_hz(m: float) -> float:
    return 440.0 * 2 ** ((m - 69) / 12)


def penta(i: int, base: int = 62) -> int:
    """i-th note of D major pentatonic upward from D4 (MIDI)."""
    octave, deg = divmod(i, 5)
    return base + 12 * octave + PENTA[deg]


# ---------------------------------------------------------------- synthesis

# (frequency ratio, amplitude, decay seconds)
MUSIC_BOX = [(1.0, 1.0, 0.9), (2.0, 0.22, 0.30), (3.0, 0.07, 0.15), (5.93, 0.05, 0.05)]
GLOCK = [(1.0, 1.0, 1.3), (2.756, 0.32, 0.40), (5.404, 0.16, 0.13), (8.933, 0.07, 0.06)]
CHURCH = [(0.5, 0.35, 2.6), (1.0, 1.0, 2.2), (1.183, 0.35, 1.4), (1.506, 0.28, 1.1),
          (2.0, 0.40, 1.0), (2.514, 0.18, 0.6), (2.662, 0.14, 0.5), (3.011, 0.10, 0.35)]


def _t(dur: float) -> np.ndarray:
    return np.arange(int(dur * SR)) / SR


def tone(f: float, dur: float, parts, attack: float = 0.002, detune: float = 3.0) -> np.ndarray:
    """A struck, decaying tone from inharmonic partials; two slightly detuned copies
    give it a gentle shimmer."""
    t = _t(dur)
    out = np.zeros_like(t)
    rng = np.random.default_rng(int(f * 10))
    for ratio, amp, decay in parts:
        fr = f * ratio
        if fr > SR * 0.45:
            continue
        env = amp * np.exp(-t / decay)
        for cents in (-detune / 2, detune / 2):
            ph = rng.uniform(0, 2 * math.pi)
            out += 0.5 * env * np.sin(2 * math.pi * fr * 2 ** (cents / 1200) * t + ph)
    out *= np.minimum(1.0, t / attack)
    return out


def _bandnoise(dur: float, center, width, seed: int = 0) -> np.ndarray:
    """White noise through a band-pass whose centre (Hz) and width (octaves) follow
    center(t) / width(t): short-time FFT, Hann windows at 50% overlap."""
    n = int(dur * SR)
    win, hop = 1024, 512
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(n + win)
    out = np.zeros(n + win)
    w = np.hanning(win)
    freqs = np.fft.rfftfreq(win, 1 / SR)
    lf = np.log2(np.maximum(freqs, 1.0))
    for s in range(0, n, hop):
        tc = s / SR
        mask = np.exp(-0.5 * ((lf - math.log2(center(tc))) / width(tc)) ** 2)
        out[s:s + win] += np.fft.irfft(np.fft.rfft(noise[s:s + win] * w) * mask, win)
    out = out[:n]
    return out / (np.sqrt(np.mean(out ** 2)) + 1e-9)


def jingle(seed: int, dur: float = 0.18) -> np.ndarray:
    """One sleigh-bell strike: a cluster of very high metallic pings plus a hiss."""
    rng = np.random.default_rng(seed)
    t = _t(dur)
    out = np.zeros_like(t)
    for _ in range(7):
        f = rng.uniform(4200, 9500)
        out += rng.uniform(0.3, 1.0) * np.sin(2 * math.pi * f * t + rng.uniform(0, 6.3)) * \
            np.exp(-t / rng.uniform(0.02, 0.07))
    out += 0.35 * _bandnoise(dur, lambda _: 7000, lambda _: 0.6, seed) * np.exp(-t / 0.015)
    return out * np.minimum(1.0, t / 0.001)


def shake(n_hits: int, spacing: float, seed: int, accent_last: bool = True) -> np.ndarray:
    """A shake of sleigh bells: ch-ch-ch-CHING."""
    rng = np.random.default_rng(seed)
    out = np.zeros(int((n_hits * spacing + 0.4) * SR))
    for i in range(n_hits):
        amp = 0.45 + 0.3 * rng.random()
        if accent_last and i == n_hits - 1:
            amp = 1.0
        _place(out, jingle(seed * 31 + i, 0.3 if i == n_hits - 1 else 0.15) * amp,
               i * spacing + rng.uniform(-0.008, 0.008))
    return out


def _place(buf: np.ndarray, snd: np.ndarray, at: float, gain: float = 1.0) -> None:
    i = max(0, int(at * SR))
    n = min(len(snd), len(buf) - i)
    if n > 0:
        buf[i:i + n] += snd[:n] * gain


def _norm(x: np.ndarray, peak: float = 0.9) -> np.ndarray:
    m = np.max(np.abs(x))
    return x * (peak / m) if m > 0 else x


def _thud(f0: float, f1: float, dur: float) -> np.ndarray:
    t = _t(dur)
    f = f1 + (f0 - f1) * np.exp(-t / 0.04)
    return np.sin(2 * math.pi * np.cumsum(f) / SR) * np.exp(-t / (dur / 4)) * np.minimum(1, t / 0.002)


class Reverb:
    """A soft hall: exponentially decaying, decorrelated stereo noise, convolved via FFT."""

    def __init__(self, length: float = 2.0, decay: float = 0.55, seed: int = 3):
        rng = np.random.default_rng(seed)
        t = _t(length)
        env = np.exp(-t / decay) * np.minimum(1, t / 0.01)
        ir = rng.standard_normal((len(t), 2)) * env[:, None]
        for ch in range(2):                                   # darken the tail a little
            ir[:, ch] = np.convolve(ir[:, ch], np.ones(6) / 6, mode="same")
        self.ir = ir / np.sqrt(np.sum(ir ** 2, axis=0))

    def __call__(self, dry: np.ndarray, wet: float = 0.22) -> np.ndarray:
        n = len(dry) + len(self.ir)
        size = 1 << (n - 1).bit_length()
        D = np.fft.rfft(dry, size)
        out = np.zeros((n, 2))
        for ch in range(2):
            out[:, ch] = np.fft.irfft(D * np.fft.rfft(self.ir[:, ch], size), size)[:n] * wet
        out[:len(dry)] += dry[:, None]
        # Trim the silent end.
        loud = np.nonzero(np.max(np.abs(out), axis=1) > 3e-4)[0]
        return out[: (loud[-1] + 1 if len(loud) else 1)].astype(np.float32)


def build_library() -> dict[str, np.ndarray]:
    """All the one-shot sounds, stereo float32 with reverb baked in."""
    rev = Reverb()
    L: dict[str, np.ndarray] = {}

    def keep(name, mono, peak=0.9, wet=0.22):
        L[name] = rev(_norm(mono, peak), wet)

    # Music-box notes for the bulbs: high at the top of the tree, low at the bottom.
    for i in range(4, 15):
        keep(f"box{i}", tone(midi_hz(penta(i)), 1.4, MUSIC_BOX), 0.8)
    # Glockenspiel notes: charging up, ornaments, chimes.
    for i in range(4, 17):
        keep(f"glock{i}", tone(midi_hz(penta(i)), 1.8, GLOCK), 0.8, 0.28)

    # Tiers locking in: glock + a touch of church bell, rising up the scale.
    for k in range(6):
        f = midi_hz(penta(7 + k))
        keep(f"tier{k}", tone(f, 2.4, GLOCK) + 0.35 * tone(f / 2, 2.4, CHURCH), 0.9, 0.3)

    # The swirl: a whoosh rising in pitch and speed, autopanning round the vortex,
    # with a sparkle of tinkles thickening as the tree forms. ~2.6 s (the build time).
    dur = 2.7
    t = _t(dur)
    whoosh = _bandnoise(dur, lambda s: 250 * 2 ** (3.2 * min(1, s / 2.4)), lambda s: 0.9, 11)
    rate = 2.0 + 3.0 * t / dur                                   # vortex turns per second
    phase = 2 * math.pi * np.cumsum(rate) / SR
    swell = np.sin(math.pi * np.minimum(1, t / 2.55)) ** 1.5
    trem = 0.65 + 0.35 * np.sin(phase)
    sw = np.stack([whoosh * swell * trem * (0.6 + 0.4 * np.sin(phase)),
                   whoosh * swell * trem * (0.6 - 0.4 * np.sin(phase))], axis=1) * 0.12
    sparkle = np.zeros(len(t))
    rng = np.random.default_rng(5)
    for k in range(34):
        at = 2.4 * (k / 34) ** 0.8 + rng.uniform(0, 0.05)
        i = 9 + int(7 * at / 2.4) + rng.integers(0, 3)
        _place(sparkle, tone(midi_hz(penta(min(i, 16))), 0.5, GLOCK), at, 0.10 + 0.12 * at / 2.4)
    L["swirl"] = _norm(sw + rev(sparkle, 0.35)[: len(t)]).astype(np.float32)

    # Twirling harder during the build: a gust.
    t = _t(0.7)
    gust = _bandnoise(0.7, lambda s: 600 + 2400 * s, lambda s: 0.8, 21) * np.sin(math.pi * t / 0.7) ** 2
    keep("gust", gust, 0.35, 0.15)

    # The tree lands: church-bell chord, a quick glock arpeggio, sleigh bells and a soft boom.
    out = np.zeros(int(3.6 * SR))
    for m, g in ((50, 0.55), (62, 0.8), (69, 0.6), (74, 0.6), (78, 0.45)):
        _place(out, tone(midi_hz(m), 3.4, CHURCH), 0.0, g)
    for k, i in enumerate((10, 12, 13, 15, 17)):
        _place(out, tone(midi_hz(penta(i)), 1.6, GLOCK), 0.05 + 0.06 * k, 0.5)
    _place(out, shake(6, 0.075, 7), 0.12, 0.6)
    _place(out, _thud(110, 45, 0.9), 0.0, 1.2)
    keep("built", out, 0.95, 0.3)

    # Clap -> star: a pop, a fizz and a cascade of bright bells.
    def star(n, seed, big):
        out = np.zeros(int(2.8 * SR))
        t = _t(0.06)
        _place(out, np.sin(2 * math.pi * np.cumsum(1500 * np.exp(-t / 0.02) + 250) / SR) *
               np.exp(-t / 0.02), 0.0, 0.9)
        fz = _bandnoise(0.8, lambda s: 9000 - 5000 * s, lambda s: 0.7, seed) * np.exp(-_t(0.8) / 0.18)
        _place(out, fz, 0.0, 0.25)
        if big:
            for m in (81, 86, 90):
                _place(out, tone(midi_hz(m), 2.4, GLOCK), 0.02, 0.6)
            _place(out, tone(midi_hz(62), 2.6, CHURCH), 0.0, 0.5)
        r = np.random.default_rng(seed)
        for k in range(n):
            at = 0.03 + 0.9 * (k / n) ** 1.4
            _place(out, tone(midi_hz(penta(int(r.integers(10, 17)))), 0.7, GLOCK), at, 0.35 * (1 - k / n) + 0.1)
        return out
    keep("star", star(26, 9, True), 0.95, 0.3)
    keep("sparkle", star(12, 10, False), 0.7, 0.3)

    # Presents: a snap summons one with a magic twinkle, it drops with a swoosh, then lands
    # with a soft thud and a jingle.
    t = _t(0.45)
    out = np.zeros(int(1.2 * SR))
    for k, i in enumerate((14, 16, 15)):
        _place(out, tone(midi_hz(penta(i)), 0.9, GLOCK), 0.045 * k, 0.55 - 0.1 * k)
    _place(out, _bandnoise(0.45, lambda s: 3500 * 2 ** (-4 * s), lambda s: 0.7, 31) *
           np.sin(math.pi * t / 0.45) ** 2 * 0.5, 0.08)
    keep("present", out, 0.5, 0.3)
    for k, (f0, f1) in enumerate(((150, 70), (120, 55), (95, 42))):
        thud = _thud(f0, f1, 0.35) + 0.4 * _bandnoise(0.35, lambda _: 300, lambda _: 1.0, 40 + k) * \
            np.exp(-_t(0.35) / 0.03)
        out = np.zeros(int(0.8 * SR))
        _place(out, thud, 0.0, 1.0)
        _place(out, shake(2 + k, 0.06, 50 + k), 0.02, 0.35)
        keep(f"land{k}", out, 0.8, 0.15)

    # Presents and star going poof on a reset.
    keep("poof", _bandnoise(0.35, lambda s: 2500 + 6000 * s, lambda s: 0.8, 61) *
         np.exp(-_t(0.35) / 0.08) + 0.4 * tone(midi_hz(93), 0.35, GLOCK), 0.5, 0.25)

    # Snow starts: a wind chime.
    out = np.zeros(int(2.0 * SR))
    for k, i in enumerate((13, 11, 14, 12, 15, 13)):
        _place(out, tone(midi_hz(penta(i)), 1.4, GLOCK), k * 0.17 + 0.02 * (k % 2), 0.5)
    keep("snow", out, 0.55, 0.4)

    # Reset: the swirl in reverse (sucked up and away) with a falling glissando.
    dur = 1.4
    t = _t(dur)
    up = _bandnoise(dur, lambda s: 2000 * 2 ** (-2.5 * s / dur), lambda s: 0.9, 71)
    out = up * np.sin(math.pi * np.minimum(1, t / dur)) ** 1.2 * 0.5
    for k in range(10):
        _place(out, tone(midi_hz(penta(16 - k)), 0.6, MUSIC_BOX), 0.08 * k, 0.45)
    keep("dismantle", out, 0.7, 0.3)

    # Lights fully on: a quick rising run with sleigh bells.
    out = np.zeros(int(2.6 * SR))
    for k in range(14):
        _place(out, tone(midi_hz(penta(4 + k)), 1.0, MUSIC_BOX), 0.08 * k, 0.55)
    _place(out, shake(5, 0.09, 81), 0.9, 0.5)
    _place(out, tone(midi_hz(penta(18)), 2.0, GLOCK), 1.12, 0.6)
    keep("lit", out, 0.8, 0.3)

    # Shooting star: a high, soft glide; panned across in each direction.
    t = _t(0.9)
    f = 2600 - 900 * t / 0.9 + 40 * np.sin(2 * math.pi * 18 * t)
    glide = np.sin(2 * math.pi * np.cumsum(f) / SR) * np.sin(math.pi * t / 0.9) ** 2 * 0.5
    glide += 0.3 * _bandnoise(0.9, lambda s: 6000, lambda s: 0.6, 91) * np.sin(math.pi * t / 0.9) ** 2
    g = rev(_norm(glide, 0.25), 0.35)
    ramp = np.linspace(0, 1, len(g))[:, None]
    L["meteor_r"] = (g * np.hstack([1 - 0.8 * ramp, 0.2 + 0.8 * ramp])).astype(np.float32)
    L["meteor_l"] = L["meteor_r"][:, ::-1].copy()

    # Santa's sleigh passing overhead: a shake of sleigh bells on every stride of the gallop
    # and soft hoofbeats in the air, swelling as it passes and panned across the sky.
    dur = 6.5
    out = np.zeros(int(dur * SR))
    for k, at in enumerate(np.arange(0.05, dur - 0.5, 0.36)):
        _place(out, shake(2 + k % 2, 0.06, 120 + k % 7, accent_last=k % 2 == 1), at, 0.7)
        for j, dt in enumerate((0.16, 0.21, 0.27)):           # three hooves on the stride
            _place(out, _thud(150 - 15 * j, 70, 0.12), at + dt, 0.1)
    t = _t(dur)[:len(out)]
    out *= 0.2 + 0.8 * np.sin(math.pi * t / dur) ** 1.5      # far, overhead, far again
    g = rev(_norm(out, 0.5), 0.3)
    ramp = np.linspace(0, 1, len(g))[:, None]
    L["sleigh_r"] = (g * np.hstack([1 - 0.8 * ramp, 0.2 + 0.8 * ramp])).astype(np.float32)
    L["sleigh_l"] = L["sleigh_r"][:, ::-1].copy()

    # Clap / wave before there's a tree: a gentle two-note "not yet".
    out = np.zeros(int(1.0 * SR))
    _place(out, tone(midi_hz(penta(8)), 0.8, MUSIC_BOX), 0.0, 0.6)
    _place(out, tone(midi_hz(penta(6)), 0.8, MUSIC_BOX), 0.14, 0.6)
    keep("nope", out, 0.35, 0.25)

    # Snowfall bed: looping wind, crossfaded so the loop is seamless.
    dur, fade = 6.0, 1.0
    raw = _bandnoise(dur + fade, lambda s: 700 + 400 * math.sin(s * 1.3), lambda s: 1.1, 99)
    raw *= 0.7 + 0.3 * np.sin(2 * math.pi * _t(dur + fade) / 3.5)
    n, nf = int(dur * SR), int(fade * SR)
    loop = raw[:n].copy()
    x = np.linspace(0, 1, nf)
    loop[:nf] = raw[:nf] * x + raw[n:n + nf] * (1 - x)
    L["wind"] = np.repeat(_norm(loop, 0.5)[:, None], 2, axis=1).astype(np.float32)
    return L


# ---------------------------------------------------------------- mixer

class _Voice:
    __slots__ = ("buf", "pos", "gl", "gr")

    def __init__(self, buf, gl, gr):
        self.buf, self.pos, self.gl, self.gr = buf, 0, gl, gr


class Sfx:
    """Plays the library through a sounddevice stream. Safe to use when audio is
    unavailable: every method becomes a no-op."""

    MAX_VOICES = 40

    # Per-sound gains, so the mix stays balanced.
    GAIN = {"box": 0.30, "glock": 0.30, "tier": 0.55, "swirl": 0.9, "gust": 0.35, "built": 0.75,
            "star": 0.75, "sparkle": 0.5, "present": 0.5, "land": 0.6, "poof": 0.35, "snow": 0.45,
            "dismantle": 0.6, "lit": 0.6, "meteor": 0.35, "nope": 0.35, "sleigh": 0.55}

    def __init__(self, enabled: bool = True, volume: float = 0.8):
        self.ok = False
        self.muted = False
        self.volume = volume
        self.voices: list[_Voice] = []
        self.lock = threading.Lock()
        self.wind_gain = 0.0
        self.wind_target = 0.0
        self.wind_pos = 0
        self.last: dict[str, float] = {}
        self.clock = time.monotonic
        self.lib: dict[str, np.ndarray] = {}
        self.stream = None
        if enabled:   # synthesise in the background so the windows open right away
            threading.Thread(target=self._start, daemon=True).start()

    def _start(self) -> None:
        try:
            import sounddevice as sd
        except Exception as e:  # depends on the machine
            print(f"Sound off (sounddevice unavailable: {e})")
            return
        t0 = time.perf_counter()
        self.lib = build_library()
        try:
            self.stream = sd.OutputStream(samplerate=SR, channels=2, dtype="float32",
                                          blocksize=512, latency="low", callback=self._callback)
            self.stream.start()
        except Exception as e:  # no output device, etc.
            print(f"Sound off (no audio output: {e})")
            return
        self.ok = True
        print(f"Sound on ({len(self.lib)} sounds synthesised in {time.perf_counter() - t0:.1f}s)")

    def close(self) -> None:
        self.ok = False
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None

    def toggle_mute(self) -> bool:
        self.muted = not self.muted
        if self.muted:
            with self.lock:
                self.voices.clear()
        return self.muted

    # ------------------------------------------------------------ playing

    def play(self, name: str, gain: float = 1.0, pan: float = 0.0, cooldown: float = 0.0) -> None:
        """pan: -1 left .. +1 right. cooldown: skip if this sound played that recently."""
        if not self.ok or self.muted or name not in self.lib:
            return
        now = self.clock()
        if cooldown and now - self.last.get(name, -1e9) < cooldown:
            return
        self.last[name] = now
        family = re.match(r"[a-z]+", name).group()
        g = gain * self.GAIN.get(family, 0.5) * self.volume
        a = (max(-1.0, min(1.0, pan)) + 1) * math.pi / 4          # equal-power pan
        v = _Voice(self.lib[name], g * math.cos(a) * math.sqrt(2), g * math.sin(a) * math.sqrt(2))
        with self.lock:
            self.voices.append(v)
            if len(self.voices) > self.MAX_VOICES:
                self.voices.pop(0)

    def set_wind(self, level: float) -> None:
        self.wind_target = 0.0 if self.muted else 0.16 * level * self.volume

    def _callback(self, outdata, frames, _time, _status) -> None:
        outdata[:] = self.mix(frames)

    def mix(self, frames: int) -> np.ndarray:
        """The next `frames` samples of every playing voice (also used for offline renders)."""
        out = np.zeros((frames, 2), np.float32)
        with self.lock:
            alive = []
            for v in self.voices:
                chunk = v.buf[v.pos:v.pos + frames]
                n = len(chunk)
                out[:n, 0] += chunk[:, 0] * v.gl
                out[:n, 1] += chunk[:, 1] * v.gr
                v.pos += frames
                if v.pos < len(v.buf):
                    alive.append(v)
            self.voices = alive
        # Wind bed, faded smoothly toward its target level.
        if self.wind_gain > 1e-4 or self.wind_target > 1e-4:
            w = self.lib["wind"]
            idx = (self.wind_pos + np.arange(frames)) % len(w)
            self.wind_pos = (self.wind_pos + frames) % len(w)
            g = np.linspace(self.wind_gain, self.wind_target, frames, dtype=np.float32)[:, None]
            self.wind_gain += (self.wind_target - self.wind_gain) * 0.05 * (frames / 512)
            out += w[idx] * g
        np.tanh(out, out=out)                                     # soft limiter
        return out

    # ------------------------------------------------------------ events

    def handle(self, name: str, kw: dict) -> None:
        x = kw.get("x", 0.5)
        pan = (x - 0.5) * 1.4
        if name == "charge":                      # twirl winding up: rising notes
            self.play(f"glock{5 + kw['step']}", 0.8)
        elif name == "commit":
            self.play("swirl")
            self.play("glock10", 0.6)
        elif name == "gust":
            self.play("gust", cooldown=0.7)
        elif name == "tier":
            n = max(1, kw["n"] - 1)
            self.play(f"tier{min(5, round(kw['i'] * 5 / n))}")
        elif name == "built":
            self.play("built")
        elif name == "bulb":                      # descending music box as lights fall
            i = 14 - round(kw["u"] * 10)
            self.play(f"box{max(4, min(14, i))}", 0.9, pan, cooldown=0.065)
        elif name == "ornament":
            self.play(f"glock{14 + int(x * 7) % 3}", 0.35, pan, cooldown=0.12)
        elif name == "lit":
            self.play("lit")
        elif name == "star":
            self.play("star" if kw.get("first") else "sparkle")
        elif name == "need_tree":
            self.play("nope")
        elif name == "present":
            self.play("present", 1.0, pan, cooldown=0.1)
        elif name == "land":
            k = 0 if kw["w"] <= 9 else (1 if kw["w"] <= 11 else 2)
            self.play(f"land{k}", 1.0, pan, cooldown=0.05)
        elif name == "poof":
            self.play("poof", 1.0, pan, cooldown=0.06)
        elif name == "snow":
            self.play("snow")
        elif name == "dismantle":
            self.play("dismantle")
        elif name == "meteor":
            self.play("meteor_r" if kw.get("right") else "meteor_l")
        elif name == "sleigh":                    # Santa flying over, left to right or back
            self.play("sleigh_r" if kw.get("right") else "sleigh_l")
