"""Audio loading and synthetic sample generation."""
from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import lfilter, resample_poly

TARGET_SR = 32000


def _to_float_mono(data: np.ndarray) -> np.ndarray:
    if data.dtype.kind == "i":
        data = data.astype(np.float64) / float(np.iinfo(data.dtype).max)
    elif data.dtype.kind == "u":
        data = (data.astype(np.float64) - 128.0) / 128.0
    else:
        data = data.astype(np.float64)
    if data.ndim > 1:
        data = data.mean(axis=1)
    return data


def load_audio(path: str | Path, target_sr: int = TARGET_SR) -> tuple[np.ndarray, int]:
    """Load any audio file as mono float64 at target_sr.

    WAV is read directly. Other formats (m4a, mp3, ogg, webm, mp4 from phones)
    are converted with ffmpeg when it is installed.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    if path.suffix.lower() == ".wav":
        try:
            sr, data = wavfile.read(path)
            samples = _to_float_mono(data)
            return _resample(samples, sr, target_sr), target_sr
        except ValueError:
            pass  # unusual WAV encoding, fall through to ffmpeg

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            f"Cannot read {path.suffix} without ffmpeg. Install ffmpeg or convert the file to WAV."
        )
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "audio.wav"
        cmd = [ffmpeg, "-v", "error", "-y", "-i", str(path), "-ac", "1", "-ar", str(target_sr), str(out)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"ffmpeg could not decode {path.name}: {res.stderr.strip()}")
        sr, data = wavfile.read(out)
        return _to_float_mono(data), sr


def _resample(x: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    if sr == target_sr:
        return x
    g = math.gcd(sr, target_sr)
    return resample_poly(x, target_sr // g, sr // g)


def write_wav(path: str | Path, x: np.ndarray, sr: int = TARGET_SR) -> None:
    peak = np.max(np.abs(x)) or 1.0
    wavfile.write(path, sr, (x / peak * 0.9 * 32767).astype(np.int16))


# ----------------------------------------------------------------------------
# Synthetic samples. Used by tests and by `noisedoc sample` for demos.
# ----------------------------------------------------------------------------

def wheel_hz(speed_kmh: float, tire_diameter_m: float = 0.65) -> float:
    return (speed_kmh / 3.6) / (math.pi * tire_diameter_m)


def synth(kind: str, seconds: float = 6.0, sr: int = TARGET_SR,
          speed_start: float = 30.0, speed_end: float | None = None,
          tire_diameter_m: float = 0.65, seed: int = 7) -> np.ndarray:
    """Generate a labelled synthetic fault sound.

    kinds: wheel-bearing, tire-thump, cv-click, brake-squeal, belt-squeal,
    mains-hum, fan-imbalance, rattle, road-only
    """
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    t = np.arange(n) / sr
    speed_end = speed_start if speed_end is None else speed_end
    speed = np.linspace(speed_start, speed_end, n)
    fw = (speed / 3.6) / (math.pi * tire_diameter_m)  # wheel revolutions per second
    wheel_phase = 2 * np.pi * np.cumsum(fw) / sr

    # Road / cabin background: pink-ish broadband noise.
    white = rng.standard_normal(n)
    road = lfilter([1.0], [1.0, -0.95], white) * 0.03

    if kind == "road-only":
        return road
    if kind == "wheel-bearing":
        # Bearing hum: tone at ~30x wheel order with harmonics, amplitude modulated by wheel rotation.
        order = 30.0
        phase = order * wheel_phase
        tone = np.sin(phase) + 0.5 * np.sin(2 * phase) + 0.25 * np.sin(3 * phase)
        mod = 1 + 0.3 * np.sin(wheel_phase)
        return road + 0.6 * tone * mod
    if kind == "tire-thump":
        # One thump per wheel revolution (flat spot / bulge).
        pulses = _impulse_train(wheel_phase, width=0.004 * sr, sr=sr, rng=rng, center_hz=180)
        return road + 1.2 * pulses
    if kind == "cv-click":
        # Sharp metallic clicks, ~3 per wheel revolution.
        pulses = _impulse_train(3 * wheel_phase, width=0.0008 * sr, sr=sr, rng=rng, center_hz=3500)
        return road + 1.5 * pulses
    if kind == "brake-squeal":
        return road + 0.5 * np.sin(2 * np.pi * 4200 * t) * (1 + 0.1 * np.sin(2 * np.pi * 3 * t))
    if kind == "belt-squeal":
        f = 2600 + 150 * np.sin(2 * np.pi * 0.7 * t)
        return road + 0.5 * np.sin(2 * np.pi * np.cumsum(f) / sr) * (0.6 + 0.4 * (rng.random() > 0.5))
    if kind == "mains-hum":
        hum = np.sin(2 * np.pi * 50 * t) + 0.8 * np.sin(2 * np.pi * 100 * t) + 0.3 * np.sin(2 * np.pi * 150 * t)
        return 0.05 * white + 0.5 * hum
    if kind == "fan-imbalance":
        hum = np.sin(2 * np.pi * 23 * t) + 0.2 * np.sin(2 * np.pi * 46 * t)
        return 0.05 * white + 0.7 * hum
    if kind == "rattle":
        phase = 2 * np.pi * 9 * t + 0.6 * np.sin(2 * np.pi * 0.5 * t)
        pulses = _impulse_train(phase, width=0.002 * sr, sr=sr, rng=rng, center_hz=1200)
        return 0.05 * white + 1.0 * pulses
    raise ValueError(f"Unknown sample kind: {kind}")


SAMPLE_KINDS = [
    "wheel-bearing", "tire-thump", "cv-click", "brake-squeal", "belt-squeal",
    "mains-hum", "fan-imbalance", "rattle", "road-only",
]


def _impulse_train(phase: np.ndarray, width: float, sr: int, rng, center_hz: float) -> np.ndarray:
    """Decaying resonant bursts each time phase crosses a multiple of 2*pi."""
    n = len(phase)
    idx = np.where(np.diff(np.floor(phase / (2 * np.pi))) > 0)[0]
    out = np.zeros(n)
    length = int(max(width * 8, sr * 0.01))
    k = np.arange(length) / sr
    burst = np.exp(-k / (width / sr)) * np.sin(2 * np.pi * center_hz * k)
    for i in idx:
        end = min(n, i + length)
        out[i:end] += burst[: end - i] * (0.8 + 0.4 * rng.random())
    return out
