#!/usr/bin/env python3
"""Generate cinema-grade war & documentary SFX in assets/sfx/.

Produces:
  - assets/sfx/drum_hit.wav       Deep war drum (taiko/nagada) thud
  - assets/sfx/map_whoosh.wav     Sweeping parchment & wind whoosh
  - assets/sfx/clash.wav          Steel sword clash + distant cannon crack
  - assets/sfx/capture.wav        Territory capture brass/chime chord
  - assets/sfx/ambient_drone.wav  Low (-24dB RMS) suspense orchestral drone bed
"""

from __future__ import annotations

import os
import wave
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt, sosfilt

SR = 44100
OUT_DIR = Path(__file__).resolve().parent / "assets" / "sfx"


def _write_wav(path: Path, samples: np.ndarray, sr: int = SR) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(samples, -0.99, 0.99)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _normalize_peak(sig: np.ndarray, peak: float = 0.88) -> np.ndarray:
    m = float(np.max(np.abs(sig)))
    if m < 1e-8:
        return sig
    return sig * (peak / m)


def _normalize_rms_db(sig: np.ndarray, target_db: float) -> np.ndarray:
    rms = float(np.sqrt(np.mean(sig.astype(np.float64) ** 2)))
    if rms < 1e-8:
        return sig
    target_rms = 10.0 ** (target_db / 20.0)
    return np.clip(sig * (target_rms / rms), -0.98, 0.98)


def _bandpass(sig: np.ndarray, low_hz: float, high_hz: float, order: int = 3) -> np.ndarray:
    nyq = SR * 0.5
    low = max(10.0, low_hz) / nyq
    high = min(nyq - 50.0, high_hz) / nyq
    sos = butter(order, [low, high], btype="bandpass", output="sos")
    return sosfilt(sos, sig)


def _lowpass(sig: np.ndarray, cutoff_hz: float, order: int = 3) -> np.ndarray:
    nyq = SR * 0.5
    sos = butter(order, min(nyq - 50.0, cutoff_hz) / nyq, btype="lowpass", output="sos")
    return sosfilt(sos, sig)


def _simple_reverb(sig: np.ndarray, wet: float = 0.32, decays: tuple[float, ...] = (0.043, 0.071, 0.113, 0.167, 0.241)) -> np.ndarray:
    out = sig.copy()
    for idx, d in enumerate(decays):
        shift = int(d * SR)
        if shift >= len(sig):
            continue
        gain = wet * (0.68 ** idx)
        delayed = np.zeros_like(sig)
        delayed[shift:] = sig[:-shift]
        out += gain * _lowpass(delayed, 2600.0 / (1.0 + 0.35 * idx))
    return out


def make_drum_hit(rng: np.random.Generator) -> np.ndarray:
    """Deep cinematic war drum impact with sub-bass pitch drop and room tail."""
    dur = 2.2
    t = np.linspace(0.0, dur, int(SR * dur), endpoint=False)

    # Pitch-dropping sub body (118 Hz -> 40 Hz)
    freq_env = 40.0 + 78.0 * np.exp(-t * 11.5)
    phase = 2.0 * np.pi * np.cumsum(freq_env) / SR
    sub = np.sin(phase) * np.exp(-t * 2.55)

    # Secondary resonant drum head overtone (175 -> 92 Hz)
    freq2 = 92.0 + 83.0 * np.exp(-t * 14.0)
    phase2 = 2.0 * np.pi * np.cumsum(freq2) / SR
    head = 0.36 * np.sin(phase2) * np.exp(-t * 5.2)

    # Membrane beater transient + skin slap
    noise = rng.standard_normal(len(t))
    slap = 0.55 * _bandpass(noise, 140.0, 950.0) * np.exp(-t * 22.0)
    click = 0.28 * _bandpass(noise, 900.0, 2800.0) * np.exp(-t * 65.0)

    # Slight soft-clip saturation for cinema punch
    sig = sub + head + slap + click
    sig = np.tanh(sig * 1.45)
    # Apply tiny 3ms fade-in to avoid DC click
    fade_in = int(0.003 * SR)
    sig[:fade_in] *= np.linspace(0.0, 1.0, fade_in)
    sig = _simple_reverb(sig, wet=0.38)
    # Smooth tail fade-out
    tail = int(0.25 * SR)
    sig[-tail:] *= np.linspace(1.0, 0.0, tail) ** 1.5
    return _normalize_peak(sig, 0.90)


def make_map_whoosh(rng: np.random.Generator) -> np.ndarray:
    """Parchment sweep / cinematic map camera zoom whoosh."""
    dur = 0.95
    n = int(SR * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)

    # Pink-ish noise via cumulative smoothing
    white = rng.standard_normal(n)
    pink = np.zeros(n)
    b0 = b1 = b2 = 0.0
    for i, x in enumerate(white):
        b0 = 0.997 * b0 + x * 0.029
        b1 = 0.985 * b1 + x * 0.032
        b2 = 0.950 * b2 + x * 0.048
        pink[i] = b0 + b1 + b2 + x * 0.18

    # Split into swept bands to simulate rising-falling movement across the map
    low_band = _bandpass(pink, 140.0, 520.0)
    mid_band = _bandpass(pink, 450.0, 1450.0)
    air_band = _bandpass(pink, 1200.0, 4200.0)

    u = t / dur
    env_low = np.sin(np.pi * np.clip(u / 0.85, 0.0, 1.0)) ** 1.4
    env_mid = np.sin(np.pi * np.clip((u - 0.06) / 0.78, 0.0, 1.0)) ** 2.0
    env_air = np.sin(np.pi * np.clip((u - 0.16) / 0.56, 0.0, 1.0)) ** 2.4

    # Subtle paper flutter modulation
    flutter = 0.85 + 0.15 * np.sin(2.0 * np.pi * 19.0 * t + 0.4 * np.sin(2.0 * np.pi * 4.5 * t))
    sig = (0.75 * low_band * env_low + 0.95 * mid_band * env_mid + 0.55 * air_band * env_air) * flutter

    # Soft low boom underneath peak
    peak_env = np.exp(-((u - 0.42) / 0.18) ** 2)
    sub = 0.14 * np.sin(2.0 * np.pi * 72.0 * t) * peak_env
    sig = _simple_reverb(sig + sub, wet=0.22)
    return _normalize_peak(sig, 0.82)


def make_clash(rng: np.random.Generator) -> np.ndarray:
    """Metallic sword clash + artillery crack impact."""
    dur = 1.35
    n = int(SR * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)

    # Metallic FM ring partials (inharmonic steel)
    partials = [
        (1340.0, 0.32, 6.2),
        (2180.0, 0.28, 7.8),
        (3190.0, 0.22, 9.5),
        (4420.0, 0.18, 12.0),
        (5690.0, 0.11, 15.5),
    ]
    ring = np.zeros(n)
    for freq, amp, decay in partials:
        fm = 0.25 * np.sin(2.0 * np.pi * (freq * 1.414) * t) * np.exp(-t * 14.0)
        ring += amp * np.sin(2.0 * np.pi * freq * t + fm) * np.exp(-t * decay)

    # Sharp steel scrape transient
    noise = rng.standard_normal(n)
    scrape = 0.65 * _bandpass(noise, 1800.0, 7500.0) * np.exp(-t * 18.0)

    # Low impact punch (cannon/shield body)
    punch_freq = 48.0 + 110.0 * np.exp(-t * 18.0)
    punch = 0.62 * np.sin(2.0 * np.pi * np.cumsum(punch_freq) / SR) * np.exp(-t * 7.5)
    blast = 0.35 * _lowpass(noise, 680.0) * np.exp(-t * 5.0)

    sig = np.tanh((ring + scrape + punch + blast) * 1.35)
    fade_in = int(0.0015 * SR)
    sig[:fade_in] *= np.linspace(0.0, 1.0, fade_in)
    sig = _simple_reverb(sig, wet=0.36)
    tail = int(0.2 * SR)
    sig[-tail:] *= np.linspace(1.0, 0.0, tail) ** 1.5
    return _normalize_peak(sig, 0.88)


def make_capture(rng: np.random.Generator) -> np.ndarray:
    """Noble brass/chime chord for territory capture and victory."""
    dur = 2.4
    n = int(SR * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)

    # D minor -> open regal D-A-D-F# horn/chime resonance
    notes = [
        (146.83, 0.32, 0.00, 1.3),   # D3
        (220.00, 0.28, 0.04, 1.5),   # A3
        (293.66, 0.26, 0.08, 1.7),   # D4
        (369.99, 0.16, 0.14, 2.0),   # F#4 (regal lift)
        (440.00, 0.22, 0.12, 2.1),   # A4
        (587.33, 0.18, 0.18, 2.4),   # D5 bell chime
        (880.00, 0.09, 0.18, 3.3),   # A5 shimmer
    ]
    sig = np.zeros(n)
    for freq, amp, onset, decay in notes:
        dt = np.maximum(0.0, t - onset)
        active = (t >= onset).astype(np.float64)
        env = (1.0 - np.exp(-dt * 28.0)) * np.exp(-dt * decay) * active
        # Warm brass-bell timbre
        tone = (
            0.70 * np.sin(2.0 * np.pi * freq * dt)
            + 0.22 * np.sin(2.0 * np.pi * 2.0 * freq * dt) * np.exp(-dt * 2.8)
            + 0.08 * np.sin(2.0 * np.pi * 3.0 * freq * dt) * np.exp(-dt * 4.5)
        )
        sig += amp * tone * env

    # Subtle airy cymbal swell at onset
    swell = _bandpass(rng.standard_normal(n), 2400.0, 7200.0) * np.exp(-((t - 0.18) / 0.16) ** 2)
    sig = sig + 0.06 * swell
    sig = _simple_reverb(sig, wet=0.45, decays=(0.061, 0.113, 0.179, 0.263, 0.389))
    tail = int(0.35 * SR)
    sig[-tail:] *= np.linspace(1.0, 0.0, tail) ** 1.6
    return _normalize_peak(sig, 0.85)


def make_ambient_drone(rng: np.random.Generator, dur: float = 95.0) -> np.ndarray:
    """Low (-24dB RMS) suspense orchestral drone bed."""
    n = int(SR * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)

    # Dark D-minor orchestral string/horn drone with subtle detuning & slow breathing
    layers = [
        (36.71, 0.34, 0.09, 0.0),    # D1 sub pedal
        (55.00, 0.20, 0.07, 1.1),    # A1 fifth
        (73.42, 0.28, 0.11, 2.3),    # D2 cello root
        (73.85, 0.22, 0.13, 0.7),    # D2 slightly sharp (chorus warmth)
        (87.31, 0.12, 0.05, 3.1),    # F2 dark minor third
        (110.00, 0.14, 0.08, 1.9),   # A2 fifth
        (110.45, 0.10, 0.06, 4.0),   # A2 chorus
    ]
    sig = np.zeros(n)
    for freq, amp, lfo_rate, phase_off in layers:
        lfo = 0.72 + 0.28 * np.sin(2.0 * np.pi * lfo_rate * t + phase_off)
        drift = 0.35 * np.sin(2.0 * np.pi * (lfo_rate * 0.7) * t + phase_off)
        tone = (
            np.sin(2.0 * np.pi * freq * t + drift)
            + 0.25 * np.sin(2.0 * np.pi * 2.0 * freq * t + 2.0 * drift)
            + 0.08 * np.sin(2.0 * np.pi * 3.0 * freq * t)
        )
        sig += amp * lfo * tone

    # Soft filtered battlefield wind / distant low rumble
    rumble = _lowpass(rng.standard_normal(n), 180.0, order=3)
    wind_lfo = 0.55 + 0.45 * np.sin(2.0 * np.pi * 0.06 * t)
    sig += 0.32 * rumble * wind_lfo

    # Slow muffled war pulse every ~4.0 seconds (very subtle tension)
    pulse_env = np.maximum(0.0, np.sin(2.0 * np.pi * 0.25 * t)) ** 18
    sig += 0.18 * np.sin(2.0 * np.pi * 55.0 * t) * pulse_env

    # Warm low-pass so the voiceover sits cleanly on top
    sos = butter(3, 520.0 / (SR * 0.5), btype="lowpass", output="sos")
    sig = filtfilt(sos[0, :3], sos[0, 3:], sig) if False else sosfilt(sos, sig)

    # Smooth 2s fade-in and fade-out
    fade = int(2.0 * SR)
    sig[:fade] *= np.linspace(0.0, 1.0, fade) ** 1.5
    sig[-fade:] *= np.linspace(1.0, 0.0, fade) ** 1.5

    # Normalize strictly to -24 dB RMS
    return _normalize_rms_db(sig, -24.0)


def generate_all(output_dir: Path = OUT_DIR) -> dict[str, Path]:
    rng = np.random.default_rng(1526)
    files = {
        "drum_hit": output_dir / "drum_hit.wav",
        "map_whoosh": output_dir / "map_whoosh.wav",
        "clash": output_dir / "clash.wav",
        "capture": output_dir / "capture.wav",
        "ambient_drone": output_dir / "ambient_drone.wav",
    }
    generators = {
        "drum_hit": make_drum_hit,
        "map_whoosh": make_map_whoosh,
        "clash": make_clash,
        "capture": make_capture,
        "ambient_drone": make_ambient_drone,
    }
    for name, fn in generators.items():
        samples = fn(rng)
        _write_wav(files[name], samples)
        dur = len(samples) / SR
        rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
        rms_db = 20.0 * np.log10(max(rms, 1e-9))
        print(f"[SFX] Generated {files[name].name:18s} | {dur:5.2f}s | RMS {rms_db:6.1f} dB")
    return files


if __name__ == "__main__":
    out_env = os.environ.get("SFX_OUT_DIR")
    generate_all(Path(out_env) if out_env else OUT_DIR)
