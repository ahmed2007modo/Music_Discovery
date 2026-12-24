"""Deterministic generated-signal helpers for DJ engine tests.

No external audio files or pretrained models are needed: every test signal is
synthesized locally with NumPy so BPM, timbre, loudness and stereo layout are
known by construction.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf


def generate_track(
    *,
    fundamental_hz: float = 220.0,
    bpm: float = 120.0,
    duration_sec: float = 8.0,
    sample_rate: int = 22050,
    channels: int = 1,
    amplitude: float = 0.25,
    intro_sec: float = 1.5,
    outro_sec: float = 1.5,
    noise: float = 0.004,
    seed: int = 0,
) -> np.ndarray:
    """Create a tonal + percussive beat signal with a soft intro/outro envelope."""
    rng = np.random.default_rng(seed)
    frames = int(round(duration_sec * sample_rate))
    t = np.arange(frames, dtype=np.float64) / float(sample_rate)
    beat_phase = bpm / 60.0
    tone = amplitude * np.sin(2.0 * np.pi * fundamental_hz * t) * (
        0.65 + 0.35 * np.sin(2.0 * np.pi * beat_phase * t)
    )
    # Add a fifth harmonic for spectral detail.
    tone += amplitude * 0.18 * np.sin(2.0 * np.pi * fundamental_hz * 1.5 * t)
    signal = tone

    # Short low-frequency kick impulses on every beat give a clear beat grid.
    interval = 60.0 / float(bpm)
    kick_len = min(int(0.045 * sample_rate), frames)
    kick_t = np.arange(kick_len, dtype=np.float64) / float(sample_rate)
    kick = 0.55 * np.exp(-kick_t * 90.0) * np.sin(2.0 * np.pi * 82.0 * kick_t)
    for beat_time in np.arange(0.0, duration_sec, interval):
        start = int(round(beat_time * sample_rate))
        end = min(start + kick_len, frames)
        if end > start:
            signal[start:end] += kick[: end - start]

    env = np.ones(frames, dtype=np.float64)
    intro_frames = min(int(intro_sec * sample_rate), frames // 3)
    outro_frames = min(int(outro_sec * sample_rate), frames // 3)
    if intro_frames > 1:
        env[:intro_frames] *= np.linspace(0.15, 1.0, intro_frames)
    if outro_frames > 1:
        env[-outro_frames:] *= np.linspace(1.0, 0.20, outro_frames)
    signal = signal * env + noise * rng.standard_normal(frames)

    if channels == 1:
        data = signal[:, None]
    else:
        data = np.column_stack([signal] * channels)
        # Subtle stereo width without shifting balance.
        data[:, 1] = signal * 0.96 + 0.02 * np.roll(signal, 37)
    return np.clip(data, -0.95, 0.95).astype(np.float32)


def write_track(path: Path, **kwargs) -> Path:
    data = generate_track(**kwargs)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), data, kwargs.get("sample_rate", 22050))
    return path
