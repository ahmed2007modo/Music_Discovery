"""Render real playable DJ transitions with SoundFile, NumPy, SciPy and Librosa.

This module replaces the previous FFmpeg subprocess renderer. It supports WAV
and FLAC output, crossfades (linear / equal-power), gain automation, low/high
pass EQ with bass ducking, pitch-preserving time stretching via Librosa's phase
vocoder, loudness matching, and clipping prevention.

Audio is read in bounded windows using ``soundfile.SoundFile.seek`` so full
tracks are not loaded into memory when only a transition region is needed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy import signal

from app.audio_features import _k_weighting_coefficients, _to_mono
from app.metrics import clamp
from app.transition_planner import TransitionPlan

MAX_SAFE_PEAK = 0.891  # -1.0 dBFS
MIN_SAMPLE_RATE = 8000
MAX_SAMPLE_RATE = 192000
RENDER_BLOCK_FRAMES = 22050 * 4


class TransitionRenderError(RuntimeError):
    """Raised when source audio is invalid or rendering cannot be completed."""


@dataclass(frozen=True)
class RenderResult:
    output_path: Path
    duration_sec: float
    command: list[str] = field(default_factory=list)
    stdout: str = ""
    stderr: str = ""
    sample_rate: int = 0
    channels: int = 0
    peak_dbfs: float | None = None
    applied_limiter: bool = False
    tempo_stretch_used: bool = False
    quality_notes: list[str] = field(default_factory=list)


def _info(path: Path) -> sf._SoundFileInfo:
    if not path.is_file():
        raise TransitionRenderError(f"Source audio missing: {path}")
    try:
        info = sf.info(str(path))
    except Exception as exc:
        raise TransitionRenderError(
            f"Unsupported or corrupted audio file {path.name}: {exc}"
        ) from exc
    if info.samplerate < MIN_SAMPLE_RATE or info.samplerate > MAX_SAMPLE_RATE:
        raise TransitionRenderError(
            f"Unsupported sample rate {info.samplerate} Hz in {path.name}; "
            f"expected {MIN_SAMPLE_RATE}-{MAX_SAMPLE_RATE} Hz."
        )
    if info.frames <= 0 or info.channels <= 0:
        raise TransitionRenderError(f"Audio file {path.name} contains no samples.")
    return info


def _read_window(path: Path, start_sec: float, duration_sec: float) -> np.ndarray:
    """Read [start_sec, start_sec + duration_sec] as float32 with shape (frames, ch)."""
    info = _info(path)
    start_frame = max(0, int(round(start_sec * info.samplerate)))
    frame_count = int(round(max(0.0, duration_sec) * info.samplerate))
    frame_count = min(frame_count, max(0, info.frames - start_frame))
    if frame_count <= 0:
        raise TransitionRenderError(
            f"Requested audio window is outside {path.name} "
            f"(start={start_sec:.2f}s, duration={duration_sec:.2f}s, file={info.duration:.2f}s)."
        )
    try:
        with sf.SoundFile(str(path), mode="r") as handle:
            handle.seek(start_frame)
            data = handle.read(frames=frame_count, dtype="float32", always_2d=True)
    except Exception as exc:
        raise TransitionRenderError(f"Failed to read {path.name}: {exc}") from exc
    if data.size == 0:
        raise TransitionRenderError(f"No samples decoded from {path.name}.")
    return np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)


def _resample(data: np.ndarray, source_sr: int, target_sr: int) -> np.ndarray:
    """Rational resampling with SciPy (avoids optional LGPL soxr backend)."""
    if source_sr == target_sr:
        return data.astype(np.float32, copy=False)
    gcd = math.gcd(int(target_sr), int(source_sr))
    up = int(target_sr) // gcd
    down = int(source_sr) // gcd
    if up > 2000 or down > 2000:
        # Fall back to a two-step resample for extreme ratios.
        mid_sr = int(clamp(target_sr, MIN_SAMPLE_RATE, MAX_SAMPLE_RATE))
        step1 = _resample_poly_simple(data, up=mid_sr, down=source_sr)
        return _resample_poly_simple(step1, up=target_sr, down=mid_sr)
    return _resample_poly_simple(data, up=up, down=down)


def _resample_poly_simple(data: np.ndarray, up: int, down: int) -> np.ndarray:
    if data.ndim == 1:
        return signal.resample_poly(data, up, down, axis=0).astype(np.float32)
    return np.column_stack(
        [signal.resample_poly(data[:, ch], up, down) for ch in range(data.shape[1])]
    ).astype(np.float32)


def _match_channels(data: np.ndarray, target_channels: int) -> np.ndarray:
    if data.shape[1] == target_channels:
        return data
    if target_channels == 1:
        return np.mean(data, axis=1, keepdims=True).astype(np.float32)
    # Mono -> stereo: duplicate identically (balanced, no artificial panning).
    return np.repeat(data[:, :1], target_channels, axis=1).astype(np.float32)


def _time_stretch(data: np.ndarray, factor: float, sr: int) -> tuple[np.ndarray, float]:
    """Pitch-preserving phase-vocoder stretch; returns (audio, artifact_score)."""
    if abs(factor - 1.0) < 0.001 or data.shape[0] < 2048:
        return data.astype(np.float32), 1.0
    stretched_channels = []
    for ch in range(data.shape[1]):
        try:
            out = librosa.effects.time_stretch(data[:, ch].astype(np.float32), rate=factor)
        except Exception as exc:
            raise TransitionRenderError(f"Time stretching failed: {exc}") from exc
        stretched_channels.append(out)
    min_len = min(ch.size for ch in stretched_channels)
    stretched = np.column_stack([ch[:min_len] for ch in stretched_channels]).astype(np.float32)
    # Measure transient preservation as a simple quality heuristic.
    original_env = librosa.onset.onset_strength(y=_to_mono(data), sr=sr)
    stretched_env = librosa.onset.onset_strength(y=_to_mono(stretched), sr=sr)
    n = min(original_env.size, stretched_env.size)
    if n > 4:
        corr = float(np.corrcoef(original_env[:n], stretched_env[:n])[0, 1])
        artifact_score = round(clamp(0.5 + 0.5 * corr, 0.0, 1.0), 4) if np.isfinite(corr) else 0.5
    else:
        artifact_score = 0.5
    return stretched, artifact_score


def _band_split(data: np.ndarray, crossover_hz: float, sr: int) -> tuple[np.ndarray, np.ndarray]:
    nyquist = sr / 2.0
    cutoff = clamp(float(crossover_hz), 30.0, nyquist - 100.0)
    sos_low = signal.butter(4, cutoff, btype="lowpass", fs=sr, output="sos")
    sos_high = signal.butter(4, cutoff, btype="highpass", fs=sr, output="sos")
    low = signal.sosfiltfilt(sos_low, data, axis=0).astype(np.float32)
    high = signal.sosfiltfilt(sos_high, data, axis=0).astype(np.float32)
    return low, high


def _filter_simple(data: np.ndarray, kind: str, cutoff_hz: float, sr: int) -> np.ndarray:
    nyquist = sr / 2.0
    cutoff = clamp(float(cutoff_hz), 25.0, nyquist - 100.0)
    sos = signal.butter(2, cutoff, btype=kind, fs=sr, output="sos")
    return signal.sosfiltfilt(sos, data, axis=0).astype(np.float32)


def _db_to_gain(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def _fade_envelope(n: int, curve: str, direction: str) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n, dtype=np.float64)
    if "equal" in curve.lower() or "exp" in curve.lower():
        envelope = np.cos(t * math.pi / 2.0) if direction == "out" else np.sin(t * math.pi / 2.0)
    else:
        envelope = 1.0 - t if direction == "out" else t
    return envelope.astype(np.float32)


def _soft_limit(data: np.ndarray, threshold: float = MAX_SAFE_PEAK) -> tuple[np.ndarray, bool]:
    peak = float(np.max(np.abs(data))) if data.size else 0.0
    if peak <= threshold:
        return data.astype(np.float32), False
    # Smooth tanh soft-knee above threshold, followed by safe peak normalization.
    knee = threshold * 0.8
    risky = np.abs(data) > knee
    limited = data.copy()
    excess = (np.abs(data[risky]) - knee) / max(threshold - knee, 1e-6)
    limited[risky] = np.sign(data[risky]) * (
        knee + (threshold - knee) * np.tanh(excess)
    )
    final_peak = float(np.max(np.abs(limited)))
    if final_peak > threshold:
        limited *= threshold / final_peak
    return limited.astype(np.float32), True


def _k_weighted_rms_loudness(data: np.ndarray, sr: int) -> float | None:
    mono = _to_mono(data)
    if mono.size < 64:
        return None
    b, a = _k_weighting_coefficients(float(sr))
    try:
        filtered = signal.lfilter(b, a, mono)
    except (ValueError, np.linalg.LinAlgError):
        return None
    mean_square = float(np.mean(filtered**2))
    if mean_square <= 1e-12:
        return -70.0
    return -0.691 + 10.0 * math.log10(mean_square)


class TransitionRenderer:
    """Render a real audio file described by a :class:`TransitionPlan`."""

    def __init__(self, ffmpeg_bin: str = "", ffprobe_bin: str = ""):
        # Kept for constructor compatibility with existing MusicLibrary callers.
        self.ffmpeg_bin = ffmpeg_bin
        self.ffprobe_bin = ffprobe_bin

    def probe_duration(self, path: Path) -> float | None:
        try:
            info = _info(path)
        except TransitionRenderError:
            return None
        return round(float(info.duration), 3) if info.duration > 0 else None

    def probe_loudness_db(self, path: Path) -> float | None:
        """Streaming approximate integrated loudness in LUFS (K-weighted RMS)."""
        try:
            with sf.SoundFile(str(path), mode="r") as handle:
                sr = int(handle.samplerate)
                b, a = _k_weighting_coefficients(float(sr))
                zi = np.zeros(max(len(a), len(b)) - 1, dtype=np.float64)
                sum_sq = 0.0
                total = 0
                while True:
                    block = handle.read(frames=RENDER_BLOCK_FRAMES, dtype="float32")
                    if block.size == 0:
                        break
                    mono = _to_mono(block).astype(np.float64)
                    filtered, zi = signal.lfilter(b, a, mono, zi=zi)
                    sum_sq += float(np.sum(filtered**2))
                    total += filtered.size
        except Exception:
            return None
        if total == 0:
            return None
        mean_square = sum_sq / total
        if mean_square <= 1e-12:
            return -70.0
        return round(-0.691 + 10.0 * math.log10(mean_square), 2)

    def render(
        self,
        *,
        from_audio: Path,
        to_audio: Path,
        plan: TransitionPlan,
        output_path: Path,
    ) -> RenderResult:
        suffix = output_path.suffix.lower()
        if suffix not in {".wav", ".flac"}:
            raise TransitionRenderError(
                f"Unsupported output format {suffix or '(none)'!r}; use .wav or .flac."
            )

        from_info = _info(from_audio)
        to_info = _info(to_audio)
        target_sr = int(from_info.samplerate)
        channels = max(int(from_info.channels), int(to_info.channels))

        overlap = clamp(float(plan.overlap_sec), 0.5, 60.0)
        from_window = clamp(float(plan.from_window_sec), overlap + 0.05, 600.0)
        to_window = clamp(float(plan.to_window_sec), overlap + 0.05, 600.0)
        start = max(0.0, float(plan.transition_start_sec))
        tempo_factor = clamp(float(plan.tempo_factor), 0.85, 1.18)

        notes: list[str] = []
        # Read only the required windows, then align sample rate and channels.
        prev = _read_window(from_audio, start, from_window)
        prev = _match_channels(_resample(prev, int(from_info.samplerate), target_sr), channels)

        # To get `to_window` seconds of output after stretching by tempo_factor,
        # read `to_window * tempo_factor` seconds of source audio.
        source_next_sec = min(to_info.duration, to_window * tempo_factor)
        next_audio = _read_window(to_audio, 0.0, source_next_sec)
        next_audio = _match_channels(
            _resample(next_audio, int(to_info.samplerate), target_sr), channels
        )
        tempo_stretch_used = abs(tempo_factor - 1.0) >= 0.001
        stretch_score = 1.0
        if tempo_stretch_used:
            next_audio, stretch_score = _time_stretch(next_audio, tempo_factor, target_sr)
            notes.append(
                f"Pitch-preserving phase-vocoder stretch {tempo_factor:.4f}x "
                f"(transient-preservation heuristic {stretch_score:.2f})."
            )
            if stretch_score < 0.45:
                notes.append("Time-stretch artifact risk elevated; consider a shorter overlap.")
        if next_audio.shape[0] < int(overlap * target_sr):
            overlap = min(overlap, next_audio.shape[0] / float(target_sr))
        target_len = min(
            max(prev.shape[0], int(round(to_window * target_sr))),
            prev.shape[0],
        )
        # Pad short signals rather than silently truncating the requested plan.
        if prev.shape[0] < target_len:
            prev = np.pad(prev, ((0, target_len - prev.shape[0]), (0, 0)))
        else:
            prev = prev[:target_len]
        if next_audio.shape[0] < target_len:
            next_audio = np.pad(next_audio, ((0, target_len - next_audio.shape[0]), (0, 0)))
        else:
            next_audio = next_audio[:target_len]

        volume = plan.volume_automation or {}
        eq = plan.eq_plan or {}
        apply_eq = bool(eq.get("apply_eq", True))
        crossover = float(eq.get("bass_crossover_hz", 180.0))
        duck_prev_db = float(eq.get("duck_prev_bass_db", -1.0))
        duck_next_db = float(eq.get("duck_next_bass_db", -1.0))
        highpass_hz = float(eq.get("highpass_next_hz", 30.0))
        lowpass_hz = float(eq.get("lowpass_prev_hz", min(18000.0, target_sr / 2 - 200)))

        # Loudness matching: compare K-weighted levels of the two windows.
        prev_loudness = _k_weighted_rms_loudness(prev, target_sr)
        next_loudness = _k_weighted_rms_loudness(next_audio, target_sr)
        gain_next_db = float(volume.get("to_gain_db", 0.0) or 0.0)
        if prev_loudness is not None and next_loudness is not None:
            measured_delta = prev_loudness - next_loudness
            gain_next_db = clamp(measured_delta, -6.0, 6.0)
            notes.append(f"Loudness matched incoming window by {gain_next_db:+.2f} dB.")
        elif gain_next_db:
            notes.append(f"Applied planned incoming gain {gain_next_db:+.2f} dB.")
        next_audio = next_audio * _db_to_gain(clamp(gain_next_db, -12.0, 12.0))
        prev = prev * _db_to_gain(float(volume.get("from_gain_db", 0.0) or 0.0))

        if apply_eq:
            highpass_hz = clamp(highpass_hz, 25.0, target_sr / 2 - 200)
            lowpass_hz = clamp(lowpass_hz, 200.0, target_sr / 2 - 200)
            next_audio = _filter_simple(next_audio, "highpass", highpass_hz, target_sr)
            prev = _filter_simple(prev, "lowpass", lowpass_hz, target_sr)

            # Duck only the bass band during the overlap using a smooth envelope.
            overlap_start = max(0, target_len - int(round(overlap * target_sr)))
            env = np.zeros(target_len, dtype=np.float32)
            duck_len = target_len - overlap_start
            if duck_len > 2:
                env[overlap_start:] = _fade_envelope(duck_len, "equal", "in")
            prev_low, prev_high = _band_split(prev, crossover, target_sr)
            next_low, next_high = _band_split(next_audio, crossover, target_sr)
            prev = prev_high + prev_low * (1.0 + env[:, None] * (_db_to_gain(duck_prev_db) - 1.0))
            next_audio = next_high + next_low * (
                1.0 + env[:, None] * (_db_to_gain(duck_next_db) - 1.0)
            )
            notes.append(
                f"Bass-conscious EQ applied at {crossover:.0f} Hz "
                f"({duck_prev_db:+.1f}/{duck_next_db:+.1f} dB duck)."
            )

        # Crossfade envelope over the overlap region.
        overlap_samples = max(2, min(target_len, int(round(overlap * target_sr))))
        fade_start = target_len - overlap_samples
        from_curve = str(volume.get("from_curve", "equal_power_out"))
        to_curve = str(volume.get("to_curve", "equal_power_in"))
        fade_out = _fade_envelope(overlap_samples, from_curve, "out")
        fade_in = _fade_envelope(overlap_samples, to_curve, "in")

        mix = prev.copy()
        # Only the outgoing track plays before the overlap begins.
        mix[fade_start:] = (
            prev[fade_start:] * fade_out[:, None]
            + next_audio[fade_start:] * fade_in[:, None]
        )

        # Short anti-click fades on the outer edges.
        edge = min(int(0.03 * target_sr), target_len // 4)
        if edge > 1:
            mix[:edge] *= _fade_envelope(edge, "linear", "in")[:, None]
            mix[-edge:] *= _fade_envelope(edge, "linear", "out")[:, None]

        # Target loudness normalization then safe peak limiting.
        if volume.get("normalize_loudness", True):
            target_lufs = float(volume.get("target_lufs", -14.0) or -14.0)
            current_lufs = _k_weighted_rms_loudness(mix, target_sr)
            if current_lufs is not None and -70.0 < current_lufs < 0.0:
                adjustment = clamp(target_lufs - current_lufs, -8.0, 8.0)
                mix = mix * _db_to_gain(adjustment)
                notes.append(f"Normalized mix toward {target_lufs:.1f} LUFS ({adjustment:+.2f} dB).")

        mix, applied_limiter = _soft_limit(mix)
        peak = float(np.max(np.abs(mix))) if mix.size else 0.0
        peak_dbfs = round(20.0 * math.log10(max(peak, 1e-7)), 2)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        subtype = "PCM_16"
        if suffix == ".wav" and "PCM_24" in sf.available_subtypes("WAV"):
            subtype = "PCM_24"
        elif suffix == ".flac" and "PCM_24" in sf.available_subtypes("FLAC"):
            subtype = "PCM_24"
        try:
            sf.write(str(output_path), mix, target_sr, format=suffix[1:].upper(), subtype=subtype)
        except Exception as exc:
            raise TransitionRenderError(f"Failed to write {output_path.name}: {exc}") from exc

        # Verify written file is decodable and peak-safe.
        try:
            written, written_sr = sf.read(str(output_path), dtype="float32", always_2d=True)
        except Exception as exc:
            raise TransitionRenderError(f"Rendered file failed validation: {exc}") from exc
        if written.size == 0 or written_sr != target_sr:
            raise TransitionRenderError("Rendered file failed validation.")
        written_peak = float(np.max(np.abs(written)))
        if written_peak > 1.0:
            raise TransitionRenderError("Rendered file peaked above 0 dBFS; clipping detected.")

        return RenderResult(
            output_path=output_path,
            duration_sec=round(written.shape[0] / float(target_sr), 3),
            sample_rate=target_sr,
            channels=channels,
            peak_dbfs=peak_dbfs,
            applied_limiter=applied_limiter,
            tempo_stretch_used=tempo_stretch_used,
            quality_notes=notes,
        )
