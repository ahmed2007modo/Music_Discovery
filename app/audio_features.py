"""Real audio analysis and outro/intro compatibility using Librosa/SciPy/SoundFile.

This module measures actual uploaded audio. It never fabricates values: features
that cannot be measured reliably are reported as ``None`` with accompanying
warnings. It does no stem separation or vocal isolation; vocal activity is only
a signal-based likelihood estimate.

All reads use :class:`soundfile.SoundFile` block iteration so large files are not
loaded wholesale into memory. A downmixed, fixed-rate analysis signal is kept in
memory only for rhythm/chroma analysis (22050 Hz mono float32 by default).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy import signal

from app.metrics import clamp

ANALYSIS_SR = 22050
BLOCK_FRAMES = 22050 * 4  # 4 seconds per read block
MAX_ANALYSIS_SECONDS = 900.0  # cap in-memory rhythm analysis for very long files


class AudioAnalysisError(ValueError):
    """Raised when an audio file cannot be decoded or analyzed."""


def audio_fingerprint(path: Path) -> str:
    """Return a stable fingerprint based on path, size and modification time."""
    stat = path.stat()
    raw = f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def _k_weighting_coefficients(sample_rate: float) -> tuple[np.ndarray, np.ndarray]:
    """ITU-R BS.1770 K-weighting (pre-filter + RLB high-pass) as a digital biquad.

    Used to produce an approximate integrated loudness in LUFS from RMS. This is
    an estimate, not a full gated EBU R128 measurement.
    """
    if sample_rate < 1000:
        return np.array([1.0]), np.array([1.0])
    # Pre-filter shelf (approximately +4 dB above ~1.5 kHz) and RLB high-pass
    # at ~38 Hz, implemented via a single high-pass plus a mild high shelf.
    sos_hp = signal.butter(2, 38.0, btype="highpass", fs=sample_rate, output="sos")
    sos_shelf = signal.butter(
        1, 1500.0, btype="highpass", fs=sample_rate, output="sos"
    )
    # Combine into equivalent b/a for repeated use on short buffers.
    b1, a1 = signal.sos2tf(sos_hp)
    b2, a2 = signal.sos2tf(sos_shelf)
    b = np.convolve(b1, b2)
    a = np.convolve(a1, a2)
    return b, a


def k_weighted_loudness_lufs(data: np.ndarray, sample_rate: float) -> float | None:
    """Approximate integrated loudness (LUFS) using K-weighted mean square."""
    if data.size == 0 or sample_rate <= 0:
        return None
    mono = _to_mono(data)
    b, a = _k_weighting_coefficients(sample_rate)
    try:
        filtered = signal.lfilter(b, a, mono)
    except (ValueError, np.linalg.LinAlgError):
        return None
    mean_square = float(np.mean(filtered**2))
    if mean_square <= 1e-12:
        return -70.0
    return round(-0.691 + 10.0 * math.log10(mean_square), 2)


def _to_mono(data: np.ndarray) -> np.ndarray:
    if data.ndim == 1:
        return np.asarray(data, dtype=np.float32)
    return np.mean(np.asarray(data, dtype=np.float32), axis=1)


def _safe_float(value: object, digits: int = 4) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return round(number, digits)


@dataclass(frozen=True)
class SegmentAnalysis:
    """Measured descriptors for one estimated song section."""

    start_sec: float
    end_sec: float
    rms_energy: float | None = None  # normalized 0..1 relative to track peak RMS
    rms_dbfs: float | None = None
    loudness_lufs: float | None = None
    spectral_centroid_hz: float | None = None
    spectral_bandwidth_hz: float | None = None
    spectral_contrast: float | None = None
    spectral_flatness: float | None = None
    zero_crossing_rate: float | None = None
    onset_strength: float | None = None
    low_band_energy: float | None = None  # < 180 Hz
    vocal_band_energy: float | None = None  # 300 - 3400 Hz
    high_band_energy: float | None = None  # > 4000 Hz
    mfcc_mean: list[float] = field(default_factory=list)
    chroma_mean: list[float] = field(default_factory=list)
    vocal_activity_likelihood: float | None = None
    percussive_activity: float | None = None
    bpm: float | None = None
    beat_confidence: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class AudioAnalysis:
    """Full measured analysis of one audio file."""

    song_id: str
    fingerprint: str
    sample_rate: int
    channels: int
    duration_sec: float
    analysis_sample_rate: int
    bpm: float | None
    beat_positions_sec: list[float]
    beat_confidence: float | None
    tempo_stability: float | None
    key_camelot: str | None
    key_confidence: float | None
    loudness_lufs: float | None
    peak_dbfs: float | None
    rms_dbfs: float | None
    spectral_centroid_hz: float | None
    spectral_bandwidth_hz: float | None
    spectral_contrast: float | None
    zero_crossing_rate: float | None
    mfcc_mean: list[float]
    chroma_mean: list[float]
    segments: dict[str, SegmentAnalysis]
    segment_boundaries_sec: list[float]
    warnings: list[str]
    analysis_source: str = "librosa_real_audio"

    @property
    def is_available(self) -> bool:
        return self.bpm is not None and bool(self.segments)

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["segments"] = {
            name: segment.to_dict() for name, segment in self.segments.items()
        }
        payload["is_available"] = self.is_available
        return payload


# Krumhansl-Schmuckler key profiles (major/minor) for key estimation.
_MAJOR_PROFILE = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
)
_MINOR_PROFILE = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
)
_PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_CAMELOT_MAJOR = [
    "8B", "3B", "10B", "5B", "12B", "7B", "2B", "9B", "4B", "11B", "6B", "1B"
]
_CAMELOT_MINOR = [
    "5A", "12A", "7A", "2A", "9A", "4A", "11A", "6A", "1A", "8A", "3A", "10A"
]


def estimate_key_from_chroma(chroma: np.ndarray) -> tuple[str | None, float | None]:
    """Estimate Camelot key by correlating mean chroma with tonal profiles.

    Returns ``(camelot, confidence)``; low correlation yields ``None`` so that
    unreliable keys are reported as unavailable.
    """
    vec = np.asarray(chroma, dtype=np.float64)
    if vec.size != 12 or not np.all(np.isfinite(vec)):
        return None, None
    if float(np.std(vec)) < 1e-6:
        return None, None

    def correlation(profile: np.ndarray) -> np.ndarray:
        x = vec - np.mean(vec)
        p = profile - np.mean(profile)
        denom = float(np.linalg.norm(x) * np.linalg.norm(p))
        if denom <= 1e-12:
            return np.zeros(12)
        return np.array(
            [float(np.dot(np.roll(x, -shift), p) / denom) for shift in range(12)]
        )

    major = correlation(_MAJOR_PROFILE)
    minor = correlation(_MINOR_PROFILE)
    best_major = int(np.argmax(major))
    best_minor = int(np.argmax(minor))
    if major[best_major] >= minor[best_minor]:
        pitch, score = best_major, float(major[best_major])
        code = _CAMELOT_MAJOR[pitch]
    else:
        pitch, score = best_minor, float(minor[best_minor])
        code = _CAMELOT_MINOR[pitch]
    if score < 0.35:
        return None, round(score, 4)
    return code, round(score, 4)


def _band_energies(spectrum: np.ndarray, freqs: np.ndarray) -> tuple[float, float, float]:
    power = np.abs(spectrum) ** 2
    total = float(np.sum(power))
    if total <= 1e-12:
        return 0.0, 0.0, 0.0
    low = float(np.sum(power[freqs < 180.0])) / total
    vocal = float(np.sum(power[(freqs >= 300.0) & (freqs <= 3400.0)])) / total
    high = float(np.sum(power[freqs > 4000.0])) / total
    return low, vocal, high


def _segment_descriptors(
    signal_mono: np.ndarray,
    sample_rate: int,
    onset_env: np.ndarray,
    hop_length: int,
    rms_reference: float,
    beat_positions: np.ndarray,
    start_sec: float,
    end_sec: float,
) -> SegmentAnalysis:
    """Measure spectral, rhythmic and energy descriptors in a time slice."""
    start = max(0, int(round(start_sec * sample_rate)))
    end = min(signal_mono.size, int(round(end_sec * sample_rate)))
    if end - start < max(1024, int(0.15 * sample_rate)):
        return SegmentAnalysis(start_sec=round(start_sec, 3), end_sec=round(end_sec, 3))
    chunk = signal_mono[start:end]
    if float(np.max(np.abs(chunk))) < 1e-6:
        return SegmentAnalysis(
            start_sec=round(start_sec, 3),
            end_sec=round(end_sec, 3),
            rms_energy=0.0,
            rms_dbfs=-70.0,
            loudness_lufs=-70.0,
            zero_crossing_rate=0.0,
        )

    n_fft = min(2048, max(512, int(2 ** math.floor(math.log2(chunk.size)))))
    hop = max(256, n_fft // 4)
    try:
        stft = np.abs(librosa.stft(chunk, n_fft=n_fft, hop_length=hop))
    except Exception as exc:  # pragma: no cover - defensive against odd lengths
        raise AudioAnalysisError(f"STFT failed on audio segment: {exc}") from exc
    power = stft**2
    freqs = librosa.fft_frequencies(sr=sample_rate, n_fft=n_fft)
    mean_power = np.mean(power, axis=1)

    centroid = _safe_float(
        float(np.sum(freqs * mean_power) / max(1e-12, np.sum(mean_power))), 2
    )
    spread = np.sqrt(
        np.maximum(0.0, np.sum(((freqs[:, None] - (centroid or 0.0)) ** 2) * power))
        / max(1e-12, np.sum(power))
    )
    bandwidth = _safe_float(float(np.mean(spread)), 2)
    try:
        contrast = _safe_float(float(np.mean(librosa.feature.spectral_contrast(S=stft, sr=sample_rate))))
    except Exception:
        contrast = None
    try:
        flatness = _safe_float(float(np.mean(librosa.feature.spectral_flatness(S=stft))))
    except Exception:
        flatness = None
    try:
        mfcc = librosa.feature.mfcc(S=librosa.power_to_db(power + 1e-10), n_mfcc=13)
        mfcc_mean = [round(float(v), 4) for v in np.mean(mfcc, axis=1)]
    except Exception:
        mfcc_mean = []
    try:
        chroma = librosa.feature.chroma_stft(S=power, sr=sample_rate)
        chroma_mean = [round(float(v), 4) for v in np.mean(chroma, axis=1)]
    except Exception:
        chroma_mean = []

    low, vocal_band, high = _band_energies(mean_power, freqs)
    rms = float(np.sqrt(np.mean(chunk**2)))
    rms_dbfs = _safe_float(20.0 * math.log10(max(rms, 1e-7)), 2)
    normalized_rms = _safe_float(clamp(rms / max(rms_reference, 1e-7), 0.0, 1.5))
    loudness = k_weighted_loudness_lufs(chunk, sample_rate)
    zcr = _safe_float(float(np.mean(librosa.feature.zero_crossing_rate(chunk))))

    # Onset strength in this slice (frames aligned to hop_length).
    first_frame = int(start / hop_length)
    last_frame = min(onset_env.size, int(math.ceil(end / hop_length)))
    onset = (
        _safe_float(float(np.mean(onset_env[first_frame:last_frame])))
        if last_frame > first_frame
        else None
    )

    # Vocal activity likelihood (heuristic, NOT stem separation):
    # sustained mid-band harmonic prominence + moderate spectral flatness +
    # lower percussive onset density.
    mid_ratio = vocal_band / max(low + vocal_band + high, 1e-9)
    harmonicity = 1.0 - min(1.0, (flatness if flatness is not None else 0.5))
    onset_density = min(1.0, (onset or 0.0) * 4.0)
    vocal_likelihood = _safe_float(
        clamp(0.55 * mid_ratio + 0.30 * harmonicity - 0.25 * onset_density, 0.0, 1.0)
    )
    percussive_activity = _safe_float(
        clamp(0.65 * onset_density + 0.35 * low, 0.0, 1.0)
    )

    # Local beat confidence: proportion of beats detected inside this segment.
    in_slice = beat_positions[
        (beat_positions >= start_sec) & (beat_positions <= end_sec)
    ]
    expected_beats = max(1.0, (end_sec - start_sec) * (float(np.median(np.diff(beat_positions))) ** -1))
    if beat_positions.size > 1 and expected_beats > 0:
        local_confidence = _safe_float(clamp(len(in_slice) / expected_beats, 0.0, 1.0))
    else:
        local_confidence = None
    local_tempo = (
        _safe_float(60.0 / float(np.median(np.diff(in_slice))), 2)
        if in_slice.size >= 3
        else None
    )

    return SegmentAnalysis(
        start_sec=round(start_sec, 3),
        end_sec=round(end_sec, 3),
        rms_energy=normalized_rms,
        rms_dbfs=rms_dbfs,
        loudness_lufs=loudness,
        spectral_centroid_hz=centroid,
        spectral_bandwidth_hz=bandwidth,
        spectral_contrast=contrast,
        spectral_flatness=flatness,
        zero_crossing_rate=zcr,
        onset_strength=onset,
        low_band_energy=_safe_float(low),
        vocal_band_energy=_safe_float(vocal_band),
        high_band_energy=_safe_float(high),
        mfcc_mean=mfcc_mean,
        chroma_mean=chroma_mean,
        vocal_activity_likelihood=vocal_likelihood,
        percussive_activity=percussive_activity,
        bpm=local_tempo,
        beat_confidence=local_confidence,
    )


def _read_analysis_signal(path: Path, target_sr: int) -> tuple[np.ndarray, int, int, float, float]:
    """Stream a file and return a mono downsampled analysis signal + file metadata."""
    try:
        with sf.SoundFile(str(path), mode="r") as handle:
            sample_rate = int(handle.samplerate)
            channels = int(handle.channels)
            frames = int(handle.frames)
            duration = frames / float(sample_rate) if sample_rate > 0 else 0.0
            if sample_rate <= 0 or frames <= 0:
                raise AudioAnalysisError("Audio file has invalid sample rate or zero frames")
            max_frames = min(frames, int(MAX_ANALYSIS_SECONDS * sample_rate))
            effective_duration = max_frames / float(sample_rate)
            decimation = max(1, int(round(sample_rate / float(target_sr))))
            actual_sr = sample_rate / float(decimation)
            hop = BLOCK_FRAMES - (BLOCK_FRAMES % decimation)
            pieces: list[np.ndarray] = []
            peak = 0.0
            read_frames = 0
            while read_frames < max_frames:
                count = min(hop, max_frames - read_frames)
                block = handle.read(frames=count, dtype="float32", always_2d=True)
                if block.size == 0:
                    break
                read_frames += block.shape[0]
                peak = max(peak, float(np.max(np.abs(block))))
                mono = np.mean(block, axis=1)
                # Simple anti-alias low-pass before decimation.
                if decimation > 1 and actual_sr / 2.0 < sample_rate / 2.0:
                    sos = signal.butter(
                        4,
                        min(0.95 * actual_sr / 2.0, sample_rate / 2.0 - 1.0),
                        btype="lowpass",
                        fs=sample_rate,
                        output="sos",
                    )
                    mono = signal.sosfiltfilt(sos, mono) if mono.size > 15 else mono
                pieces.append(mono[::decimation])
            if not pieces:
                raise AudioAnalysisError("Audio file contains no readable samples")
            analysis_signal = np.concatenate(pieces).astype(np.float32)
    except AudioAnalysisError:
        raise
    except Exception as exc:
        raise AudioAnalysisError(f"Could not decode {path.name}: {exc}") from exc
    return analysis_signal, int(round(actual_sr)), channels, duration, peak


def _estimate_segments(
    signal_mono: np.ndarray,
    sample_rate: int,
    onset_env: np.ndarray,
    hop_length: int,
    rms_reference: float,
    beat_positions: np.ndarray,
    warnings: list[str],
) -> tuple[dict[str, SegmentAnalysis], list[float]]:
    """Estimate intro/middle/outro boundaries from signal characteristics.

    Uses cumulative onset-energy change points plus energy/spectral contrast,
    never fixed-length assumptions. Boundaries are constrained to leave a
    measurable intro and outro when the file is long enough.
    """
    duration = signal_mono.size / float(sample_rate)
    if duration < 4.0:
        warnings.append("Audio shorter than 4 s; intro/outro segmentation is unreliable.")
        single = _segment_descriptors(
            signal_mono, sample_rate, onset_env, hop_length, rms_reference,
            beat_positions, 0.0, duration,
        )
        return {"intro": single, "middle": single, "outro": single}, [0.0, duration]

    frame_times = librosa.frames_to_time(
        np.arange(onset_env.size), sr=sample_rate, hop_length=hop_length
    )
    # Smooth onset envelope to find structural change regions.
    smooth = np.convolve(onset_env, np.ones(9) / 9.0, mode="same")
    # Statistical change-point score: absolute difference of local means.
    window = max(3, min(24, int(1.0 * sample_rate / hop_length)))
    kernel = np.ones(window) / float(window)
    left = np.convolve(smooth, kernel, mode="same")
    right = np.roll(left, -window)
    score = np.abs(right - left)
    score[:window] = 0.0
    score[-window:] = 0.0

    # First structural boundary (intro end): earliest significant rise in
    # onset/energy density after a minimum intro length.
    min_intro = min(0.12 * duration, 20.0)
    max_intro = min(0.45 * duration, 60.0)
    min_outro = min(0.12 * duration, 20.0)
    max_outro = min(0.40 * duration, 45.0)
    threshold = float(np.percentile(score, 80)) if np.max(score) > 0 else 0.0
    if threshold <= 1e-9:
        intro_end = duration * 0.25
        outro_start = duration * 0.78
        warnings.append("Low structural variation; segment boundaries fall back to energy quartiles.")
    else:
        intro_candidates = np.flatnonzero(
            (frame_times >= min_intro) & (frame_times <= max_intro) & (score >= threshold)
        )
        intro_end = float(frame_times[intro_candidates[0]]) if intro_candidates.size else duration * 0.25
        outro_candidates = np.flatnonzero(
            (frame_times >= max(intro_end + 2.0, duration - max_outro))
            & (frame_times <= duration - min_outro)
            & (score >= threshold)
        )
        outro_start = float(frame_times[outro_candidates[-1]]) if outro_candidates.size else duration * 0.78

    intro_end = clamp(intro_end, 1.0, max(1.0, duration - 4.0))
    outro_start = clamp(outro_start, intro_end + 1.0, max(intro_end + 1.0, duration - 1.0))

    segments = {
        "intro": _segment_descriptors(
            signal_mono, sample_rate, onset_env, hop_length, rms_reference,
            beat_positions, 0.0, intro_end,
        ),
        "middle": _segment_descriptors(
            signal_mono, sample_rate, onset_env, hop_length, rms_reference,
            beat_positions, intro_end, outro_start,
        ),
        "outro": _segment_descriptors(
            signal_mono, sample_rate, onset_env, hop_length, rms_reference,
            beat_positions, outro_start, duration,
        ),
    }
    return segments, [0.0, round(intro_end, 3), round(outro_start, 3), round(duration, 3)]


def analyze_audio_file(path: Path, song_id: str) -> AudioAnalysis:
    """Run full real audio analysis on ``path``."""
    warnings: list[str] = []
    signal_mono, sr, channels, duration, peak = _read_analysis_signal(
        path, ANALYSIS_SR
    )
    if signal_mono.size < int(0.2 * sr):
        raise AudioAnalysisError("Audio is too short to analyze (< 0.2 s).")

    hop_length = 512
    rms = librosa.feature.rms(y=signal_mono, hop_length=hop_length)[0]
    rms_reference = float(np.percentile(rms, 95)) if rms.size else 0.0
    onset_env = librosa.onset.onset_strength(y=signal_mono, sr=sr, hop_length=hop_length)

    bpm: float | None = None
    beat_frames: np.ndarray = np.array([], dtype=int)
    beat_confidence: float | None = None
    tempo_stability: float | None = None
    try:
        tempo, beat_frames = librosa.beat.beat_track(
            onset_envelope=onset_env, sr=sr, hop_length=hop_length
        )
        bpm_value = float(np.atleast_1d(tempo)[0])
        if 40.0 <= bpm_value <= 240.0:
            bpm = round(bpm_value, 2)
        else:
            warnings.append("Estimated tempo outside 40-240 BPM; marked unavailable.")
        beat_positions = librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop_length)
        if beat_positions.size >= 4:
            intervals = np.diff(beat_positions)
            expected = 60.0 / bpm_value if bpm_value > 0 else 0.0
            if expected > 0:
                beat_confidence = _safe_float(
                    clamp(1.0 - float(np.mean(np.abs(intervals - expected))) / expected, 0.0, 1.0)
                )
                tempo_stability = _safe_float(
                    clamp(1.0 - float(np.std(intervals)) / expected, 0.0, 1.0)
                )
    except Exception as exc:
        warnings.append(f"Beat tracking failed: {exc}")

    beat_positions_sec = [
        round(float(t), 3)
        for t in librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop_length)
    ]

    try:
        chroma = librosa.feature.chroma_cqt(y=signal_mono, sr=sr, hop_length=hop_length)
        chroma_mean = [round(float(v), 4) for v in np.mean(chroma, axis=1)]
        key_camelot, key_confidence = estimate_key_from_chroma(np.array(chroma_mean))
    except Exception as exc:
        chroma_mean = []
        key_camelot, key_confidence = None, None
        warnings.append(f"Chroma/key estimation failed: {exc}")
    if key_camelot is None:
        warnings.append("Musical key estimate unavailable or low confidence.")

    try:
        mfcc = librosa.feature.mfcc(y=signal_mono, sr=sr, n_mfcc=13, hop_length=hop_length)
        mfcc_mean = [round(float(v), 4) for v in np.mean(mfcc, axis=1)]
    except Exception:
        mfcc_mean = []
        warnings.append("MFCC extraction failed.")

    try:
        centroid = _safe_float(
            float(np.mean(librosa.feature.spectral_centroid(y=signal_mono, sr=sr, hop_length=hop_length))), 2
        )
        bandwidth = _safe_float(
            float(np.mean(librosa.feature.spectral_bandwidth(y=signal_mono, sr=sr, hop_length=hop_length))), 2
        )
        contrast = _safe_float(
            float(np.mean(librosa.feature.spectral_contrast(y=signal_mono, sr=sr, hop_length=hop_length)))
        )
    except Exception:
        centroid = bandwidth = contrast = None
    zcr = _safe_float(float(np.mean(librosa.feature.zero_crossing_rate(signal_mono, hop_length=hop_length))))
    rms_mean = float(np.sqrt(np.mean(signal_mono**2)))
    rms_dbfs = _safe_float(20.0 * math.log10(max(rms_mean, 1e-7)), 2)
    loudness = k_weighted_loudness_lufs(signal_mono, sr)
    peak_dbfs = -70.0 if peak < 1e-6 else _safe_float(20.0 * math.log10(peak), 2)
    if beat_confidence is not None and beat_confidence < 0.45:
        warnings.append("Low beat-grid confidence; beat-matched transition may not lock cleanly.")

    segments, boundaries = _estimate_segments(
        signal_mono, sr, onset_env, hop_length, rms_reference,
        np.array(beat_positions_sec, dtype=float), warnings,
    )

    return AudioAnalysis(
        song_id=song_id,
        fingerprint=audio_fingerprint(path),
        sample_rate=sr,
        channels=channels,
        duration_sec=round(duration, 3),
        analysis_sample_rate=sr,
        bpm=bpm,
        beat_positions_sec=beat_positions_sec,
        beat_confidence=beat_confidence,
        tempo_stability=tempo_stability,
        key_camelot=key_camelot,
        key_confidence=key_confidence,
        loudness_lufs=loudness,
        peak_dbfs=peak_dbfs,
        rms_dbfs=rms_dbfs,
        spectral_centroid_hz=centroid,
        spectral_bandwidth_hz=bandwidth,
        spectral_contrast=contrast,
        zero_crossing_rate=zcr,
        mfcc_mean=mfcc_mean,
        chroma_mean=chroma_mean,
        segments=segments,
        segment_boundaries_sec=boundaries,
        warnings=warnings,
    )


def _cosine(a: list[float] | np.ndarray, b: list[float] | np.ndarray) -> float | None:
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    if x.size == 0 or y.size != x.size:
        return None
    denom = float(np.linalg.norm(x) * np.linalg.norm(y))
    if denom <= 1e-12:
        return None
    return clamp(float(np.dot(x, y) / denom), -1.0, 1.0)


def _closeness(a: float | None, b: float | None, tolerance: float) -> float | None:
    if a is None or b is None or tolerance <= 0:
        return None
    return clamp(1.0 - abs(float(a) - float(b)) / tolerance, 0.0, 1.0)


def _camelot_compatibility(a: str | None, b: str | None) -> float | None:
    if not a or not b:
        return None
    try:
        num_a, mode_a = int(a[:-1]), a[-1]
        num_b, mode_b = int(b[:-1]), b[-1]
    except (ValueError, TypeError):
        return None
    if a == b:
        return 1.0
    if mode_a == mode_b and abs(num_a - num_b) in (1, 11):
        return 0.85
    if mode_a == mode_b and abs(num_a - num_b) == 7:
        return 0.70
    if mode_a != mode_b and num_a == num_b:
        return 0.65
    if abs(num_a - num_b) in (1, 11):
        return 0.40
    return 0.20


@dataclass(frozen=True)
class CompatibilityAnalysis:
    """Measured outro(A) -> intro(B) compatibility."""

    score: float
    factors: dict[str, float]
    tempo_ratio: float | None
    beat_alignment: float | None
    bpm_score: float | None
    harmonic_score: float | None
    energy_score: float | None
    spectral_score: float | None
    loudness_delta_db: float | None
    vocal_overlap_risk: str
    bass_clash_risk: str
    half_double_time: bool
    warnings: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


def analyze_compatibility(
    from_analysis: AudioAnalysis,
    to_analysis: AudioAnalysis,
) -> CompatibilityAnalysis:
    """Compare the measured outro of A with the measured intro of B."""
    a = from_analysis.segments.get("outro") or from_analysis.segments.get("middle")
    b = to_analysis.segments.get("intro") or to_analysis.segments.get("middle")
    warnings: list[str] = []
    if a is None or b is None:
        raise AudioAnalysisError("Both tracks need at least one analyzed segment.")

    factors: dict[str, float] = {}
    half_double_time = False
    tempo_ratio: float | None = None
    bpm_a = a.bpm or from_analysis.bpm
    bpm_b = b.bpm or to_analysis.bpm
    bpm_score: float | None = None
    if bpm_a and bpm_b:
        best = 0.0
        best_ratio = 1.0
        best_multiplier = 1.0
        for multiplier in (0.5, 1.0, 2.0):
            candidate = bpm_b * multiplier
            ratio = bpm_a / candidate
            score = _closeness(bpm_a, candidate, bpm_a * 0.20) or 0.0
            if score > best:
                best, best_ratio, best_multiplier = score, ratio, multiplier
        bpm_score = best
        tempo_ratio = best_ratio
        half_double_time = best_multiplier != 1.0
        factors["tempo"] = best
        if half_double_time:
            warnings.append("Half/double-time relationship detected between outro and intro.")
    else:
        warnings.append("BPM unavailable on one or both transition segments.")

    # Beat alignment: compare phases of outro beat grid of A and intro grid of B
    # mapped onto a relative timeline (closest inter-beat phase offset).
    beats_a = np.array(from_analysis.beat_positions_sec, dtype=float)
    beats_b = np.array(to_analysis.beat_positions_sec, dtype=float)
    beat_alignment: float | None = None
    if beats_a.size >= 3 and beats_b.size >= 3:
        period_a = float(np.median(np.diff(beats_a)))
        period_b = float(np.median(np.diff(beats_b)))
        # Effective period of B after proposed tempo adjustment.
        effective_b = period_b / tempo_ratio if tempo_ratio else period_b
        if effective_b > 0:
            # Phase difference modulo beat period, normalized to [0, 1].
            phase_a = (beats_a[-1] % period_a) / period_a
            phase_b = (beats_b[0] % effective_b) / effective_b
            delta = abs(phase_a - phase_b)
            delta = min(delta, 1.0 - delta)
            beat_alignment = round(float(1.0 - 2.0 * delta), 4)
            confidence = min(
                from_analysis.beat_confidence or 0.0,
                to_analysis.beat_confidence or 0.0,
            )
            factors["beat_alignment"] = clamp(beat_alignment * (0.5 + 0.5 * confidence))
    else:
        warnings.append("Beat grids unavailable for phase alignment estimate.")

    harmonic_score = _camelot_compatibility(
        _camelot_from_chroma(a.chroma_mean, from_analysis.key_camelot, from_analysis.key_confidence),
        _camelot_from_chroma(b.chroma_mean, to_analysis.key_camelot, to_analysis.key_confidence),
    )
    if harmonic_score is not None:
        factors["harmonic"] = harmonic_score
    else:
        warnings.append("Key/harmonic compatibility unavailable; key factor omitted.")

    energy_score = _closeness(a.rms_energy, b.rms_energy, 0.35)
    if energy_score is not None:
        factors["energy"] = energy_score
    else:
        warnings.append("Energy comparison unavailable.")

    spectral_parts: list[float] = []
    mfcc_sim = _cosine(a.mfcc_mean, b.mfcc_mean)
    if mfcc_sim is not None:
        spectral_parts.append((mfcc_sim + 1.0) / 2.0)
    chroma_sim = _cosine(a.chroma_mean, b.chroma_mean)
    if chroma_sim is not None:
        spectral_parts.append((chroma_sim + 1.0) / 2.0)
    for key in ("spectral_centroid_hz", "spectral_contrast", "zero_crossing_rate"):
        tolerance = {
            "spectral_centroid_hz": 1600.0,
            "spectral_contrast": 6.0,
            "zero_crossing_rate": 0.18,
        }[key]
        score = _closeness(getattr(a, key), getattr(b, key), tolerance)
        if score is not None:
            spectral_parts.append(score)
    spectral_score = (
        round(float(np.mean(spectral_parts)), 4) if spectral_parts else None
    )
    if spectral_score is not None:
        factors["spectral"] = spectral_score
    else:
        warnings.append("Spectral descriptors unavailable.")

    loudness_delta_db = None
    if a.loudness_lufs is not None and b.loudness_lufs is not None:
        loudness_delta_db = round(b.loudness_lufs - a.loudness_lufs, 2)
        factors["loudness"] = _closeness(0.0, loudness_delta_db, 9.0) or 0.0

    vocal_a = a.vocal_activity_likelihood
    vocal_b = b.vocal_activity_likelihood
    vocal_overlap = (
        round(((vocal_a or 0.0) + (vocal_b or 0.0)) / 2.0, 4)
        if vocal_a is not None and vocal_b is not None
        else None
    )
    if vocal_overlap is None:
        vocal_risk = "unknown"
        warnings.append("Vocal activity could not be estimated; overlap risk unknown.")
    elif vocal_overlap >= 0.62:
        vocal_risk = "high"
    elif vocal_overlap >= 0.40:
        vocal_risk = "medium"
    else:
        vocal_risk = "low"

    low_a = a.low_band_energy or 0.0
    low_b = b.low_band_energy or 0.0
    bass_score = (low_a + low_b) / 2.0
    if bass_score >= 0.45:
        bass_risk = "high"
    elif bass_score >= 0.25:
        bass_risk = "medium"
    else:
        bass_risk = "low"

    weights = {
        "tempo": 0.24,
        "beat_alignment": 0.14,
        "harmonic": 0.16,
        "energy": 0.16,
        "spectral": 0.18,
        "loudness": 0.12,
    }
    available = {k: v for k, v in factors.items() if k in weights}
    score = (
        round(sum(v * weights[k] for k, v in available.items()) / sum(weights[k] for k in available), 4)
        if available
        else 0.5
    )
    if not available:
        warnings.append("No measured compatibility factors available; score is neutral.")

    return CompatibilityAnalysis(
        score=score,
        factors={k: round(v, 4) for k, v in available.items()},
        tempo_ratio=round(tempo_ratio, 4) if tempo_ratio else None,
        beat_alignment=beat_alignment,
        bpm_score=round(bpm_score, 4) if bpm_score is not None else None,
        harmonic_score=round(harmonic_score, 4) if harmonic_score is not None else None,
        energy_score=round(energy_score, 4) if energy_score is not None else None,
        spectral_score=spectral_score,
        loudness_delta_db=loudness_delta_db,
        vocal_overlap_risk=vocal_risk,
        bass_clash_risk=bass_risk,
        half_double_time=half_double_time,
        warnings=warnings,
    )


def _camelot_from_chroma(
    chroma_mean: list[float], key_camelot: str | None, key_confidence: float | None
) -> str | None:
    """Prefer segment chroma estimate; fall back to global key if segment is flat."""
    if chroma_mean:
        code, confidence = estimate_key_from_chroma(np.array(chroma_mean))
        if code and (confidence or 0.0) >= 0.35:
            return code
    if key_camelot and (key_confidence or 0.0) >= 0.35:
        return key_camelot
    return None
