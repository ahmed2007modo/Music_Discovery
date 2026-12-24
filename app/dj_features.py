"""Numerical audio representation for the ML mixing decision layer.

Builds a project-specific, fixed-length feature vector from measured audio
descriptors and candidate transition parameters. No pretrained models or
external embeddings are downloaded; all values are computed locally with
Librosa, NumPy and SciPy.
"""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np

from app.audio_features import AudioAnalysis, CompatibilityAnalysis, SegmentAnalysis
from app.transition_planner import TECHNIQUES, TransitionPlan


def _num(value: float | None | bool) -> float:
    if value is None:
        return 0.0
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) else 0.0


def _camelot_parts(code: str | None) -> tuple[float, float, float, float]:
    if not code or len(code) != 3:
        return 0.0, 0.0, 0.0, 0.0
    try:
        root = int(code[:2])
        mode = code[2]
    except ValueError:
        return 0.0, 0.0, 0.0, 0.0
    angle = 2.0 * math.pi * root / 12.0
    return math.cos(angle), math.sin(angle), 1.0 if mode == "A" else 0.0, 1.0


def _segment_features(segment: SegmentAnalysis | None, prefix: str) -> dict[str, float]:
    if segment is None:
        return {f"{prefix}_{name}": 0.0 for name in _SEGMENT_FIELDS}
    return {
        f"{prefix}_rms_energy": _num(segment.rms_energy),
        f"{prefix}_rms_dbfs": _num(segment.rms_dbfs),
        f"{prefix}_loudness_lufs": _num(segment.loudness_lufs),
        f"{prefix}_centroid_hz": _num(segment.spectral_centroid_hz),
        f"{prefix}_bandwidth_hz": _num(segment.spectral_bandwidth_hz),
        f"{prefix}_contrast": _num(segment.spectral_contrast),
        f"{prefix}_flatness": _num(segment.spectral_flatness),
        f"{prefix}_zcr": _num(segment.zero_crossing_rate),
        f"{prefix}_onset": _num(segment.onset_strength),
        f"{prefix}_low_energy": _num(segment.low_band_energy),
        f"{prefix}_vocal_band_energy": _num(segment.vocal_band_energy),
        f"{prefix}_high_energy": _num(segment.high_band_energy),
        f"{prefix}_vocal_likelihood": _num(segment.vocal_activity_likelihood),
        f"{prefix}_percussive": _num(segment.percussive_activity),
    }


_SEGMENT_FIELDS = (
    "rms_energy", "rms_dbfs", "loudness_lufs", "centroid_hz", "bandwidth_hz",
    "contrast", "flatness", "zcr", "onset", "low_energy", "vocal_band_energy",
    "high_energy", "vocal_likelihood", "percussive",
)


def feature_names() -> list[str]:
    """Return the canonical, ordered feature names for all ML models."""
    names: list[str] = [
        "analysis_available",
        "bpm_a", "bpm_b", "bpm_ratio", "bpm_a_avail", "bpm_b_avail",
        "beat_conf_a", "beat_conf_b", "tempo_stability_a", "tempo_stability_b",
        "key_cos_a", "key_sin_a", "key_minor_a", "key_avail_a",
        "key_cos_b", "key_sin_b", "key_minor_b", "key_avail_b",
        "loudness_a", "loudness_b", "loudness_delta",
        "peak_a", "peak_b", "rms_db_a", "rms_db_b",
        "centroid_a", "centroid_b", "bandwidth_a", "bandwidth_b",
        "contrast_a", "contrast_b", "zcr_a", "zcr_b",
    ]
    for i in range(5):
        names += [f"mfcc{i}_a", f"mfcc{i}_b"]
    names += [f"chroma{i}_{side}" for i in range(3) for side in ("a", "b")]
    names += [f"outro_{name}" for name in _SEGMENT_FIELDS]
    names += [f"intro_{name}" for name in _SEGMENT_FIELDS]
    names += [
        "compat_score", "compat_tempo", "compat_beat_alignment", "compat_harmonic",
        "compat_energy", "compat_spectral", "compat_loudness",
        "compat_loudness_delta_db", "half_double_time",
        "vocal_risk_numeric", "bass_risk_numeric",
        "plan_overlap_sec", "plan_tempo_factor", "plan_beatmatch",
        "plan_from_gain_db", "plan_to_gain_db", "plan_duck_prev_db",
        "plan_duck_next_db", "plan_apply_eq",
    ]
    names += [f"technique_{name}" for name in sorted(TECHNIQUES)]
    return names


def build_feature_row(
    plan: TransitionPlan,
    from_analysis: AudioAnalysis | None,
    to_analysis: AudioAnalysis | None,
    compatibility: CompatibilityAnalysis | None,
) -> dict[str, float]:
    """Create one named numeric row for a candidate transition."""
    a = from_analysis
    b = to_analysis
    outro = a.segments.get("outro") if a else None
    intro = b.segments.get("intro") if b else None
    row: dict[str, float] = {
        "analysis_available": 1.0 if (a and b and a.is_available and b.is_available) else 0.0,
        "bpm_a": _num(a.bpm if a else None),
        "bpm_b": _num(b.bpm if b else None),
        "bpm_ratio": _num(a.bpm / b.bpm) if a and b and a.bpm and b.bpm else 0.0,
        "bpm_a_avail": 1.0 if a and a.bpm else 0.0,
        "bpm_b_avail": 1.0 if b and b.bpm else 0.0,
        "beat_conf_a": _num(a.beat_confidence if a else None),
        "beat_conf_b": _num(b.beat_confidence if b else None),
        "tempo_stability_a": _num(a.tempo_stability if a else None),
        "tempo_stability_b": _num(b.tempo_stability if b else None),
    }
    for side, analysis in (("a", a), ("b", b)):
        cos, sin, minor, avail = _camelot_parts(analysis.key_camelot if analysis else None)
        row[f"key_cos_{side}"] = cos
        row[f"key_sin_{side}"] = sin
        row[f"key_minor_{side}"] = minor
        row[f"key_avail_{side}"] = avail
    row.update(
        {
            "loudness_a": _num(a.loudness_lufs if a else None),
            "loudness_b": _num(b.loudness_lufs if b else None),
            "loudness_delta": _num(plan.loudness_delta_db),
            "peak_a": _num(a.peak_dbfs if a else None),
            "peak_b": _num(b.peak_dbfs if b else None),
            "rms_db_a": _num(a.rms_dbfs if a else None),
            "rms_db_b": _num(b.rms_dbfs if b else None),
            "centroid_a": _num(a.spectral_centroid_hz if a else None),
            "centroid_b": _num(b.spectral_centroid_hz if b else None),
            "bandwidth_a": _num(a.spectral_bandwidth_hz if a else None),
            "bandwidth_b": _num(b.spectral_bandwidth_hz if b else None),
            "contrast_a": _num(a.spectral_contrast if a else None),
            "contrast_b": _num(b.spectral_contrast if b else None),
            "zcr_a": _num(a.zero_crossing_rate if a else None),
            "zcr_b": _num(b.zero_crossing_rate if b else None),
        }
    )
    for i in range(5):
        row[f"mfcc{i}_a"] = _num(a.mfcc_mean[i] if a and len(a.mfcc_mean) > i else None)
        row[f"mfcc{i}_b"] = _num(b.mfcc_mean[i] if b and len(b.mfcc_mean) > i else None)
    for i in range(3):
        row[f"chroma{i}_a"] = _num(a.chroma_mean[i] if a and len(a.chroma_mean) > i else None)
        row[f"chroma{i}_b"] = _num(b.chroma_mean[i] if b and len(b.chroma_mean) > i else None)
    row.update(_segment_features(outro, "outro"))
    row.update(_segment_features(intro, "intro"))

    factors = compatibility.factors if compatibility else {}
    risk_numeric = {"low": 0.0, "medium": 0.5, "high": 1.0}
    row.update(
        {
            "compat_score": _num(compatibility.score if compatibility else plan.compatibility_score),
            "compat_tempo": _num(factors.get("tempo")),
            "compat_beat_alignment": _num(factors.get("beat_alignment")),
            "compat_harmonic": _num(factors.get("harmonic")),
            "compat_energy": _num(factors.get("energy")),
            "compat_spectral": _num(factors.get("spectral")),
            "compat_loudness": _num(factors.get("loudness")),
            "compat_loudness_delta_db": _num(compatibility.loudness_delta_db if compatibility else None),
            "half_double_time": 1.0 if compatibility and compatibility.half_double_time else 0.0,
            "vocal_risk_numeric": risk_numeric.get(plan.vocal_overlap_risk, 0.5),
            "bass_risk_numeric": risk_numeric.get(plan.bass_clash_risk, 0.5),
            "plan_overlap_sec": _num(plan.overlap_sec),
            "plan_tempo_factor": _num(plan.tempo_factor),
            "plan_beatmatch": _num(plan.beatmatch),
            "plan_from_gain_db": _num(plan.volume_automation.get("from_gain_db")),
            "plan_to_gain_db": _num(plan.volume_automation.get("to_gain_db")),
            "plan_duck_prev_db": _num(plan.eq_plan.get("duck_prev_bass_db")),
            "plan_duck_next_db": _num(plan.eq_plan.get("duck_next_bass_db")),
            "plan_apply_eq": _num(plan.eq_plan.get("apply_eq")),
        }
    )
    for technique in sorted(TECHNIQUES):
        row[f"technique_{technique}"] = 1.0 if plan.technique == technique else 0.0
    return row


def vector_from_row(row: dict[str, float], names: Iterable[str] | None = None) -> np.ndarray:
    """Return a fixed-order float32 vector; missing values become 0.0."""
    ordered = list(names) if names is not None else feature_names()
    return np.array([_num(row.get(name)) for name in ordered], dtype=np.float32)
