"""Tests for real audio analysis and measured outro/intro compatibility."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import soundfile as sf

from app.audio_features import (
    AudioAnalysisError,
    analyze_audio_file,
    analyze_compatibility,
    audio_fingerprint,
    estimate_key_from_chroma,
    k_weighted_loudness_lufs,
)
from app.dj_service import AudioAnalysisCache
from tests.dj_signals import write_track


def test_analyze_generated_signal_measures_tempo_and_descriptors(tmp_path):
    path = write_track(
        tmp_path / "track.wav",
        fundamental_hz=220.0,
        bpm=120.0,
        duration_sec=8.0,
        seed=1,
    )
    analysis = analyze_audio_file(path, "s1")

    assert analysis.analysis_source == "librosa_real_audio"
    assert analysis.is_available
    assert analysis.bpm is not None and abs(analysis.bpm - 120.0) <= 8.0
    assert analysis.beat_confidence is not None and analysis.beat_confidence > 0.5
    assert analysis.tempo_stability is not None and analysis.tempo_stability > 0.5
    assert len(analysis.beat_positions_sec) >= 8
    assert analysis.loudness_lufs is not None and -70.0 < analysis.loudness_lufs < 0.0
    assert analysis.peak_dbfs is not None and analysis.peak_dbfs < 0.0
    assert analysis.spectral_centroid_hz is not None and analysis.spectral_centroid_hz > 150.0
    assert analysis.spectral_bandwidth_hz is not None
    assert analysis.spectral_contrast is not None
    assert analysis.zero_crossing_rate is not None
    assert len(analysis.mfcc_mean) == 13
    assert len(analysis.chroma_mean) == 12
    assert set(analysis.segments) == {"intro", "middle", "outro"}
    assert len(analysis.segment_boundaries_sec) == 4
    assert analysis.segment_boundaries_sec == sorted(analysis.segment_boundaries_sec)
    for segment in analysis.segments.values():
        assert segment.rms_energy is not None
        assert segment.rms_dbfs is not None
        assert 0.0 <= (segment.vocal_activity_likelihood or 0.0) <= 1.0
        assert 0.0 <= (segment.percussive_activity or 0.0) <= 1.0


def test_segmentation_reflects_energy_structure(tmp_path):
    path = write_track(
        tmp_path / "structured.wav",
        fundamental_hz=196.0,
        bpm=128.0,
        duration_sec=10.0,
        intro_sec=2.0,
        outro_sec=2.0,
        seed=3,
    )
    analysis = analyze_audio_file(path, "s2")
    middle = analysis.segments["middle"]
    intro = analysis.segments["intro"]
    outro = analysis.segments["outro"]

    assert analysis.segment_boundaries_sec[1] > 0.5
    assert analysis.segment_boundaries_sec[2] < analysis.duration_sec - 0.5
    assert middle.rms_dbfs is not None and intro.rms_dbfs is not None
    assert middle.rms_dbfs > intro.rms_dbfs
    assert middle.rms_dbfs > (outro.rms_dbfs or -70.0)


def test_silence_reports_missing_features_without_fabrication(tmp_path):
    sr = 22050
    silent = np.zeros((int(sr * 0.5), 1), dtype=np.float32)
    path = tmp_path / "silent.wav"
    sf.write(str(path), silent, sr)

    # Librosa legitimately warns when estimating pitch/tuning on pure silence.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        analysis = analyze_audio_file(path, "s3")
    assert analysis.key_camelot is None
    assert analysis.loudness_lufs == -70.0
    assert analysis.peak_dbfs == -70.0
    assert any("key" in warning.lower() for warning in analysis.warnings)
    assert k_weighted_loudness_lufs(np.zeros(1024, dtype=np.float32), sr) == -70.0


def test_too_short_audio_rejected_cleanly(tmp_path):
    path = tmp_path / "tiny.wav"
    sf.write(str(path), np.zeros(100, dtype=np.float32), 22050)
    with pytest.raises(AudioAnalysisError):
        analyze_audio_file(path, "s4")


def test_compatibility_measures_outro_to_intro(tmp_path):
    a_path = write_track(tmp_path / "a.wav", fundamental_hz=220.0, bpm=120.0, seed=1)
    b_path = write_track(tmp_path / "b.wav", fundamental_hz=246.94, bpm=120.0, seed=2)
    a = analyze_audio_file(a_path, "sA")
    b = analyze_audio_file(b_path, "sB")

    compat = analyze_compatibility(a, b)
    payload = compat.to_dict()
    assert 0.0 <= compat.score <= 1.0
    assert {"tempo", "energy", "spectral"}.issubset(compat.factors)
    assert compat.tempo_ratio is not None and 0.9 <= compat.tempo_ratio <= 1.1
    assert compat.beat_alignment is not None
    assert compat.vocal_overlap_risk in {"low", "medium", "high"}
    assert compat.bass_clash_risk in {"low", "medium", "high"}
    assert compat.loudness_delta_db is not None
    assert all(isinstance(v, float) for v in compat.factors.values())
    assert "factors" in payload


def test_key_estimation_and_camelot_helpers():
    assert estimate_key_from_chroma(np.ones(12)) == (None, None)
    assert estimate_key_from_chroma(np.zeros(12)) == (None, None)
    from app.audio_features import _camelot_compatibility

    assert _camelot_compatibility("8A", "8A") == 1.0
    assert _camelot_compatibility("8A", "9A") == 0.85
    assert _camelot_compatibility("8A", "8B") == 0.65
    assert _camelot_compatibility(None, "8A") is None


def test_analysis_cache_invalidates_on_file_change(tmp_path):
    path = tmp_path / "cache.wav"
    write_track(path, amplitude=0.20, seed=7)
    cache = AudioAnalysisCache(tmp_path / "analysis")
    analysis = analyze_audio_file(path, "s5")
    cache.store(analysis)

    cached = cache.get("s5", path)
    assert cached is not None
    assert cached.fingerprint == analysis.fingerprint
    assert cached.bpm == analysis.bpm

    # Replace file contents: fingerprint must change and cache must miss.
    data, sr = sf.read(str(path), dtype="float32")
    sf.write(str(path), data * 0.5, sr)
    assert audio_fingerprint(path) != analysis.fingerprint
    assert cache.get("s5", path) is None
    cache.clear("s5")
