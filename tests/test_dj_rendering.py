"""Tests for SoundFile/NumPy/SciPy/Librosa transition rendering."""

from __future__ import annotations

import math

import numpy as np
import pytest
import soundfile as sf

import pytest

from app.models import Song
from app.transition_planner import TransitionPlanner
from app.transition_renderer import TransitionRenderError, TransitionRenderer
from tests.dj_signals import generate_track, write_track


@pytest.fixture()
def songs(catalog) -> tuple[Song, Song]:
    return catalog.songs["s003"], catalog.songs["s004"]


def _plan(from_song: Song, to_song: Song, **overrides):
    plan = TransitionPlanner().plan(
        from_song,
        to_song,
        from_duration_sec=6.0,
        to_duration_sec=6.0,
        can_render_audio=True,
    )
    values = {**plan.to_dict(), **overrides}
    return plan.__class__(**values)


def test_render_wav_is_playable_and_clip_safe(songs, tmp_path):
    a = write_track(tmp_path / "a.wav", fundamental_hz=220.0, bpm=120.0, duration_sec=6.0, seed=1)
    b = write_track(tmp_path / "b.wav", fundamental_hz=246.94, bpm=120.0, duration_sec=6.0, seed=2)
    plan = _plan(*songs, overlap_sec=3.0, from_window_sec=5.0, to_window_sec=5.0,
                 transition_start_sec=1.0, tempo_factor=1.0, beatmatch=False)
    out = tmp_path / "mix.wav"

    result = TransitionRenderer().render(from_audio=a, to_audio=b, plan=plan, output_path=out)
    data, sr = sf.read(str(out), dtype="float32", always_2d=True)

    assert out.is_file()
    assert result.sample_rate == sr == 22050
    assert result.channels == data.shape[1] == 1
    assert result.duration_sec > 3.0
    assert np.all(np.isfinite(data))
    assert float(np.max(np.abs(data))) <= 0.895
    assert result.peak_dbfs is not None and result.peak_dbfs <= -0.9
    assert any("LUFS" in note for note in result.quality_notes)


def test_render_flac_supports_mismatched_sample_rates_and_mono_stereo(songs, tmp_path):
    a_path = tmp_path / "a_stereo_44100.wav"
    b_path = tmp_path / "b_mono_48000.wav"
    sf.write(str(a_path), generate_track(fundamental_hz=220.0, sample_rate=44100,
                                         channels=2, duration_sec=5.0, seed=3), 44100)
    sf.write(str(b_path), generate_track(fundamental_hz=261.63, sample_rate=48000,
                                         channels=1, duration_sec=5.0, seed=4), 48000)
    plan = _plan(*songs, overlap_sec=2.0, from_window_sec=4.0, to_window_sec=4.0,
                 transition_start_sec=1.0, tempo_factor=1.0)
    out = tmp_path / "mix.flac"

    result = TransitionRenderer().render(from_audio=a_path, to_audio=b_path, plan=plan, output_path=out)
    data, sr = sf.read(str(out), dtype="float32", always_2d=True)

    assert sr == 44100
    assert data.shape[1] == 2
    assert float(np.max(np.abs(data))) <= 0.895
    assert result.duration_sec > 2.0


def test_equal_power_crossfade_has_no_discontinuity_or_level_spike(songs, tmp_path):
    sr = 22050
    frames = int(sr * 4.0)
    t = np.arange(frames, dtype=np.float64) / sr
    a = (0.4 * np.sin(2.0 * np.pi * 220.0 * t))[:, None].astype(np.float32)
    b = (0.4 * np.sin(2.0 * np.pi * 440.0 * t))[:, None].astype(np.float32)
    a_path, b_path = tmp_path / "const_a.wav", tmp_path / "const_b.wav"
    sf.write(str(a_path), a, sr)
    sf.write(str(b_path), b, sr)

    no_eq = {
        "apply_eq": False,
        "highpass_next_hz": 30.0,
        "lowpass_prev_hz": 18000.0,
        "duck_prev_bass_db": 0.0,
        "duck_next_bass_db": 0.0,
        "bass_crossover_hz": 180.0,
    }
    volume = {
        "from_curve": "equal_power_out",
        "to_curve": "equal_power_in",
        "normalize_loudness": False,  # inspect the raw crossfade envelope
        "from_gain_db": 0.0,
        "to_gain_db": 0.0,
    }
    plan = _plan(*songs, overlap_sec=2.0, from_window_sec=4.0, to_window_sec=4.0,
                 transition_start_sec=0.0, tempo_factor=1.0, eq_plan=no_eq,
                 volume_automation=volume)
    out = tmp_path / "crossfade.wav"
    result = TransitionRenderer().render(from_audio=a_path, to_audio=b_path, plan=plan, output_path=out)
    data, _ = sf.read(str(out), dtype="float32", always_2d=True)
    mono = data[:, 0]

    # No sample-to-sample click beyond what the two source sines naturally have.
    max_step = float(np.max(np.abs(np.diff(mono))))
    natural_step = 0.4 * (2.0 * np.pi * 440.0 / sr)
    assert max_step < natural_step * 2.0
    # Equal-power overlap keeps RMS near the source level (0.4 / sqrt(2) ≈ 0.283).
    overlap = mono[int(2.0 * sr):int(3.0 * sr)]
    rms_overlap = float(np.sqrt(np.mean(overlap**2)))
    assert 0.20 <= rms_overlap <= 0.36
    # Outer edges fade to near zero (anti-click).
    assert abs(float(mono[0])) < 0.01
    assert abs(float(mono[-1])) < 0.01
    assert float(np.max(np.abs(mono))) <= 0.895
    assert isinstance(result.peak_dbfs, float)


def test_tempo_stretch_uses_phase_vocoder(songs, tmp_path):
    a = write_track(tmp_path / "a.wav", fundamental_hz=220.0, bpm=120.0, duration_sec=5.0, seed=5)
    b = write_track(tmp_path / "b.wav", fundamental_hz=246.94, bpm=120.0, duration_sec=5.0, seed=6)
    plan = _plan(*songs, overlap_sec=2.0, from_window_sec=4.0, to_window_sec=4.0,
                 transition_start_sec=1.0, tempo_factor=1.05)
    result = TransitionRenderer().render(from_audio=a, to_audio=b, plan=plan,
                                         output_path=tmp_path / "stretched.wav")
    assert result.tempo_stretch_used is True
    assert any("phase" in note.lower() and "vocoder" in note.lower()
               for note in result.quality_notes)


def test_renderer_rejects_unsupported_output_and_corrupt_input(songs, tmp_path):
    a = write_track(tmp_path / "a.wav", duration_sec=4.0, seed=7)
    b = write_track(tmp_path / "b.wav", duration_sec=4.0, seed=8)
    plan = _plan(*songs, overlap_sec=2.0, from_window_sec=3.0, to_window_sec=3.0,
                 transition_start_sec=1.0)
    renderer = TransitionRenderer()
    with pytest.raises(TransitionRenderError, match="Unsupported output format"):
        renderer.render(from_audio=a, to_audio=b, plan=plan, output_path=tmp_path / "out.mp3")

    broken = tmp_path / "broken.wav"
    broken.write_bytes(b"not a real wav file")
    with pytest.raises(TransitionRenderError):
        renderer.render(from_audio=broken, to_audio=b, plan=plan, output_path=tmp_path / "out.wav")


def test_renderer_probe_helpers(songs, tmp_path):
    path = write_track(tmp_path / "probe.wav", duration_sec=3.0, seed=9)
    renderer = TransitionRenderer()
    assert math.isclose(renderer.probe_duration(path) or 0.0, 3.0, abs_tol=0.01)
    loudness = renderer.probe_loudness_db(path)
    assert loudness is not None and -70.0 < loudness < 0.0
    assert renderer.probe_duration(tmp_path / "missing.wav") is None
