"""Tests for transition planning, plan validation and numeric representation."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from app.audio_features import (
    AudioAnalysis,
    CompatibilityAnalysis,
    SegmentAnalysis,
    analyze_audio_file,
    analyze_compatibility,
)
from app.dj_features import build_feature_row, feature_names, vector_from_row
from app.dj_service import DJMixingService
from app.transition_planner import TECHNIQUES, TransitionPlanner
from app.transition_validator import TransitionPlanValidator
from tests.dj_signals import write_track


def _compat(score: float = 0.8, tempo_ratio: float = 1.0) -> CompatibilityAnalysis:
    return CompatibilityAnalysis(
        score=score,
        factors={"tempo": 0.9, "beat_alignment": 0.85, "harmonic": 0.7,
                 "energy": 0.8, "spectral": 0.75, "loudness": 0.9},
        tempo_ratio=tempo_ratio,
        beat_alignment=0.85,
        bpm_score=0.9,
        harmonic_score=0.7,
        energy_score=0.8,
        spectral_score=0.75,
        loudness_delta_db=-1.2,
        vocal_overlap_risk="low",
        bass_clash_risk="medium",
        half_double_time=False,
        warnings=[],
    )


def test_planner_uses_synthetic_metadata_and_labels_source(catalog):
    a, b = catalog.songs["s003"], catalog.songs["s004"]
    plan = TransitionPlanner().plan(a, b, can_render_audio=False)

    assert plan.technique in TECHNIQUES
    assert plan.analysis_source == "catalog_measured_audio"
    assert plan.audio_analysis_available is False
    assert plan.decision_source == "rule_based_fallback"
    assert 2.0 <= plan.overlap_sec <= 20.0
    assert 0.94 <= plan.tempo_factor <= 1.06
    assert any("Playable audio render" in w for w in plan.warnings)
    assert "catalog/user metadata" in " ".join(plan.reasons)


def test_planner_refines_with_measured_compatibility(catalog):
    a, b = catalog.songs["s003"], catalog.songs["s004"]
    planner = TransitionPlanner()
    metadata_plan = planner.plan(a, b, from_duration_sec=180, to_duration_sec=180)
    measured_plan = planner.plan(
        a, b, from_duration_sec=180, to_duration_sec=180,
        compatibility=_compat(score=0.95, tempo_ratio=1.02),
    )

    assert measured_plan.analysis_source == "librosa_real_audio"
    assert measured_plan.audio_analysis_available is True
    assert measured_plan.tempo_factor == pytest.approx(1.02)
    assert measured_plan.beatmatch is True
    assert measured_plan.loudness_delta_db == -1.2
    assert measured_plan.compatibility_score != metadata_plan.compatibility_score
    assert measured_plan.vocal_overlap_risk == "low"
    assert measured_plan.bass_clash_risk == "medium"
    assert any("Measured audio factors" in r for r in measured_plan.reasons)
    assert any("Beat-grid phase alignment" in r for r in measured_plan.reasons)


def test_candidate_action_space_is_bounded_and_valid(catalog):
    a, b = catalog.songs["s003"], catalog.songs["s004"]
    candidates = TransitionPlanner().candidates(
        a, b, compatibility=_compat(), from_duration_sec=180, to_duration_sec=180
    )
    validator = TransitionPlanValidator()

    assert 3 <= len(candidates) <= len(TECHNIQUES)
    assert len({(c.technique, c.overlap_sec) for c in candidates}) == len(candidates)
    assert all(validator.validate(c, from_duration_sec=180, to_duration_sec=180).valid
               for c in candidates)
    assert all(c.decision_source == "rule_based_fallback" for c in candidates)


def test_validator_catches_geometry_tempo_eq_and_volume_violations(catalog):
    a, b = catalog.songs["s003"], catalog.songs["s004"]
    plan = TransitionPlanner().plan(a, b, from_duration_sec=180, to_duration_sec=180)
    validator = TransitionPlanValidator()
    assert validator.validate(plan, from_duration_sec=180, to_duration_sec=180).valid

    bad = replace(plan, overlap_sec=60.0, from_window_sec=1.0,
                  tempo_factor=1.5, transition_start_sec=-2.0)
    result = validator.validate(bad)
    assert not result.valid
    assert any("Overlap" in e for e in result.errors)
    assert any("Outgoing window" in e for e in result.errors)
    assert any("Tempo factor" in e for e in result.errors)
    assert any("Negative transition" in e for e in result.errors)

    too_long = validator.validate(plan, from_duration_sec=plan.transition_start_sec + 1.0)
    assert not too_long.valid
    assert any("available audio duration" in e for e in too_long.errors)

    broken_eq = replace(plan, eq_plan={**plan.eq_plan, "highpass_next_hz": 9000.0,
                                      "lowpass_prev_hz": 500.0})
    assert any("highpass frequency" in e
               for e in validator.validate(broken_eq).errors)
    broken_volume = replace(plan, volume_automation={**plan.volume_automation,
                                                    "from_curve": "unsupported_curve"})
    assert any("volume curve" in e for e in validator.validate(broken_volume).errors)

    assert validator.filter([plan, bad]) == [plan]


def test_feature_row_is_fixed_length_finite_and_reflects_measurements(catalog, tmp_path):
    a_path = write_track(tmp_path / "a.wav", fundamental_hz=220.0, bpm=120.0,
                         duration_sec=8.0, seed=1)
    b_path = write_track(tmp_path / "b.wav", fundamental_hz=246.94, bpm=120.0,
                         duration_sec=8.0, seed=2)
    a_analysis = analyze_audio_file(a_path, "sA")
    b_analysis = analyze_audio_file(b_path, "sB")
    compat = analyze_compatibility(a_analysis, b_analysis)
    plan = TransitionPlanner().plan(
        catalog.songs["s003"], catalog.songs["s004"],
        from_duration_sec=8.0, to_duration_sec=8.0, compatibility=compat,
        can_render_audio=True,
    )

    row = build_feature_row(plan, a_analysis, b_analysis, compat)
    assert list(row) == feature_names()
    vector = vector_from_row(row)
    assert vector.dtype == np.float32
    assert vector.shape == (len(feature_names()),)
    assert np.all(np.isfinite(vector))
    assert row["analysis_available"] == 1.0
    assert row["bpm_a"] == pytest.approx(a_analysis.bpm)
    assert row["compat_score"] == pytest.approx(compat.score)
    assert row[f"technique_{plan.technique}"] == 1.0
    assert sum(row[f"technique_{name}"] for name in TECHNIQUES) == 1.0
    assert row["plan_overlap_sec"] == pytest.approx(plan.overlap_sec)
    assert row["outro_rms_energy"] > 0.0
    assert row["intro_rms_energy"] > 0.0

    # Missing analysis is represented explicitly, never fabricated.
    empty_row = build_feature_row(plan, None, None, None)
    assert empty_row["analysis_available"] == 0.0
    assert empty_row["bpm_a"] == 0.0
    assert empty_row["key_avail_a"] == 0.0


def test_dj_service_validates_candidates_and_exposes_feasible_plan(catalog, tmp_path):
    a_path = write_track(tmp_path / "a.wav", fundamental_hz=220.0, bpm=120.0,
                         duration_sec=8.0, seed=3)
    b_path = write_track(tmp_path / "b.wav", fundamental_hz=246.94, bpm=120.0,
                         duration_sec=8.0, seed=4)
    from app.config import SETTINGS

    service = DJMixingService(replace(SETTINGS, user_data_dir=tmp_path))

    plan = service.plan(catalog.songs["s003"], catalog.songs["s004"], a_path, b_path)
    assert service.validator.validate(
        plan, from_duration_sec=8.0, to_duration_sec=8.0
    ).valid
    assert plan.can_render_audio is True
    assert plan.audio_analysis_available is True
    assert service.get_analysis("s003", a_path) is not None
    assert service.compatibility("s003", a_path, "s004", b_path) is not None
    assert service.compatibility("s003", None, "s004", b_path) is None
