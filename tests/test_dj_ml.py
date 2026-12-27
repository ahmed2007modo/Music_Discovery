"""Tests for feedback storage, dataset validation, training, ML fallback and API."""

from __future__ import annotations

import pytest

from app.dj_features import feature_names
from app.dj_ml import MixDecisionEngine, MixFeedbackStore, MixModelError
from app.transition_planner import TransitionPlanner
from tests.dj_signals import write_track


def _features(compat_score: float, overlap: float = 8.0, analysis_available: float = 1.0) -> dict:
    row = {name: 0.0 for name in feature_names()}
    row.update(
        {
            "analysis_available": analysis_available,
            "bpm_a": 120.0,
            "bpm_b": 120.0,
            "bpm_ratio": 1.0,
            "bpm_a_avail": 1.0,
            "bpm_b_avail": 1.0,
            "compat_score": compat_score,
            "compat_tempo": compat_score,
            "compat_spectral": compat_score,
            "plan_overlap_sec": overlap,
        }
    )
    return row


def _plan(catalog):
    return TransitionPlanner().plan(catalog.songs["s003"], catalog.songs["s004"])


def _seed_feedback(store: MixFeedbackStore, catalog, count: int = 16) -> None:
    """Write validated user-labeled feedback (never rule-based ground truth)."""
    plan = _plan(catalog)
    for i in range(count):
        tid = f"t{i:03d}"
        score = 0.9 if i % 2 == 0 else 0.2
        store.record_transition(
            transition_id=tid,
            plan=plan,
            features=_features(score, overlap=6.0 + (i % 4)),
            render_success=True,
        )
        quality = 5 if i % 2 == 0 else 2
        store.add_feedback(
            transition_id=tid,
            quality=quality,
            smoothness=quality,
            beat_alignment=quality,
            energy_progression=quality,
            vocals_clash=bool(i % 2),
            would_use=bool(i % 2 == 0),
            notes="synthetic test feedback",
        )


def test_feedback_store_validation_persistence_and_export(tmp_path, catalog):
    store = MixFeedbackStore(tmp_path / "mix.db", min_examples=12)
    plan = _plan(catalog)
    store.record_transition(
        transition_id="tr01", plan=plan, features=_features(0.8), render_success=True
    )
    record = store.add_feedback(
        transition_id="tr01", quality=4, smoothness=5, beat_alignment=4,
        energy_progression=3, vocals_clash=False, would_use=True, notes="smooth",
    )
    assert record["quality"] == 4
    assert store.get_feedback("tr01")["notes"] == "smooth"
    assert store.get_transition("tr01")["technique"] == plan.technique

    # Re-submitting feedback replaces the previous rating for that transition.
    store.add_feedback(
        transition_id="tr01", quality=2, smoothness=2, beat_alignment=3,
        energy_progression=2, vocals_clash=True, would_use=False,
    )
    assert store.get_feedback("tr01")["quality"] == 2
    stats = store.dataset_stats()
    assert stats.transitions == 1
    assert stats.feedback_count == 1
    assert stats.valid_examples == 1
    assert not stats.ready_for_training

    csv_text = store.export_csv()
    assert "transition_id" in csv_text and "compat_score" in csv_text
    assert "tr01" in csv_text

    with pytest.raises(MixModelError):
        store.add_feedback(
            transition_id="missing", quality=3, smoothness=3, beat_alignment=3,
            energy_progression=3, vocals_clash=False, would_use=False,
        )


def test_fallback_active_until_enough_valid_feedback(tmp_path, catalog):
    store = MixFeedbackStore(tmp_path / "mix.db", min_examples=12)
    engine = MixDecisionEngine(store)
    status = engine.status()
    assert status.trained is False
    assert status.fallback_active is True
    assert status.active_version is None

    plan = _plan(catalog)
    chosen = engine.select([plan], None, None, None)
    assert chosen.decision_source == "rule_based_fallback"
    assert any("Rule-based fallback" in reason for reason in chosen.reasons)

    with pytest.raises(MixModelError, match="at least 12"):
        engine.train()


def test_training_evaluates_and_persists_versioned_models(tmp_path, catalog):
    store = MixFeedbackStore(tmp_path / "mix.db", min_examples=12)
    _seed_feedback(store, catalog, 16)
    engine = MixDecisionEngine(store)
    result = engine.train()

    assert result["version"].startswith("dj-mix-v01-")
    assert result["used_by_default"] is True
    metrics = result["metrics"]
    assert {"quality_mae", "quality_rmse", "quality_r2", "would_use_accuracy",
            "would_use_balanced_accuracy", "would_use_f1", "train_samples",
            "validation_samples"}.issubset(metrics)
    assert metrics["quality_mae"] < 1.25
    assert metrics["validation_samples"] >= 3
    assert (tmp_path / "models" / f"{result['version']}.joblib").is_file()

    status = engine.status()
    assert status.trained is True
    assert status.fallback_active is False
    assert status.active_version == result["version"]
    assert status.feature_count == len(feature_names())
    assert result["version"] in status.versions

    # A second training run increments the version and keeps history.
    result2 = engine.train()
    assert result2["version"].startswith("dj-mix-v02-")
    assert len(engine.status().versions) == 2


def test_rule_based_outputs_are_not_ground_truth_and_synthetic_rows_rejected(tmp_path, catalog):
    store = MixFeedbackStore(tmp_path / "mix.db", min_examples=12)
    store.record_transition(
        transition_id="synthetic", plan=_plan(catalog),
        features=_features(0.7, analysis_available=0.0), render_success=True,
    )
    # Feedback alone never creates a training example without real audio analysis.
    store.add_feedback(
        transition_id="synthetic", quality=5, smoothness=5, beat_alignment=5,
        energy_progression=5, vocals_clash=False, would_use=True,
    )
    valid, rejected = store.training_rows()
    assert valid == []
    assert rejected == 1
    assert store.dataset_stats().invalid_examples == 1
    assert store.dataset_stats().valid_examples == 0


def test_ml_model_selects_and_labels_decision_source(tmp_path, catalog):
    store = MixFeedbackStore(tmp_path / "mix.db", min_examples=12)
    _seed_feedback(store, catalog, 16)
    engine = MixDecisionEngine(store)
    version = engine.train()["version"]

    from app.audio_features import CompatibilityAnalysis

    from_song, to_song = catalog.songs["s003"], catalog.songs["s004"]
    good = TransitionPlanner().plan(from_song, to_song, overlap_override=7.0)
    bad = TransitionPlanner().plan(
        from_song, to_song, technique_override="fade_out_fade_in", overlap_override=3.0
    )
    compat_good = CompatibilityAnalysis(
        score=0.95, factors={"tempo": 0.95}, tempo_ratio=1.0, beat_alignment=0.9,
        bpm_score=0.95, harmonic_score=None, energy_score=0.9, spectral_score=0.9,
        loudness_delta_db=0.0, vocal_overlap_risk="low", bass_clash_risk="low",
        half_double_time=False, warnings=[],
    )
    chosen = engine.select([bad, good], None, None, compat_good)
    assert chosen.decision_source == "ml_model"
    assert chosen.model_version == version
    assert chosen.predicted_quality is not None and 1.0 <= chosen.predicted_quality <= 5.0
    assert chosen.model_confidence is not None
    assert any("ML model" in reason for reason in chosen.reasons)
    assert chosen.to_dict()["decision_source"] == "ml_model"


def test_end_to_end_api_analysis_render_feedback_and_training(client, catalog, tmp_path):
    ids = []
    for name, freq in (("Alpha", 220.0), ("Beta", 246.94)):
        created = client.post(
            "/api/v1/songs",
            json={"title": name, "singer": "Tester", "genres": ["electronic"]},
        )
        assert created.status_code == 201
        song_id = created.json()["song_id"]
        ids.append(song_id)
        audio_path = write_track(
            tmp_path / f"{name}.wav", fundamental_hz=freq, bpm=120.0,
            duration_sec=6.0, seed=len(ids),
        )
        put = client.put(
            f"/api/v1/songs/{song_id}/audio",
            params={"filename": f"{name}.wav"},
            files={"file": (f"{name}.wav", audio_path.read_bytes(), "audio/wav")},
        )
        assert put.status_code == 200

    a_id, b_id = ids
    analysis = client.post("/api/v1/audio/analyze", json={"song_id": a_id})
    assert analysis.status_code == 200
    payload = analysis.json()
    assert payload["status"] == "real_audio_analysis"
    assert payload["available"] is True
    assert payload["bpm"] is not None and abs(payload["bpm"] - 120.0) <= 8.0
    assert len(payload["segment_boundaries_sec"]) == 4
    assert client.get(f"/api/v1/audio/analyze/{a_id}").status_code == 200

    compat = client.get(f"/api/v1/audio/analyze/{a_id}/compatibility/{b_id}")
    assert compat.status_code == 200
    assert 0.0 <= compat.json()["score"] <= 1.0

    transition = client.post(
        "/api/v1/transitions",
        json={"from_song_id": a_id, "to_song_id": b_id, "render": True, "analyze": True},
    )
    assert transition.status_code == 200, transition.text
    plan = transition.json()
    assert plan["rendered"] is True
    assert plan["can_render_audio"] is True
    assert plan["analysis_source"] == "librosa_real_audio"
    assert plan["audio_analysis_available"] is True
    assert plan["decision_source"] == "rule_based_fallback"
    assert plan["from_analysis"]["status"] == "real_audio_analysis"
    assert plan["to_analysis"]["status"] == "real_audio_analysis"
    assert plan["compatibility_analysis"] is not None
    assert plan["audio_url"].endswith("/audio")
    assert plan["transition_id"]

    audio = client.get(plan["audio_url"])
    assert audio.status_code == 200
    assert audio.content[:4] == b"RIFF"
    assert len(audio.content) > 1000

    feedback_payload = {
        "quality": 4, "smoothness": 5, "beat_alignment": 4,
        "energy_progression": 3, "vocals_clash": False, "would_use": True,
        "notes": "test listen",
    }
    saved = client.post(
        f"/api/v1/transitions/{plan['transition_id']}/feedback", json=feedback_payload
    )
    assert saved.status_code == 201
    assert client.get(
        f"/api/v1/transitions/{plan['transition_id']}/feedback"
    ).json()["quality"] == 4

    status = client.get("/api/v1/mix-model/status").json()
    assert status["fallback_active"] is True
    assert status["dataset"]["valid_examples"] == 1
    assert status["dataset"]["transitions"] == 1
    assert client.get("/api/v1/mix-model/dataset").json()["feedback_count"] == 1
    exported = client.get("/api/v1/mix-model/dataset/export")
    assert exported.status_code == 200
    assert "compat_score" in exported.text

    # Validation of invalid feedback input must be rejected by Pydantic.
    invalid = client.post(
        f"/api/v1/transitions/{plan['transition_id']}/feedback",
        json={**feedback_payload, "quality": 9},
    )
    assert invalid.status_code == 422

    # Fill the dataset with real user-labeled feedback to unlock model training.
    store = client.app.state.library.dj.feedback_store
    base_plan = _plan(catalog)
    for i in range(12):
        tid = f"api-feedback-{i:02d}"
        score = 0.9 if i % 2 == 0 else 0.2
        store.record_transition(
            transition_id=tid, plan=base_plan,
            features=_features(score, overlap=6.0 + i % 3), render_success=True,
        )
        store.add_feedback(
            transition_id=tid, quality=5 if i % 2 == 0 else 2,
            smoothness=4, beat_alignment=4, energy_progression=4,
            vocals_clash=bool(i % 2), would_use=bool(i % 2 == 0),
        )
    trained = client.post("/api/v1/mix-model/train")
    assert trained.status_code == 200, trained.text
    assert trained.json()["version"].startswith("dj-mix-v01-")
    after = client.get("/api/v1/mix-model/status").json()
    assert after["trained"] is True
    assert after["active_version"] == trained.json()["version"]


def test_api_compatibility_without_uploaded_audio_is_explicit(client):
    plan = client.post(
        "/api/v1/transitions",
        json={"from_song_id": "s003", "to_song_id": "s004", "render": False},
    )
    assert plan.status_code == 200
    data = plan.json()
    assert data["analysis_source"] == "catalog_measured_audio"
    assert data["audio_analysis_available"] is False
    assert data["decision_source"] == "rule_based_fallback"
    assert data["from_analysis"] is None
    assert data["to_analysis"] is None
    assert data["compatibility_analysis"] is None
    assert data["rendered"] is False
