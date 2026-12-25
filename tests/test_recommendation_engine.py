"""Tests for ranking, intent handling and explanations."""

from __future__ import annotations

import pytest

from app.models import (
    DiscoveryPreference,
    EnergyPreference,
    TempoPreference,
    TransitionPreference,
    VibePreference,
)
from app.schemas import PreferencesIn


def test_different_artist_can_outrank_same_artist(engine):
    result = engine.recommend("s003", PreferencesIn(), limit=20)
    ranks = {
        recommendation.song.song_id: recommendation.rank
        for recommendation in result.recommendations
    }

    # s017 (different artist) should beat both same-artist songs because its
    # transition, middle similarity and instrument match are stronger.
    assert ranks["s017"] < ranks["s001"]
    assert ranks["s017"] < ranks["s002"]
    assert result.recommendations[0].song.artist_id != "a01"


def test_scores_are_bounded(engine):
    result = engine.recommend("s003", PreferencesIn(), limit=20)
    for recommendation in result.recommendations:
        assert 0.0 <= recommendation.final_score <= 1.0
        assert 0.0 <= recommendation.graph_score <= 1.0
        assert 0.0 <= recommendation.transition_score <= 1.0
        assert 0.0 <= recommendation.musical_similarity_score <= 1.0
        assert 0.0 <= recommendation.instrument_score <= 1.0
        assert 0.0 <= recommendation.novelty_score <= 1.0
        if recommendation.preference_score is not None:
            assert 0.0 <= recommendation.preference_score <= 1.0


def test_tempo_preferences_are_separate_from_energy(engine):
    higher = engine.recommend(
        "s003", PreferencesIn(tempo=TempoPreference.HIGHER), limit=20
    )
    lower = engine.recommend(
        "s003", PreferencesIn(tempo=TempoPreference.LOWER), limit=20
    )
    higher_map = {r.song.song_id: r for r in higher.recommendations}
    lower_map = {r.song.song_id: r for r in lower.recommendations}

    # 124 BPM song vs the 112 BPM seed.
    assert higher_map["s002"].preference_score > lower_map["s002"].preference_score
    # 82 BPM song vs the 112 BPM seed.
    assert lower_map["s011"].preference_score > higher_map["s011"].preference_score


def test_energy_preferences_are_separate_from_tempo(engine):
    more = engine.recommend(
        "s003", PreferencesIn(energy=EnergyPreference.MORE), limit=20
    )
    less = engine.recommend(
        "s003", PreferencesIn(energy=EnergyPreference.LESS), limit=20
    )
    more_map = {r.song.song_id: r for r in more.recommendations}
    less_map = {r.song.song_id: r for r in less.recommendations}

    assert more_map["s002"].preference_score > less_map["s002"].preference_score
    assert less_map["s005"].preference_score > more_map["s005"].preference_score


def test_intent_profiles_change_weights(engine):
    smooth = engine.recommend(
        "s003",
        PreferencesIn(transition=TransitionPreference.SMOOTH),
        limit=5,
    )
    discover = engine.recommend(
        "s003",
        PreferencesIn(discovery=DiscoveryPreference.NEW),
        limit=5,
    )

    assert smooth.weights["transition"] > 0.30
    assert discover.weights["novelty"] > 0.0
    assert smooth.intent_profile == "smooth"
    assert discover.intent_profile == "discover"


def test_custom_weights_are_normalized_and_used(engine):
    result = engine.recommend(
        "s003",
        PreferencesIn(),
        limit=5,
        weights_override={"transition": 1.0},
    )
    assert sum(result.weights.values()) == pytest.approx(1.0)
    assert result.weights["transition"] == pytest.approx(1.0)
    for recommendation in result.recommendations:
        assert recommendation.final_score == pytest.approx(
            recommendation.transition_score
        )


def test_explanations_include_factors_and_simulation_caveat(engine):
    result = engine.recommend("s003", PreferencesIn(), limit=5)
    explanation = result.recommendations[0].explanation

    assert explanation.summary
    names = {factor.name for factor in explanation.factors}
    assert {"graph", "transition", "musical_similarity", "instrument"} <= names
    assert any("synthesized" in caveat.lower() for caveat in explanation.caveats)
    assert all(factor.detail for factor in explanation.factors)


def test_vibe_preference_uses_middle_similarity(engine):
    similar = engine.recommend(
        "s003", PreferencesIn(vibe=VibePreference.SIMILAR), limit=20
    )
    different = engine.recommend(
        "s003", PreferencesIn(vibe=VibePreference.DIFFERENT), limit=20
    )
    similar_map = {r.song.song_id: r for r in similar.recommendations}
    different_map = {r.song.song_id: r for r in different.recommendations}

    assert (
        similar_map["s017"].preference_score
        > different_map["s017"].preference_score
    )


def test_unknown_seed_raises(engine):
    with pytest.raises(KeyError):
        engine.recommend("missing", PreferencesIn())
