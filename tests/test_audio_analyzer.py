"""Tests for segment-level musical and transition analysis."""

from __future__ import annotations

from app.audio_analyzer import AudioAnalyzer
from app.transition_analyzer import TransitionAnalyzer


def test_middle_similarity_is_bounded_and_prefers_close_song(
    catalog, settings
):
    analyzer = AudioAnalyzer(settings)
    seed = catalog.song("s003")
    close = catalog.song("s017")
    distant = catalog.song("s010")

    close_result = analyzer.middle_similarity(
        seed.segments.middle, close.segments.middle
    )
    distant_result = analyzer.middle_similarity(
        seed.segments.middle, distant.segments.middle
    )

    assert 0.0 <= close_result.score <= 1.0
    assert close_result.score > distant_result.score
    assert "tempo" in close_result.factors
    assert "key" in close_result.factors


def test_transition_prefers_real_blend_over_same_artist_song(
    catalog, settings
):
    analyzer = TransitionAnalyzer(settings)
    seed = catalog.song("s003")

    good = analyzer.score(seed.segments.outro, catalog.song("s004").segments.intro)
    bad = analyzer.score(seed.segments.outro, catalog.song("s001").segments.intro)

    assert 0.0 <= good.score <= 1.0
    assert good.score > bad.score
    assert good.factors["key"] == 1.0
    assert good.factors["tempo"] > bad.factors["tempo"]


def test_instrument_compatibility_uses_overall_and_local(catalog, settings):
    analyzer = AudioAnalyzer(settings)
    seed = catalog.song("s003")
    candidate = catalog.song("s017")
    result = analyzer.instrument_compatibility(seed, candidate)

    assert result.score == 1.0
    assert result.factors["overall"] == 1.0
    assert result.factors["local"] == 1.0


def test_missing_key_is_omitted_and_reported(catalog, settings):
    analyzer = AudioAnalyzer(settings)
    seed = catalog.song("s003")
    candidate = catalog.song("s004")
    seed_middle = seed.segments.middle.model_copy(update={"key": None})

    result = analyzer.middle_similarity(seed_middle, candidate.segments.middle)

    assert 0.0 <= result.score <= 1.0
    assert "key" not in result.factors
    assert any("key" in caveat.lower() for caveat in result.caveats)


def test_transition_missing_key_is_renormalized(catalog, settings):
    analyzer = TransitionAnalyzer(settings)
    seed = catalog.song("s003")
    candidate = catalog.song("s004")
    outro = seed.segments.outro.model_copy(update={"key": None})

    result = analyzer.score(outro, candidate.segments.intro)

    assert 0.0 <= result.score <= 1.0
    assert "key" not in result.factors
    assert any("key" in caveat.lower() for caveat in result.caveats)
