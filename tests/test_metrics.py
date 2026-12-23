"""Tests for bounded similarity primitives."""

from __future__ import annotations

import pytest

from app.metrics import (
    cosine_similarity_normalized,
    feature_closeness,
    jaccard,
    key_compatibility,
    tempo_closeness,
    weighted_average,
)
from app.models import MusicalKey


def key(camelot: str) -> MusicalKey:
    from app.models import CAMELOT_TO_KEY

    tonic, mode = CAMELOT_TO_KEY[camelot]
    return MusicalKey(tonic=tonic, mode=mode, camelot=camelot)


def test_tempo_closeness_exact_and_half_double():
    assert tempo_closeness(120, 120) == pytest.approx(1.0)
    assert tempo_closeness(90, 180) == pytest.approx(1.0)
    assert tempo_closeness(90, 45) == pytest.approx(1.0)
    assert tempo_closeness(120, 132) < 1.0
    assert tempo_closeness(120, 132) > 0.0


def test_tempo_closeness_rejects_non_positive_bpm():
    assert tempo_closeness(0, 120) == 0.0
    assert tempo_closeness(120, -1) == 0.0


def test_feature_closeness_bounds():
    assert feature_closeness(0.5, 0.5, 0.25) == pytest.approx(1.0)
    assert feature_closeness(0.5, 0.75, 0.25) == pytest.approx(0.0)
    assert feature_closeness(0.5, 0.9, 0.25) == pytest.approx(0.0)


def test_camelot_compatibility_rules():
    assert key_compatibility(key("11A"), key("11A")) == pytest.approx(1.0)
    assert key_compatibility(key("11A"), key("11B")) == pytest.approx(0.90)
    assert key_compatibility(key("11A"), key("10A")) == pytest.approx(0.80)
    assert key_compatibility(key("11A"), key("10B")) == pytest.approx(0.65)
    assert key_compatibility(key("11A"), key("9A")) == pytest.approx(0.50)
    assert key_compatibility(key("11A"), key("12A")) == pytest.approx(0.80)
    assert key_compatibility(None, key("11A")) is None


def test_jaccard_and_missing_sets():
    assert jaccard(["a", "b"], ["b", "c"]) == pytest.approx(1 / 3)
    assert jaccard([], []) is None
    assert jaccard([], ["a"]) == pytest.approx(0.0)


def test_weighted_average_renormalizes_missing_factor():
    score = weighted_average(
        {"a": 1.0, "b": 0.0},
        {"a": 0.5, "b": 0.5, "missing": 1.0},
    )
    assert score == pytest.approx(0.5)


def test_embedding_cosine_is_bounded():
    assert cosine_similarity_normalized([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity_normalized([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(0.0)
    assert cosine_similarity_normalized([1.0], [1.0, 0.0]) == 0.0
    assert cosine_similarity_normalized([0.0, 0.0], [1.0, 0.0]) == 0.0
