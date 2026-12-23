"""Bounded comparison primitives used by both audio analyzers.

Everything here returns a value in [0, 1] (or ``None`` when a comparison is
genuinely unavailable). Keeping these functions small and pure makes the
scoring behaviour easy to test and explain.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from app.models import MusicalKey


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def feature_closeness(a: float, b: float, tolerance: float) -> float:
    """1.0 when equal, 0.0 once the gap reaches ``tolerance``."""
    if tolerance <= 0:
        raise ValueError("tolerance must be positive")
    return clamp(1.0 - abs(a - b) / tolerance)


def tempo_closeness(
    bpm_a: float,
    bpm_b: float,
    tolerance: float = 0.20,
) -> float:
    """Tempo compatibility that understands half-time and double-time.

    113 BPM should be considered a near-perfect match with 226 BPM, and a
    very good match with 56.5 BPM. Exact equality is a score of 1.0; a
    relative gap of ``tolerance`` (e.g. 20%) is a score of 0.0.
    """
    if bpm_a <= 0 or bpm_b <= 0:
        return 0.0
    if tolerance <= 0:
        raise ValueError("tolerance must be positive")

    best = 0.0
    for factor in (0.5, 1.0, 2.0):
        equivalent = bpm_b * factor
        relative_gap = abs(equivalent - bpm_a) / (bpm_a * tolerance)
        best = max(best, 1.0 - relative_gap)
    return clamp(best)


def jaccard(a: Iterable[str], b: Iterable[str]) -> float | None:
    """Jaccard overlap, or ``None`` when both sets are empty."""
    set_a = set(a)
    set_b = set(b)
    if not set_a and not set_b:
        return None
    union = set_a | set_b
    if not union:
        return None
    return len(set_a & set_b) / len(union)


def key_compatibility(a: MusicalKey | None, b: MusicalKey | None) -> float | None:
    """Camelot-wheel compatibility, or ``None`` when a key is missing.

    The rule set is a deliberate simplification of harmonic mixing:
    identical keys are best, relative major/minor is next, and nearby
    Camelot numbers blend better than distant ones.
    """
    if a is None or b is None:
        return None

    number_a = int(a.camelot[:-1])
    number_b = int(b.camelot[:-1])
    letter_a = a.camelot[-1]
    letter_b = b.camelot[-1]
    same_letter = letter_a == letter_b
    distance = min(abs(number_a - number_b), 12 - abs(number_a - number_b))

    if distance == 0:
        return 1.0 if same_letter else 0.90
    if distance == 1:
        return 0.80 if same_letter else 0.65
    if distance == 2:
        return 0.50 if same_letter else 0.35
    if distance == 3:
        return 0.30 if same_letter else 0.20
    if distance == 4:
        return 0.20 if same_letter else 0.10
    return 0.10 if same_letter else 0.0


def cosine_similarity_normalized(a: list[float], b: list[float]) -> float:
    """Cosine similarity mapped from [-1, 1] onto [0, 1]."""
    if not a or not b or len(a) != len(b):
        return 0.0
    vector_a = np.asarray(a, dtype=float)
    vector_b = np.asarray(b, dtype=float)
    norm_a = float(np.linalg.norm(vector_a))
    norm_b = float(np.linalg.norm(vector_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    cosine = float(np.dot(vector_a, vector_b) / (norm_a * norm_b))
    return clamp((cosine + 1.0) / 2.0)


def weighted_average(
    scores: dict[str, float],
    weights: dict[str, float],
) -> float:
    """Weighted average over available factors, renormalizing missing ones."""
    available = {
        name: weight
        for name, weight in weights.items()
        if name in scores and weight > 0
    }
    total_weight = sum(available.values())
    if total_weight <= 0:
        return 0.0
    return clamp(
        sum(scores[name] * weight for name, weight in available.items())
        / total_weight
    )
