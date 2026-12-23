"""Segment-level audio comparisons.

All features in the sample dataset are synthetic. These classes implement the
real comparison logic; they simply receive hand-authored values instead of
measured audio. A future librosa/Essentia provider can populate the same
``SegmentFeatures`` models without changing this module.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.config import SETTINGS, Settings
from app.metrics import (
    cosine_similarity_normalized,
    feature_closeness,
    jaccard,
    key_compatibility,
    tempo_closeness,
    weighted_average,
)
from app.models import SegmentFeatures, Song


@dataclass(frozen=True)
class ComponentResult:
    score: float
    factors: dict[str, float] = field(default_factory=dict)
    caveats: list[str] = field(default_factory=list)


class AudioAnalyzer:
    def __init__(self, settings: Settings = SETTINGS):
        self.settings = settings

    def middle_similarity(
        self,
        seed_middle: SegmentFeatures,
        candidate_middle: SegmentFeatures,
    ) -> ComponentResult:
        """Similarity of the two middle sections: atmosphere, not transition."""
        caveats: list[str] = []
        factors: dict[str, float] = {
            "tempo": tempo_closeness(
                seed_middle.bpm,
                candidate_middle.bpm,
                self.settings.tempo_tolerance,
            ),
            "energy": feature_closeness(
                seed_middle.energy,
                candidate_middle.energy,
                self.settings.middle_tolerances["energy"],
            ),
            "valence": feature_closeness(
                seed_middle.valence,
                candidate_middle.valence,
                self.settings.middle_tolerances["valence"],
            ),
            "danceability": feature_closeness(
                seed_middle.danceability,
                candidate_middle.danceability,
                self.settings.middle_tolerances["danceability"],
            ),
            "acousticness": feature_closeness(
                seed_middle.acousticness,
                candidate_middle.acousticness,
                self.settings.middle_tolerances["acousticness"],
            ),
            "instrumentalness": feature_closeness(
                seed_middle.instrumentalness,
                candidate_middle.instrumentalness,
                self.settings.middle_tolerances["instrumentalness"],
            ),
        }

        key_score = key_compatibility(seed_middle.key, candidate_middle.key)
        if key_score is not None:
            factors["key"] = key_score
        else:
            caveats.append(
                "Musical key unavailable for one middle section; key factor omitted."
            )

        weights = dict(self.settings.middle_weights)
        if (
            seed_middle.embedding is not None
            and candidate_middle.embedding is not None
        ):
            scale = 1.0 - self.settings.embedding_weight
            weights = {name: weight * scale for name, weight in weights.items()}
            weights["embedding"] = self.settings.embedding_weight
            factors["embedding"] = cosine_similarity_normalized(
                seed_middle.embedding,
                candidate_middle.embedding,
            )

        return ComponentResult(
            score=weighted_average(factors, weights),
            factors=factors,
            caveats=caveats,
        )

    def instrument_compatibility(
        self,
        seed: Song,
        candidate: Song,
    ) -> ComponentResult:
        """Overall instrument overlap plus local outro/intro overlap."""
        caveats: list[str] = []
        overall = jaccard(
            seed.features.instruments,
            candidate.features.instruments,
        )
        local = jaccard(
            seed.segments.outro.instruments,
            candidate.segments.intro.instruments,
        )

        factors: dict[str, float] = {}
        weights = dict(self.settings.instrument_weights)
        if overall is not None:
            factors["overall"] = overall
        if local is not None:
            factors["local"] = local

        if not factors:
            caveats.append(
                "Instrument tags unavailable for both songs; neutral instrument score."
            )
            return ComponentResult(score=0.5, factors={}, caveats=caveats)

        if overall is None or local is None:
            caveats.append(
                "One instrument comparison was unavailable; remaining factor used."
            )
        return ComponentResult(
            score=weighted_average(factors, weights),
            factors=factors,
            caveats=caveats,
        )
