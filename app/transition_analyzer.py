"""Transition compatibility between the outro of A and the intro of B."""

from __future__ import annotations

from app.audio_analyzer import ComponentResult
from app.config import SETTINGS, Settings
from app.metrics import (
    feature_closeness,
    jaccard,
    key_compatibility,
    tempo_closeness,
    weighted_average,
)
from app.models import SegmentFeatures


class TransitionAnalyzer:
    def __init__(self, settings: Settings = SETTINGS):
        self.settings = settings

    def score(
        self,
        seed_outro: SegmentFeatures,
        candidate_intro: SegmentFeatures,
    ) -> ComponentResult:
        caveats: list[str] = []
        factors: dict[str, float] = {
            "tempo": tempo_closeness(
                seed_outro.bpm,
                candidate_intro.bpm,
                self.settings.tempo_tolerance,
            ),
            "energy": feature_closeness(
                seed_outro.energy,
                candidate_intro.energy,
                self.settings.energy_continuity_tolerance,
            ),
        }

        key_score = key_compatibility(seed_outro.key, candidate_intro.key)
        if key_score is not None:
            factors["key"] = key_score
        else:
            caveats.append(
                "Musical key unavailable at the transition point; key factor omitted."
            )

        local_instruments = jaccard(
            seed_outro.instruments,
            candidate_intro.instruments,
        )
        if local_instruments is not None:
            factors["instruments"] = local_instruments
        else:
            caveats.append(
                "Local instrument tags unavailable; local instrument factor omitted."
            )

        texture = (
            feature_closeness(
                seed_outro.acousticness,
                candidate_intro.acousticness,
                self.settings.middle_tolerances["acousticness"],
            )
            + feature_closeness(
                seed_outro.instrumentalness,
                candidate_intro.instrumentalness,
                self.settings.middle_tolerances["instrumentalness"],
            )
        ) / 2.0
        factors["texture"] = texture

        return ComponentResult(
            score=weighted_average(factors, self.settings.transition_weights),
            factors=factors,
            caveats=caveats,
        )
