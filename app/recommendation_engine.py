"""Recommendation orchestration: graph candidates + audio scores + intent."""

from __future__ import annotations

from dataclasses import dataclass, field

from app.audio_analyzer import AudioAnalyzer, ComponentResult
from app.config import SETTINGS, Settings
from app.explanations import Explanation, ExplanationBuilder
from app.graph_engine import Candidate, GraphEngine, GraphPath
from app.metrics import clamp, feature_closeness, jaccard, tempo_closeness
from app.models import (
    DiscoveryPreference,
    EnergyPreference,
    MusicCatalog,
    Song,
    TempoPreference,
    TransitionPreference,
    VibePreference,
)
from app.transition_analyzer import TransitionAnalyzer

WEIGHT_NAMES = ("graph", "transition", "musical_similarity", "instrument", "novelty")


@dataclass(frozen=True)
class Recommendation:
    rank: int
    song: Song
    final_score: float
    graph_score: float
    transition_score: float
    musical_similarity_score: float
    instrument_score: float
    novelty_score: float
    preference_score: float | None
    graph_paths: list[GraphPath]
    explanation: Explanation


@dataclass(frozen=True)
class RecommendationResult:
    seed: Song
    recommendations: list[Recommendation] = field(default_factory=list)
    weights: dict[str, float] = field(default_factory=dict)
    candidate_count: int = 0
    intent_profile: str = "balanced"


class RecommendationEngine:
    def __init__(
        self,
        catalog: MusicCatalog,
        graph: GraphEngine,
        audio: AudioAnalyzer,
        transition: TransitionAnalyzer,
        settings: Settings = SETTINGS,
    ):
        self.catalog = catalog
        self.graph = graph
        self.audio = audio
        self.transition = transition
        self.settings = settings
        self.explanations = ExplanationBuilder(catalog)

    # ------------------------------------------------------------------
    # Weights and intent
    # ------------------------------------------------------------------
    def _weights_for(
        self,
        preferences,
        overrides: dict[str, float] | None,
    ) -> tuple[dict[str, float], str]:
        if overrides is not None:
            unknown = set(overrides) - set(WEIGHT_NAMES)
            if unknown:
                raise ValueError(f"Unknown weight names: {sorted(unknown)}")
            if any(value < 0 for value in overrides.values()):
                raise ValueError("Weights must be non-negative")
            if sum(overrides.values()) <= 0:
                raise ValueError("At least one weight must be positive")
            raw = {name: float(overrides.get(name, 0.0)) for name in WEIGHT_NAMES}
            total = sum(raw.values())
            return {name: value / total for name, value in raw.items()}, "custom"

        weights = dict(self.settings.default_weights)
        labels: list[str] = []

        if preferences.transition == TransitionPreference.SMOOTH:
            self._apply_adjustment(weights, "smooth_transition")
            labels.append("smooth")

        if preferences.discovery == DiscoveryPreference.NEW:
            self._apply_adjustment(weights, "discover_new")
            labels.append("discover")
        elif preferences.discovery == DiscoveryPreference.FAMILIAR:
            self._apply_adjustment(weights, "familiar")
            labels.append("familiar")

        if preferences.vibe == VibePreference.SIMILAR:
            self._apply_adjustment(weights, "similar_vibe")
            labels.append("vibe")

        weights = {name: max(0.0, weights.get(name, 0.0)) for name in WEIGHT_NAMES}
        total = sum(weights.values())
        if total <= 0:
            weights = dict(self.settings.default_weights)
            total = sum(weights.values())
        weights = {name: value / total for name, value in weights.items()}
        return weights, "+".join(labels) if labels else "balanced"

    def _apply_adjustment(self, weights: dict[str, float], name: str) -> None:
        for key, delta in self.settings.intent_adjustments.get(name, {}).items():
            weights[key] = weights.get(key, 0.0) + delta

    # ------------------------------------------------------------------
    # Preference scores
    # ------------------------------------------------------------------
    def _preference_scores(
        self,
        seed: Song,
        candidate: Song,
        musical_score: float,
        preferences,
    ) -> dict[str, float]:
        scores: dict[str, float] = {}

        tempo_delta = candidate.features.bpm - seed.features.bpm
        if preferences.tempo == TempoPreference.HIGHER:
            scores["tempo"] = clamp(
                tempo_delta / self.settings.preference_tempo_delta
            )
        elif preferences.tempo == TempoPreference.LOWER:
            scores["tempo"] = clamp(
                -tempo_delta / self.settings.preference_tempo_delta
            )
        elif preferences.tempo == TempoPreference.SIMILAR:
            scores["tempo"] = tempo_closeness(
                seed.features.bpm,
                candidate.features.bpm,
                tolerance=0.15,
            )

        energy_delta = candidate.features.energy - seed.features.energy
        if preferences.energy == EnergyPreference.MORE:
            scores["energy"] = clamp(
                energy_delta / self.settings.preference_energy_delta
            )
        elif preferences.energy == EnergyPreference.LESS:
            scores["energy"] = clamp(
                -energy_delta / self.settings.preference_energy_delta
            )
        elif preferences.energy == EnergyPreference.SIMILAR:
            scores["energy"] = feature_closeness(
                seed.features.energy,
                candidate.features.energy,
                tolerance=0.25,
            )

        if preferences.vibe == VibePreference.SIMILAR:
            scores["vibe"] = musical_score
        elif preferences.vibe == VibePreference.DIFFERENT:
            scores["vibe"] = 1.0 - musical_score

        return scores

    # ------------------------------------------------------------------
    # Ranking
    # ------------------------------------------------------------------
    @staticmethod
    def _novelty(seed: Song, candidate: Song, graph_score: float) -> float:
        genre_overlap = jaccard(seed.genre_ids, candidate.genre_ids)
        genre_distance = 1.0 - (genre_overlap if genre_overlap is not None else 0.0)
        different_artist = 1.0 if seed.artist_id != candidate.artist_id else 0.0
        return clamp(
            0.50 * (1.0 - graph_score)
            + 0.30 * different_artist
            + 0.20 * genre_distance
        )

    def recommend(
        self,
        seed_id: str,
        preferences,
        limit: int = 5,
        weights_override: dict[str, float] | None = None,
        playlist_song_ids: set[str] | None = None,
    ) -> RecommendationResult:
        if seed_id not in self.catalog.songs:
            raise KeyError(f"Unknown song {seed_id!r}")

        seed = self.catalog.song(seed_id)
        weights, profile = self._weights_for(preferences, weights_override)
        candidates = self.graph.candidates(seed_id)

        scored: list[Recommendation] = []
        for candidate_info in candidates:
            if candidate_info.song_id == seed_id:
                continue
            # Skip candidates not in the requested playlist.
            if playlist_song_ids is not None and candidate_info.song_id not in playlist_song_ids:
                continue
            candidate = self.catalog.song(candidate_info.song_id)
            transition = self.transition.score(
                seed.segments.outro,
                candidate.segments.intro,
            )
            musical = self.audio.middle_similarity(
                seed.segments.middle,
                candidate.segments.middle,
            )
            instrument = self.audio.instrument_compatibility(seed, candidate)
            novelty = self._novelty(seed, candidate, candidate_info.graph_score)

            components = {
                "graph": candidate_info.graph_score,
                "transition": transition.score,
                "musical_similarity": musical.score,
                "instrument": instrument.score,
                "novelty": novelty,
            }
            base_score = clamp(
                sum(weights[name] * components[name] for name in WEIGHT_NAMES)
            )

            preference_scores = self._preference_scores(
                seed,
                candidate,
                musical.score,
                preferences,
            )
            preference_score = (
                sum(preference_scores.values()) / len(preference_scores)
                if preference_scores
                else None
            )
            if preference_score is None:
                final_score = base_score
            else:
                final_score = clamp(
                    (1.0 - self.settings.preference_blend) * base_score
                    + self.settings.preference_blend * preference_score
                )

            explanation = self.explanations.build(
                seed=seed,
                candidate=candidate,
                graph_paths=candidate_info.paths,
                graph_score=candidate_info.graph_score,
                transition=transition,
                musical=musical,
                instrument=instrument,
                preferences=preferences,
                preference_score=preference_score,
                novelty_score=novelty,
                weights=weights,
            )

            scored.append(
                Recommendation(
                    rank=0,
                    song=candidate,
                    final_score=round(final_score, 4),
                    graph_score=round(candidate_info.graph_score, 4),
                    transition_score=round(transition.score, 4),
                    musical_similarity_score=round(musical.score, 4),
                    instrument_score=round(instrument.score, 4),
                    novelty_score=round(novelty, 4),
                    preference_score=(
                        round(preference_score, 4)
                        if preference_score is not None
                        else None
                    ),
                    graph_paths=candidate_info.paths,
                    explanation=explanation,
                )
            )

        scored.sort(
            key=lambda item: (
                -item.final_score,
                -item.transition_score,
                item.song.song_id,
            )
        )
        ranked = [
            Recommendation(
                rank=index,
                song=item.song,
                final_score=item.final_score,
                graph_score=item.graph_score,
                transition_score=item.transition_score,
                musical_similarity_score=item.musical_similarity_score,
                instrument_score=item.instrument_score,
                novelty_score=item.novelty_score,
                preference_score=item.preference_score,
                graph_paths=item.graph_paths,
                explanation=item.explanation,
            )
            for index, item in enumerate(scored[:limit], start=1)
        ]

        return RecommendationResult(
            seed=seed,
            recommendations=ranked,
            weights=weights,
            candidate_count=len(candidates),
            intent_profile=profile,
        )
