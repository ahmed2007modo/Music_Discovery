"""Human-readable and structured recommendation explanations."""

from __future__ import annotations

from dataclasses import dataclass, field

from app.audio_analyzer import ComponentResult
from app.graph_engine import GraphPath
from app.models import (
    DiscoveryPreference,
    EnergyPreference,
    MusicCatalog,
    Song,
    TempoPreference,
    VibePreference,
)


@dataclass(frozen=True)
class ExplanationFactor:
    name: str
    score: float
    detail: str


@dataclass(frozen=True)
class Explanation:
    summary: str
    factors: list[ExplanationFactor] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)


def _key_label(key) -> str:
    return key.camelot if key is not None else "unavailable"


def _overlap_text(left: list[str], right: list[str]) -> str:
    left_set = set(left)
    right_set = set(right)
    shared = sorted(left_set & right_set)
    union = left_set | right_set
    ratio = len(shared) / len(union) if union else 0.0
    shared_text = ", ".join(shared) if shared else "none"
    return f"{ratio:.2f} overlap (shared: {shared_text})"


class ExplanationBuilder:
    def __init__(self, catalog: MusicCatalog):
        self.catalog = catalog

    def _describe_path(self, path: GraphPath) -> str:
        entity_types = path.node_types[1:-1]
        labels = path.labels

        if entity_types == ("album",):
            return f"Same album: {labels[1]}."
        if entity_types == ("artist",):
            return f"Same artist: {labels[1]}."
        if entity_types == ("producer",):
            return f"Shares producer {labels[1]} with the seed."
        if entity_types == ("genre",):
            return f"Shared genre: {labels[1]}."
        if entity_types == ("artist", "artist"):
            return f"Collaborator bridge: {labels[1]} ↔ {labels[2]}."
        if entity_types == ("artist", "artist", "artist"):
            return (
                f"Extended collaborator chain: "
                f"{labels[1]} ↔ {labels[2]} ↔ {labels[3]}."
            )
        if entity_types == ("artist", "label", "artist"):
            return (
                f"Same label roster: {labels[2]} "
                f"(via {labels[1]} and {labels[3]})."
            )
        return "Graph path: " + " → ".join(labels) + "."

    @staticmethod
    def _short_link(path: GraphPath) -> str:
        entity_types = path.node_types[1:-1]
        if entity_types == ("album",):
            return "shared album"
        if entity_types == ("artist",):
            return "shared artist"
        if entity_types == ("producer",):
            return "shared producer"
        if entity_types == ("genre",):
            return "shared genre"
        if entity_types == ("artist", "artist"):
            return "collaborator bridge"
        if entity_types == ("artist", "artist", "artist"):
            return "extended collaborator chain"
        if entity_types == ("artist", "label", "artist"):
            return "same label roster"
        return "graph link"

    def _graph_detail(self, paths: list[GraphPath]) -> str:
        if not paths:
            return "Connected through the music graph."
        best = max(paths, key=lambda item: item.strength)
        detail = self._describe_path(best)
        extras = []
        for path in sorted(paths, key=lambda item: item.strength, reverse=True)[1:]:
            label = self._short_link(path)
            if label not in extras:
                extras.append(label)
        if extras:
            detail += " Additional links: " + ", ".join(extras[:3]) + "."
        return detail

    def _transition_detail(
        self,
        seed: Song,
        candidate: Song,
    ) -> str:
        outro = seed.segments.outro
        intro = candidate.segments.intro
        return (
            f"Outro {outro.bpm:.0f} BPM → Intro {intro.bpm:.0f} BPM; "
            f"key {_key_label(outro.key)} → {_key_label(intro.key)}; "
            f"energy {outro.energy:.2f} → {intro.energy:.2f}; "
            f"local instruments {_overlap_text(outro.instruments, intro.instruments)}."
        )

    @staticmethod
    def _musical_detail(seed: Song, candidate: Song) -> str:
        a = seed.segments.middle
        b = candidate.segments.middle
        return (
            f"Middle sections: tempo {a.bpm:.0f}→{b.bpm:.0f} BPM, "
            f"energy {a.energy:.2f}→{b.energy:.2f}, "
            f"valence {a.valence:.2f}→{b.valence:.2f}, "
            f"acousticness {a.acousticness:.2f}→{b.acousticness:.2f}."
        )

    @staticmethod
    def _instrument_detail(seed: Song, candidate: Song) -> str:
        return (
            "Overall instruments "
            + _overlap_text(seed.features.instruments, candidate.features.instruments)
            + "; outro→intro "
            + _overlap_text(
                seed.segments.outro.instruments,
                candidate.segments.intro.instruments,
            )
            + "."
        )

    @staticmethod
    def _preference_lines(seed: Song, candidate: Song, preferences) -> list[str]:
        lines: list[str] = []
        tempo_delta = candidate.features.bpm - seed.features.bpm
        energy_delta = candidate.features.energy - seed.features.energy

        if preferences.tempo == TempoPreference.HIGHER:
            lines.append(f"requested higher BPM (Δ{tempo_delta:+.0f})")
        elif preferences.tempo == TempoPreference.LOWER:
            lines.append(f"requested lower BPM (Δ{tempo_delta:+.0f})")
        elif preferences.tempo == TempoPreference.SIMILAR:
            lines.append(f"requested similar BPM (Δ{tempo_delta:+.0f})")

        if preferences.energy == EnergyPreference.MORE:
            lines.append(f"requested more energy (Δ{energy_delta:+.2f})")
        elif preferences.energy == EnergyPreference.LESS:
            lines.append(f"requested less energy (Δ{energy_delta:+.2f})")
        elif preferences.energy == EnergyPreference.SIMILAR:
            lines.append(f"requested similar energy (Δ{energy_delta:+.2f})")

        if preferences.vibe == VibePreference.SIMILAR:
            lines.append("requested similar middle-section vibe")
        elif preferences.vibe == VibePreference.DIFFERENT:
            lines.append("requested different middle-section vibe")

        return lines

    def build(
        self,
        *,
        seed: Song,
        candidate: Song,
        graph_paths: list[GraphPath],
        graph_score: float,
        transition: ComponentResult,
        musical: ComponentResult,
        instrument: ComponentResult,
        preferences,
        preference_score: float | None,
        novelty_score: float,
        weights: dict[str, float],
    ) -> Explanation:
        graph_detail = self._graph_detail(graph_paths)
        transition_detail = self._transition_detail(seed, candidate)
        musical_detail = self._musical_detail(seed, candidate)
        instrument_detail = self._instrument_detail(seed, candidate)
        preference_lines = self._preference_lines(seed, candidate, preferences)

        # Build the list explicitly to keep field order readable.
        factors = [
            ExplanationFactor(
                name="graph",
                score=graph_score,
                detail=graph_detail,
            ),
            ExplanationFactor(
                name="transition",
                score=transition.score,
                detail=transition_detail,
            ),
            ExplanationFactor(
                name="musical_similarity",
                score=musical.score,
                detail=musical_detail,
            ),
            ExplanationFactor(
                name="instrument",
                score=instrument.score,
                detail=instrument_detail,
            ),
        ]
        if weights.get("novelty", 0.0) > 0:
            novelty_detail = (
                "Different artist and a less direct graph path increase discovery value."
                if candidate.artist_id != seed.artist_id
                else "Same artist, so discovery value is limited."
            )
            factors.append(
                ExplanationFactor(
                    name="novelty",
                    score=novelty_score,
                    detail=novelty_detail,
                )
            )
        if preference_score is not None and preference_lines:
            factors.append(
                ExplanationFactor(
                    name="preference",
                    score=preference_score,
                    detail="Preference alignment: "
                    + ", ".join(preference_lines)
                    + ".",
                )
            )

        summary_parts = [graph_detail]
        if transition.score >= 0.62:
            summary_parts.append(
                f"The outro blends into the intro at "
                f"{seed.segments.outro.bpm:.0f}→{candidate.segments.intro.bpm:.0f} BPM "
                f"with key {_key_label(seed.segments.outro.key)}→"
                f"{_key_label(candidate.segments.intro.key)} and energy "
                f"{seed.segments.outro.energy:.2f}→{candidate.segments.intro.energy:.2f}."
            )
        elif transition.score >= 0.45:
            summary_parts.append(
                f"The transition is workable but not seamless "
                f"({seed.segments.outro.bpm:.0f}→{candidate.segments.intro.bpm:.0f} BPM)."
            )

        if musical.score >= 0.65:
            summary_parts.append(
                "Middle sections share a similar musical atmosphere."
            )
        if instrument.score >= 0.70:
            summary_parts.append(
                "Instrument palettes overlap enough to support the blend."
            )
        if preference_lines:
            summary_parts.append(
                "Preference alignment: " + ", ".join(preference_lines) + "."
            )
        if (
            preferences.discovery == DiscoveryPreference.NEW
            and candidate.artist_id != seed.artist_id
        ):
            summary_parts.append("Different artist adds discovery value.")

        caveats: list[str] = []
        sources = {seed.source, candidate.source}
        if "synthetic" in sources:
            caveats.append(
                "Synthetic audio features: these scores are simulated, "
                "not measured audio."
            )
        if "generated" in sources:
            caveats.append(
                "Original synthesized audio: BPM, key and energy are measured "
                "from the generated waveform; danceability, valence and "
                "acousticness are descriptor heuristics, not human labels."
            )
        if "public_domain" in sources:
            caveats.append(
                "Public-domain composition with an original synthesized "
                "arrangement: not a commercial recording or a faithful score "
                "transcription."
            )
        if "user" in sources:
            caveats.append(
                "Uploaded song: audio features are user-provided or neutral "
                "defaults, not analyzed audio."
            )
        for caveat in transition.caveats + musical.caveats + instrument.caveats:
            if caveat not in caveats:
                caveats.append(caveat)

        return Explanation(
            summary=" ".join(summary_parts),
            factors=factors,
            caveats=caveats,
        )
