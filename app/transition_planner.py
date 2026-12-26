"""Transition planning between two songs.

This module is deliberately separate from ``recommendation_engine``. It reuses
the existing transition compatibility analysis (outro -> intro) and metadata
metrics to decide *how* two songs should be mixed. When real audio analysis is
available, measured outro/intro compatibility refines the plan without changing
the recommendation graph.

The planner also produces a bounded set of valid candidate plans so the ML
decision layer can choose among real mixing strategies instead of inheriting
rule-based outputs as ground truth.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from app.audio_features import CompatibilityAnalysis
from app.metrics import clamp, feature_closeness, key_compatibility, tempo_closeness
from app.models import Song
from app.transition_analyzer import TransitionAnalyzer

# Available mixing strategies (technique -> short description).
#
# These are candidate actions, not ground-truth labels.  The adaptive decision
# engine selects among them per track pair using BPM/Energy guidelines as
# context, never as fixed BPM-to-technique or Energy-to-technique mappings.
TECHNIQUES: dict[str, str] = {
    "beatmatched_crossfade": "Beat-aligned crossfade with a small tempo nudge.",
    "crossfade": "Simple equal-power crossfade.",
    "eq_swap": "Gradual multi-band EQ exchange (bass/mid/high) between tracks.",
    "smooth_crossfade": "Longer equal-power crossfade for highly compatible tracks.",
    "bass_conscious_transition": "Equal-power crossfade with low-frequency ducking.",
    "filter_transition": "Low-pass sweep on outgoing + high-pass sweep on incoming.",
    "energy_matched_transition": "Short crossfade with gain shaping for energy steps.",
    "crossfade_eq": "Crossfade with bass-conscious EQ.",
    "short_crossfade": "Compact crossfade for moderate compatibility.",
    "fade_out_fade_in": "Sequential fade-out / fade-in when compatibility is low.",
    "echo_out": "Dub-style echo tail on the outgoing track as it fades out.",
    "drop_swap": "Incoming track's drop aligned to the transition peak.",
    "loop_transition": "Outgoing outro section looped while the next track fades in.",
    "scratch_transition": "Rhythmic amplitude gating (stutter) on the outgoing track.",
    "phrase_mix": "Transition aligned to detected musical phrase boundaries.",
}


@dataclass(frozen=True)
class TransitionPlan:
    from_song_id: str
    to_song_id: str
    from_title: str
    to_title: str
    technique: str
    transition_start_sec: float
    transition_duration_sec: float
    overlap_sec: float
    from_window_sec: float
    to_window_sec: float
    tempo_factor: float
    beatmatch: bool
    key_score: float | None
    bpm_score: float
    energy_score: float
    loudness_delta_db: float | None
    vocal_overlap_risk: str
    bass_clash_risk: str
    eq_plan: dict[str, float | bool]
    volume_automation: dict[str, float | str]
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    compatibility_score: float = 0.0
    can_render_audio: bool = False
    # Audio-aware / ML decision fields (defaults preserve legacy callers).
    decision_source: str = "rule_based_fallback"
    analysis_source: str = "catalog_measured_audio"
    audio_analysis_available: bool = False
    model_version: str | None = None
    predicted_quality: float | None = None
    model_confidence: float | None = None
    beat_alignment: float | None = None
    harmonic_score: float | None = None
    spectral_score: float | None = None
    tempo_ratio: float | None = None
    half_double_time: bool = False
    render_notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class TransitionPlanner:
    """Choose transition parameters from metadata and optional measured audio."""

    def __init__(self, transition_analyzer: TransitionAnalyzer | None = None):
        self.transition_analyzer = transition_analyzer or TransitionAnalyzer()

    @staticmethod
    def _tempo_factor(from_bpm: float, to_bpm: float) -> tuple[float, bool, float]:
        """Return (factor applied to next track, beatmatch_used, bpm_score).

        The factor is kept small so the change is musically plausible.
        """
        if from_bpm <= 0 or to_bpm <= 0:
            return 1.0, False, 0.0

        candidates: list[tuple[float, float, float]] = []  # (abs_delta, factor, score)
        for multiplier in (0.5, 1.0, 2.0):
            target = from_bpm / (to_bpm * multiplier)
            score = tempo_closeness(from_bpm, to_bpm * multiplier, tolerance=0.20)
            candidates.append((abs(target - 1.0), target, score))
        _, raw_factor, score = min(candidates, key=lambda item: item[0])

        # Only apply small tempo nudges. Larger gaps fall back to crossfade.
        if 0.94 <= raw_factor <= 1.06:
            return round(raw_factor, 4), abs(raw_factor - 1.0) >= 0.005, score
        return 1.0, False, score

    @staticmethod
    def _vocal_overlap_risk(
        from_song: Song,
        to_song: Song,
        compatibility: CompatibilityAnalysis | None = None,
    ) -> str:
        if compatibility is not None and compatibility.vocal_overlap_risk != "unknown":
            return compatibility.vocal_overlap_risk
        # No real vocal-stem analysis exists; instrumentalness is the safest proxy.
        from_instr = from_song.segments.outro.instrumentalness
        to_instr = to_song.segments.intro.instrumentalness
        vocal_presence = 1.0 - ((from_instr + to_instr) / 2.0)
        if vocal_presence >= 0.72:
            return "high"
        if vocal_presence >= 0.45:
            return "medium"
        return "low"

    @staticmethod
    def _bass_clash_risk(
        from_song: Song,
        to_song: Song,
        compatibility: CompatibilityAnalysis | None = None,
    ) -> str:
        if compatibility is not None and compatibility.bass_clash_risk:
            return compatibility.bass_clash_risk
        # Heuristic: energetic/electronic intros+outros with close timing need bass care.
        from_e = from_song.segments.outro.energy
        to_e = to_song.segments.intro.energy
        electronic_tokens = {
            "synth",
            "bass",
            "drum machine",
            "808",
            "sub",
            "kick",
            "electronic",
        }
        from_tags = {i.lower() for i in from_song.segments.outro.instruments}
        to_tags = {i.lower() for i in to_song.segments.intro.instruments}
        electronic = bool((from_tags | to_tags) & electronic_tokens)
        score = (from_e + to_e) / 2.0 + (0.15 if electronic else 0.0)
        if score >= 0.82:
            return "high"
        if score >= 0.58:
            return "medium"
        return "low"

    def plan(
        self,
        from_song: Song,
        to_song: Song,
        *,
        from_duration_sec: float | None = None,
        to_duration_sec: float | None = None,
        from_loudness_db: float | None = None,
        to_loudness_db: float | None = None,
        can_render_audio: bool = False,
        compatibility: CompatibilityAnalysis | None = None,
        technique_override: str | None = None,
        overlap_override: float | None = None,
    ) -> TransitionPlan:
        outro = from_song.segments.outro
        intro = to_song.segments.intro
        analysis = self.transition_analyzer.score(outro, intro)
        measured = compatibility is not None

        from_dur = float(from_duration_sec or from_song.duration_sec)
        to_dur = float(to_duration_sec or to_song.duration_sec)

        tempo_factor, beatmatch, bpm_score = self._tempo_factor(outro.bpm, intro.bpm)
        if compatibility and compatibility.tempo_ratio is not None:
            measured_factor = compatibility.tempo_ratio
            if 0.94 <= measured_factor <= 1.06:
                tempo_factor = round(measured_factor, 4)
                beatmatch = abs(tempo_factor - 1.0) >= 0.005
            if compatibility.bpm_score is not None:
                bpm_score = compatibility.bpm_score
        key_score = key_compatibility(outro.key, intro.key)
        energy_score = feature_closeness(outro.energy, intro.energy, tolerance=0.35)
        loudness_delta_db = None
        if compatibility and compatibility.loudness_delta_db is not None:
            loudness_delta_db = compatibility.loudness_delta_db
        elif from_loudness_db is not None and to_loudness_db is not None:
            loudness_delta_db = round(to_loudness_db - from_loudness_db, 2)

        vocal_risk = self._vocal_overlap_risk(from_song, to_song, compatibility)
        bass_risk = self._bass_clash_risk(from_song, to_song, compatibility)

        # Combine measured compatibility with metadata when both are available.
        compat_score = analysis.score
        if measured and compatibility is not None:
            compat_score = round(0.35 * analysis.score + 0.65 * compatibility.score, 4)

        # Duration selection: better compatibility => longer, smoother overlap.
        base = 8.0
        base += (compat_score - 0.5) * 6.0
        if beatmatch:
            base += 1.5
        if vocal_risk == "high":
            base -= 2.0
        if abs((outro.energy) - (intro.energy)) > 0.25:
            base -= 1.0
        overlap = round(clamp(base, 4.0, 14.0), 2)
        if overlap_override is not None:
            overlap = round(clamp(float(overlap_override), 2.0, 20.0), 2)

        # Keep windows inside real file durations.
        max_from_window = max(4.0, from_dur - 2.0)
        max_to_window = max(4.0, to_dur - 1.0)
        from_window = round(min(max_from_window, max(overlap + 3.0, overlap * 1.5)), 2)
        to_window = round(min(max_to_window, max(overlap + 3.0, overlap * 1.5)), 2)
        overlap = round(min(overlap, from_window - 0.5, to_window - 0.5), 2)
        overlap = max(2.0, overlap)

        transition_start_sec = round(max(0.0, from_dur - from_window), 2)

        # Technique selection: no fixed BPM-to-technique or Energy-to-technique
        # mapping here.  When an override is given (used by candidates()) it is
        # honored; otherwise a neutral default is chosen and the adaptive
        # decision engine picks among all candidates per track pair.
        if technique_override and technique_override in TECHNIQUES:
            technique = technique_override
        else:
            technique = "smooth_crossfade"

        # EQ plan targets bass clash; renderer applies it as filters.
        eq_plan: dict[str, float | bool] = {
            "highpass_next_hz": 35.0,
            "lowpass_prev_hz": min(18000.0, 20000.0),
            "duck_prev_bass_db": -3.0 if bass_risk in {"medium", "high"} else -1.0,
            "duck_next_bass_db": (
                -4.0 if bass_risk == "high" else (-2.5 if bass_risk == "medium" else -1.0)
            ),
            "bass_crossover_hz": 180.0,
            "apply_eq": True,
        }
        volume_automation: dict[str, float | str] = {
            "from_curve": "equal_power_out",
            "to_curve": "equal_power_in",
            "target_lufs": -14.0,
            "from_gain_db": 0.0,
            "to_gain_db": round(clamp(-(loudness_delta_db or 0.0), -6.0, 6.0), 2),
            "limiter": True,
        }

        if technique == "fade_out_fade_in":
            eq_plan["apply_eq"] = False
            volume_automation["from_curve"] = "linear_out"
            volume_automation["to_curve"] = "linear_in"
        elif technique == "filter_transition":
            eq_plan["lowpass_prev_hz"] = 2200.0
            eq_plan["duck_prev_bass_db"] = -2.0
            overlap = round(clamp(overlap + 2.0, 4.0, 16.0), 2)
        elif technique == "energy_matched_transition":
            volume_automation["from_gain_db"] = round(
                clamp((loudness_delta_db or 0.0) * 0.25, -2.0, 2.0), 2
            )
            overlap = round(clamp(overlap - 1.0, 3.0, 14.0), 2)
        elif technique == "bass_conscious_transition":
            eq_plan["duck_prev_bass_db"] = -4.0
            eq_plan["duck_next_bass_db"] = -5.0
        elif technique in {"smooth_crossfade", "beatmatched_crossfade", "crossfade"}:
            volume_automation["from_curve"] = "equal_power_out"
            volume_automation["to_curve"] = "equal_power_in"

        reasons: list[str] = []
        reasons.append(
            f"Compatibility {compat_score:.2f} "
            f"({'measured outro/intro + metadata' if measured else 'catalog/user metadata'})."
        )
        if measured and compatibility is not None:
            factors = ", ".join(f"{k} {v:.2f}" for k, v in compatibility.factors.items())
            reasons.append(f"Measured audio factors: {factors or 'none available'}.")
            if compatibility.beat_alignment is not None:
                reasons.append(f"Beat-grid phase alignment {compatibility.beat_alignment:.2f}.")
            if compatibility.half_double_time:
                reasons.append("Half/double-time relationship considered for tempo matching.")
        if key_score is None:
            reasons.append("Key data missing for one side; key was not forced.")
        else:
            reasons.append(f"Camelot key compatibility {key_score:.2f}.")
        if beatmatch:
            reasons.append(
                f"Applied small tempo nudge to next track ({tempo_factor:.4f}x) for beat alignment."
            )
        else:
            reasons.append("No safe tempo nudge applied; kept original tempos.")
        if loudness_delta_db is not None:
            reasons.append(
                f"Measured loudness delta (next-current) {loudness_delta_db:+.2f} dB; gain automation planned."
            )
        else:
            reasons.append("Loudness not measured from audio; renderer will normalize levels.")
        reasons.append(
            f"Vocal-overlap risk {vocal_risk} "
            f"({'spectral heuristic' if measured else 'instrumentalness proxy'}), "
            f"bass-clash risk {bass_risk}."
        )

        warnings = list(compatibility.warnings if compatibility else analysis.caveats)
        if not can_render_audio:
            warnings.append("Playable audio render requires real audio files for both songs.")

        return TransitionPlan(
            from_song_id=from_song.song_id,
            to_song_id=to_song.song_id,
            from_title=from_song.title,
            to_title=to_song.title,
            technique=technique,
            transition_start_sec=transition_start_sec,
            transition_duration_sec=overlap,
            overlap_sec=overlap,
            from_window_sec=from_window,
            to_window_sec=to_window,
            tempo_factor=tempo_factor,
            beatmatch=beatmatch,
            key_score=None if key_score is None else round(key_score, 4),
            bpm_score=round(bpm_score, 4),
            energy_score=round(energy_score, 4),
            loudness_delta_db=loudness_delta_db,
            vocal_overlap_risk=vocal_risk,
            bass_clash_risk=bass_risk,
            eq_plan=eq_plan,
            volume_automation=volume_automation,
            reasons=reasons,
            warnings=warnings,
            compatibility_score=round(compat_score, 4),
            can_render_audio=can_render_audio,
            decision_source="rule_based_fallback",
            analysis_source="librosa_real_audio" if measured else "catalog_measured_audio",
            audio_analysis_available=measured,
            beat_alignment=compatibility.beat_alignment if compatibility else None,
            harmonic_score=compatibility.harmonic_score if compatibility else None,
            spectral_score=compatibility.spectral_score if compatibility else None,
            tempo_ratio=compatibility.tempo_ratio if compatibility else None,
            half_double_time=compatibility.half_double_time if compatibility else False,
        )

    def candidates(
        self,
        from_song: Song,
        to_song: Song,
        compatibility: CompatibilityAnalysis | None = None,
        **kwargs,
    ) -> list[TransitionPlan]:
        """Return a bounded action space of valid plans for ML selection.

        These are candidate actions, not labels. The ML model selects among them
        based on learned user feedback; rule-based outputs are never treated as
        ground truth.
        """
        base = self.plan(from_song, to_song, compatibility=compatibility, **kwargs)
        overlap = base.overlap_sec
        specs: list[tuple[str, float]] = [
            ("smooth_crossfade", clamp(overlap + 2.0, 4.0, 16.0)),
            ("beatmatched_crossfade", overlap),
            ("crossfade", clamp(overlap, 3.0, 12.0)),
            ("eq_swap", clamp(overlap, 4.0, 14.0)),
            ("bass_conscious_transition", clamp(overlap, 3.0, 12.0)),
            ("filter_transition", clamp(overlap + 1.0, 4.0, 16.0)),
            ("energy_matched_transition", clamp(overlap - 1.0, 3.0, 12.0)),
            ("short_crossfade", clamp(overlap - 2.0, 2.5, 10.0)),
            ("fade_out_fade_in", clamp(overlap - 3.0, 2.5, 8.0)),
            ("echo_out", clamp(overlap + 1.0, 4.0, 14.0)),
            ("drop_swap", clamp(overlap, 4.0, 14.0)),
            ("loop_transition", clamp(overlap + 1.0, 5.0, 16.0)),
            ("scratch_transition", clamp(overlap - 1.0, 3.0, 10.0)),
            ("phrase_mix", clamp(overlap, 4.0, 14.0)),
        ]
        plans: list[TransitionPlan] = []
        seen: set[tuple[str, float]] = set()
        for technique, duration in specs:
            key = (technique, round(duration, 2))
            if key in seen:
                continue
            seen.add(key)
            plans.append(
                self.plan(
                    from_song,
                    to_song,
                    compatibility=compatibility,
                    technique_override=technique,
                    overlap_override=duration,
                    **kwargs,
                )
            )
        return plans
