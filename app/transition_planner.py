"""Transition planning between two songs.

This module is deliberately separate from ``recommendation_engine``. It reuses
the existing transition compatibility analysis (outro -> intro) and metadata
metrics to decide *how* to mix two real audio files.

It does not decode audio. It produces a deterministic plan that the renderer can
turn into an actual playable audio clip with ffmpeg.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from app.metrics import clamp, feature_closeness, key_compatibility, tempo_closeness
from app.models import Song
from app.transition_analyzer import TransitionAnalyzer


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

    def to_dict(self) -> dict:
        return asdict(self)


class TransitionPlanner:
    """Choose transition parameters from metadata/segment compatibility."""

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
    def _vocal_overlap_risk(from_song: Song, to_song: Song) -> str:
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
    def _bass_clash_risk(from_song: Song, to_song: Song) -> str:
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
    ) -> TransitionPlan:
        outro = from_song.segments.outro
        intro = to_song.segments.intro
        analysis = self.transition_analyzer.score(outro, intro)

        from_dur = float(from_duration_sec or from_song.duration_sec)
        to_dur = float(to_duration_sec or to_song.duration_sec)

        tempo_factor, beatmatch, bpm_score = self._tempo_factor(outro.bpm, intro.bpm)
        key_score = key_compatibility(outro.key, intro.key)
        energy_score = feature_closeness(outro.energy, intro.energy, tolerance=0.35)
        loudness_delta_db = None
        if from_loudness_db is not None and to_loudness_db is not None:
            loudness_delta_db = round(to_loudness_db - from_loudness_db, 2)

        vocal_risk = self._vocal_overlap_risk(from_song, to_song)
        bass_risk = self._bass_clash_risk(from_song, to_song)

        # Duration selection: better compatibility => longer, smoother overlap.
        base = 8.0
        base += (analysis.score - 0.5) * 6.0
        if beatmatch:
            base += 1.5
        if vocal_risk == "high":
            base -= 2.0
        if abs(outro.energy - intro.energy) > 0.25:
            base -= 1.0
        overlap = round(clamp(base, 4.0, 14.0), 2)

        # Keep windows inside real file durations.
        max_from_window = max(4.0, from_dur - 2.0)
        max_to_window = max(4.0, to_dur - 1.0)
        from_window = round(min(max_from_window, max(overlap + 3.0, overlap * 1.5)), 2)
        to_window = round(min(max_to_window, max(overlap + 3.0, overlap * 1.5)), 2)
        overlap = round(min(overlap, from_window - 0.5, to_window - 0.5), 2)
        overlap = max(3.0, overlap)

        transition_start_sec = round(max(0.0, from_dur - from_window), 2)

        # Technique selection.
        if beatmatch and analysis.score >= 0.62 and vocal_risk != "high":
            technique = "beatmatched_crossfade"
        elif analysis.score >= 0.72:
            technique = "smooth_crossfade"
        elif analysis.score >= 0.50:
            technique = "crossfade_eq"
        elif energy_score < 0.35 or bpm_score < 0.35:
            technique = "fade_out_fade_in"
            overlap = round(min(overlap, 6.0), 2)
        else:
            technique = "short_crossfade"

        # EQ plan targets bass clash; renderer applies it as filters.
        eq_plan = {
            "highpass_next_hz": 35.0,
            "lowpass_prev_hz": 18000.0,
            "duck_prev_bass_db": -2.5 if bass_risk in {"medium", "high"} else -1.0,
            "duck_next_bass_db": -3.5 if bass_risk == "high" else (-2.0 if bass_risk == "medium" else -1.0),
            "bass_crossover_hz": 180.0,
            "apply_eq": True,
        }
        if technique == "fade_out_fade_in":
            eq_plan["apply_eq"] = False

        volume_automation = {
            "from_curve": "exp_fade_out",
            "to_curve": "exp_fade_in",
            "target_lufs": -14.0,
            "from_gain_db": 0.0,
            "to_gain_db": round(clamp(-(loudness_delta_db or 0.0), -6.0, 6.0), 2),
            "limiter": True,
        }

        reasons: list[str] = []
        reasons.append(
            f"Outro/intro compatibility {analysis.score:.2f} (tempo {bpm_score:.2f}, energy {energy_score:.2f})."
        )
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
            reasons.append(f"Measured loudness delta (next-current) {loudness_delta_db:+.2f} dB; gain automation planned.")
        else:
            reasons.append("Loudness not measured from audio; renderer will normalize levels.")
        reasons.append(
            f"Vocal-overlap risk {vocal_risk} (instrumentalness proxy), bass-clash risk {bass_risk}."
        )

        warnings = list(analysis.caveats)
        if not can_render_audio:
            warnings.append("Playable audio render requires uploaded audio files for both songs.")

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
            compatibility_score=round(analysis.score, 4),
            can_render_audio=can_render_audio,
        )
