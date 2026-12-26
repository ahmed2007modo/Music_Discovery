"""Adaptive AI DJ transition decision engine.

Reasons about each track pair individually using measured outro (Track A) and
intro (Track B) audio characteristics.  BPM and Energy tables are used as
*supporting context*, never as fixed BPM-to-technique or Energy-to-technique
mappings.  The engine considers every available technique, evaluates whether
combining techniques would improve the result, selects the most appropriate
transition for the specific pair, explains why, and explicitly represents
missing or low-confidence measurements.

When a trained, validated ML model exists it informs the selection; otherwise
the rule-based guideline reasoning is used as an explicit fallback.  Rule-based
outputs are never treated as ground-truth training labels.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.audio_features import AudioAnalysis, CompatibilityAnalysis
from app.dj_ml import MixDecisionEngine, MixModelError
from app.metrics import clamp
from app.models import SegmentFeatures
from app.transition_planner import (
    TECHNIQUES,
    TransitionPlan,
    TransitionPlanner,
)
from app.transition_validator import TransitionPlanValidator

# ---------------------------------------------------------------------------
# Musical context for one track pair
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PairContext:
    """All measured characteristics for one (A outro -> B intro) pair."""

    # --- BPM / tempo -----------------------------------------------------
    bpm_a: float | None
    bpm_b: float | None
    bpm_diff_bpm: float | None          # absolute BPM difference
    bpm_diff_percent: float | None       # relative difference vs A
    half_double_time: bool               # 0.5x / 2x relationship detected
    tempo_ratio: float | None            # A / B (after half/double correction)
    beat_confidence_a: float | None
    beat_confidence_b: float | None
    tempo_stability_a: float | None
    tempo_stability_b: float | None
    beat_alignment: float | None         # 0..1 phase alignment of grids

    # --- Energy ----------------------------------------------------------
    energy_a: float | None               # outro RMS energy (0..1)
    energy_b: float | None               # intro RMS energy (0..1)
    energy_diff: float | None            # B - A (signed, so direction matters)
    energy_direction: str | None         # "up", "down", "same"

    # --- Key / harmonic --------------------------------------------------
    key_a: str | None
    key_b: str | None
    harmonic_score: float | None
    key_confidence_a: float | None
    key_confidence_b: float | None

    # --- Loudness / spectral / vocal -------------------------------------
    loudness_delta_db: float | None      # B - A in LUFS
    spectral_score: float | None         # timbral similarity 0..1
    vocal_overlap_risk: str              # "low" | "medium" | "high" | "unknown"
    bass_clash_risk: str                 # "low" | "medium" | "high" | "unknown"

    # --- Structural ------------------------------------------------------
    phrase_boundaries_a: list[float]     # detected boundaries in A's outro
    phrase_boundaries_b: list[float]     # detected boundaries in B's intro
    drop_confidence_b: float | None      # how clearly a drop exists in B intro

    # --- Aggregates ------------------------------------------------------
    compatibility_score: float           # 0..1 measured outro/intro compatibility
    analysis_available: bool             # real audio measured on both sides
    from_duration_sec: float | None
    to_duration_sec: float | None
    warnings: list[str] = field(default_factory=list)

    # --- Guideline suitability scores (0..1, computed by engine) ---------
    @property
    def bpm_suitability(self) -> dict[str, float]:
        """How well each tempo strategy fits this pair (0..1). Higher is better."""
        out: dict[str, float] = {}
        if self.bpm_a is None or self.bpm_b is None:
            return {"beatmatch": 0.0, "gradual_tempo": 0.0, "controlled_tempo": 0.0,
                    "phrase_mixing": 0.0, "creative": 0.5}
        diff = self.bpm_diff_bpm or 0.0
        ratio = abs(self.tempo_ratio or 1.0)
        # Beatmatching: small absolute BPM diff + stable grids
        beatmatch = clamp(1.0 - diff / 3.0) * clamp((self.beat_confidence_a or 0.5)
                                                     * (self.beat_confidence_b or 0.5))
        # Gradual tempo: 3-6 BPM
        gradual = clamp(1.0 - abs(diff - 4.5) / 4.5)
        # Controlled: 6-10 BPM
        controlled = clamp(1.0 - abs(diff - 8.0) / 6.0)
        # Phrase mixing: 10-20 BPM or half/double
        phrase = clamp(1.0 - abs(diff - 15.0) / 15.0) if diff > 6 else 0.3
        if self.half_double_time:
            phrase = max(phrase, 0.8)
        # Creative: above 20 BPM or anything else
        creative = clamp(diff / 30.0) if diff > 10 else 0.2
        return {
            "beatmatch": round(beatmatch, 3),
            "gradual_tempo": round(gradual, 3),
            "controlled_tempo": round(controlled, 3),
            "phrase_mixing": round(phrase, 3),
            "creative": round(creative, 3),
        }

    @property
    def energy_suitability(self) -> dict[str, float]:
        """How well each energy strategy fits this pair (0..1)."""
        out: dict[str, float] = {}
        if self.energy_a is None or self.energy_b is None:
            return {"smooth": 0.5, "gradual": 0.5, "filter": 0.5, "creative": 0.5}
        diff = abs(self.energy_diff or 0.0)
        direction = self.energy_direction or "same"
        # Smooth: 0-0.10
        smooth = clamp(1.0 - diff / 0.10)
        # Gradual build/reduction: 0.10-0.20
        gradual = clamp(1.0 - abs(diff - 0.15) / 0.15)
        # Filter / controlled build-up: 0.20-0.35
        filter_t = clamp(1.0 - abs(diff - 0.275) / 0.175)
        # Creative / drop swap: > 0.35
        creative = clamp((diff - 0.35) / 0.30) if diff > 0.35 else 0.15
        # Direction matters: a strong build-up (B >> A) suits a drop swap or
        # filter rise; a strong reduction suits an echo out.
        if direction == "up" and diff > 0.25:
            creative = min(1.0, creative + 0.2)
        if direction == "down" and diff > 0.25:
            creative = min(1.0, creative + 0.15)  # echo out fits reductions
        return {
            "smooth": round(smooth, 3),
            "gradual": round(gradual, 3),
            "filter": round(filter_t, 3),
            "creative": round(creative, 3),
        }


# ---------------------------------------------------------------------------
# Context builder
# ---------------------------------------------------------------------------


def build_pair_context(
    from_analysis: AudioAnalysis | None,
    to_analysis: AudioAnalysis | None,
    compatibility: CompatibilityAnalysis | None,
    from_duration_sec: float | None = None,
    to_duration_sec: float | None = None,
) -> PairContext:
    """Build a :class:`PairContext` from measured audio, representing missing
    data explicitly instead of fabricating values."""
    warnings: list[str] = []

    outro = from_analysis.segments.get("outro") if from_analysis else None
    intro = to_analysis.segments.get("intro") if to_analysis else None

    bpm_a = outro.bpm if outro else (from_analysis.bpm if from_analysis else None)
    bpm_b = intro.bpm if intro else (to_analysis.bpm if to_analysis else None)

    bpm_diff_bpm: float | None = None
    bpm_diff_percent: float | None = None
    tempo_ratio = None
    half_double_time = False
    if bpm_a and bpm_b:
        bpm_diff_bpm = round(abs(bpm_a - bpm_b), 2)
        bpm_diff_percent = round(abs(bpm_a - bpm_b) / bpm_a * 100.0, 1)
        if compatibility and compatibility.tempo_ratio is not None:
            tempo_ratio = compatibility.tempo_ratio
            half_double_time = compatibility.half_double_time
        else:
            # Determine half/double from raw BPM ratio
            ratio = bpm_a / bpm_b
            if 0.45 <= ratio <= 0.55:
                half_double_time = True
                tempo_ratio = 0.5
            elif 1.85 <= ratio <= 2.15:
                half_double_time = True
                tempo_ratio = 2.0
            else:
                tempo_ratio = round(ratio, 4)

    if compatibility:
        if compatibility.tempo_ratio is not None:
            tempo_ratio = compatibility.tempo_ratio
        half_double_time = compatibility.half_double_time

    energy_a = outro.rms_energy if outro else None
    energy_b = intro.rms_energy if intro else None
    energy_diff = None
    energy_direction = None
    if energy_a is not None and energy_b is not None:
        energy_diff = round(energy_b - energy_a, 4)
        if abs(energy_diff) < 0.05:
            energy_direction = "same"
        elif energy_diff > 0:
            energy_direction = "up"
        else:
            energy_direction = "down"

    key_a = None
    key_b = None
    key_conf_a = None
    key_conf_b = None
    if compatibility:
        # Reconstruct segment keys from chroma if available
        pass
    if from_analysis:
        key_a = from_analysis.key_camelot
        key_conf_a = from_analysis.key_confidence
    if to_analysis:
        key_b = to_analysis.key_camelot
        key_conf_b = to_analysis.key_confidence

    harmonic_score = compatibility.harmonic_score if compatibility else None
    beat_alignment = compatibility.beat_alignment if compatibility else None
    spectral_score = compatibility.spectral_score if compatibility else None
    vocal_risk = compatibility.vocal_overlap_risk if compatibility else "unknown"
    bass_risk = compatibility.bass_clash_risk if compatibility else "unknown"
    loudness_delta = compatibility.loudness_delta_db if compatibility else None
    compat_score = compatibility.score if compatibility else 0.5

    # Phrase boundaries from segment boundaries
    boundaries_a: list[float] = []
    boundaries_b: list[float] = []
    if from_analysis:
        boundaries_a = [round(b, 3) for b in from_analysis.segment_boundaries_sec
                        if b > 0]
    if to_analysis:
        boundaries_b = [round(b, 3) for b in to_analysis.segment_boundaries_sec
                        if b > 0]

    # Drop confidence: high percussive + onset energy concentration in intro
    drop_conf = None
    if intro:
        perc = intro.percussive_activity or 0.0
        onset = intro.onset_strength or 0.0
        drop_conf = round(clamp(0.6 * perc + 0.4 * onset), 3)

    analysis_available = bool(from_analysis and to_analysis
                              and from_analysis.is_available and to_analysis.is_available)
    if not analysis_available:
        warnings.append("Real audio analysis unavailable for one or both tracks; "
                        "decision relies on catalog metadata only.")

    return PairContext(
        bpm_a=bpm_a, bpm_b=bpm_b, bpm_diff_bpm=bpm_diff_bpm,
        bpm_diff_percent=bpm_diff_percent, half_double_time=half_double_time,
        tempo_ratio=tempo_ratio,
        beat_confidence_a=from_analysis.beat_confidence if from_analysis else None,
        beat_confidence_b=to_analysis.beat_confidence if to_analysis else None,
        tempo_stability_a=from_analysis.tempo_stability if from_analysis else None,
        tempo_stability_b=to_analysis.tempo_stability if to_analysis else None,
        beat_alignment=beat_alignment,
        energy_a=energy_a, energy_b=energy_b, energy_diff=energy_diff,
        energy_direction=energy_direction,
        key_a=key_a, key_b=key_b, harmonic_score=harmonic_score,
        key_confidence_a=key_conf_a, key_confidence_b=key_conf_b,
        loudness_delta_db=loudness_delta, spectral_score=spectral_score,
        vocal_overlap_risk=vocal_risk, bass_clash_risk=bass_risk,
        phrase_boundaries_a=boundaries_a, phrase_boundaries_b=boundaries_b,
        drop_confidence_b=drop_conf,
        compatibility_score=compat_score, analysis_available=analysis_available,
        from_duration_sec=from_duration_sec, to_duration_sec=to_duration_sec,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Candidate generation + scoring
# ---------------------------------------------------------------------------


def _technique_tags(technique: str) -> set[str]:
    """Musical tags describing what each technique is good at."""
    tags: dict[str, set[str]] = {
        "beatmatched_crossfade": {"beatmatch", "tempo_align", "crossfade", "smooth"},
        "crossfade": {"crossfade", "smooth"},
        "eq_swap": {"crossfade", "eq", "band_swap"},
        "smooth_crossfade": {"crossfade", "smooth", "long_blend"},
        "bass_conscious_transition": {"crossfade", "eq", "bass_duck", "safe"},
        "filter_transition": {"filter", "sweep", "build"},
        "energy_matched_transition": {"crossfade", "gain_shaping", "energy_step"},
        "crossfade_eq": {"crossfade", "eq"},
        "short_crossfade": {"crossfade", "compact"},
        "fade_out_fade_in": {"sequential", "safe", "low_compatibility"},
        "echo_out": {"echo", "creative", "exit"},
        "drop_swap": {"drop", "creative", "build"},
        "loop_transition": {"loop", "creative", "extended"},
        "scratch_transition": {"scratch", "creative", "rhythmic"},
        "phrase_mix": {"phrase", "tempo_align", "structural"},
    }
    return tags.get(technique, set())


def _score_candidate(plan: TransitionPlan, ctx: PairContext) -> tuple[float, list[str]]:
    """Score one candidate plan (0..1) using BPM/Energy guidelines as context.

    Returns (score, rationale_strings).  This is purely heuristic reasoning;
    it is never written to the training database as a label.
    """
    rationale: list[str] = []
    score = 0.5  # neutral start
    tags = _technique_tags(plan.technique)
    bpm_diff_str = (
        f"{ctx.bpm_diff_bpm} BPM" if ctx.bpm_diff_bpm is not None else "unmeasured"
    )

    # --- BPM guidance (context, not rules) -------------------------------
    bpm_suit = ctx.bpm_suitability
    if "beatmatch" in tags and "tempo_align" in tags:
        bm = bpm_suit["beatmatch"]
        if bm >= 0.7:
            score += 0.20 * bm
            rationale.append(
                f"Beatmatching suits this pair ({bpm_diff_str}, "
                f"beat confidence {ctx.beat_confidence_a or 0:.2f}/{ctx.beat_confidence_b or 0:.2f})."
            )
        elif bm >= 0.4:
            score += 0.10 * bm
            rationale.append(
                f"Beatmatching is plausible but grids are imperfect "
                f"(alignment {ctx.beat_alignment or 0:.2f})."
            )
        else:
            rationale.append(
                f"Beatmatching is risky ({bpm_diff_str}, "
                f"low beat confidence); tempo nudge would be excessive."
            )
    if "gradual_tempo" in bpm_suit and ("crossfade" in tags or "tempo_align" in tags):
        gt = bpm_suit["gradual_tempo"]
        if gt >= 0.6:
            score += 0.12 * gt
            rationale.append(
                f"Gradual tempo adjustment fits the {bpm_diff_str} gap (3-6 BPM range)."
            )
    if "controlled_tempo" in bpm_suit and ("crossfade" in tags or "tempo_align" in tags):
        ct = bpm_suit["controlled_tempo"]
        if ct >= 0.6:
            score += 0.10 * ct
            rationale.append(
                f"Controlled tempo adjustment fits the {bpm_diff_str} gap (6-10 BPM range)."
            )
    if "phrase_mixing" in tags:
        pm = bpm_suit["phrase_mixing"]
        if pm >= 0.6 and ctx.half_double_time:
            score += 0.15 * pm
            rationale.append(
                "Half/double-time relationship detected; phrase mixing with "
                "tempo relationship is appropriate."
            )
        elif pm >= 0.6:
            score += 0.10 * pm
            rationale.append(
                f"Phrase mixing suits the {bpm_diff_str} gap (10-20 BPM range)."
            )

    # --- Energy guidance (context, not rules) ----------------------------
    en_suit = ctx.energy_suitability
    if "smooth" in tags:
        sm = en_suit["smooth"]
        if sm >= 0.7:
            score += 0.18 * sm
            rationale.append(
                f"Similar energy (diff {abs(ctx.energy_diff or 0):.2f}) supports "
                "a smooth, longer blend."
            )
    if "gradual" in tags:
        gr = en_suit["gradual"]
        if gr >= 0.6:
            score += 0.14 * gr
            rationale.append(
                f"Gradual energy {ctx.energy_direction or ''} transition fits "
                f"the {abs(ctx.energy_diff or 0):.2f} energy step."
            )
    if "filter" in tags and "sweep" in tags:
        ft = en_suit["filter"]
        if ft >= 0.6:
            score += 0.14 * ft
            rationale.append(
                f"Filter sweep shapes the {abs(ctx.energy_diff or 0):.2f} energy "
                "change smoothly."
            )
    if "build" in tags and ctx.energy_direction == "up" and (ctx.energy_diff or 0) > 0.2:
        score += 0.12
        rationale.append("Incoming energy is higher; a build-up transition fits.")
    if ctx.energy_direction == "down" and "sequential" in tags:
        score += 0.10
        rationale.append("Incoming energy is lower; a controlled reduction fits.")

    # --- Harmonic --------------------------------------------------------
    if ctx.harmonic_score is not None:
        if ctx.harmonic_score >= 0.85:
            score += 0.10
            rationale.append(f"Compatible Camelot keys ({ctx.key_a} -> {ctx.key_b}).")
        elif ctx.harmonic_score >= 0.65:
            score += 0.05
            rationale.append("Acceptable harmonic compatibility.")
        elif ctx.harmonic_score <= 0.30 and "crossfade" in tags:
            score -= 0.10
            rationale.append("Clashing keys; keep the transition short and simple.")
    else:
        rationale.append("Key data unavailable; harmonic mixing not forced.")

    # --- Risk factors ----------------------------------------------------
    if ctx.vocal_overlap_risk == "high":
        if "sequential" in tags or "safe" in tags:
            score += 0.10
            rationale.append("High vocal overlap risk favors a simpler, sequential transition.")
        else:
            score -= 0.10
            rationale.append("High vocal overlap risk; complex overlapping transitions may clash.")
    if ctx.bass_clash_risk == "high":
        if "bass_duck" in tags or "eq" in tags:
            score += 0.10
            rationale.append("High bass-clash risk; EQ-conscious transition with bass ducking planned.")
        else:
            score -= 0.05

    # --- Compatibility aggregate -----------------------------------------
    score += 0.15 * ctx.compatibility_score
    rationale.append(
        f"Measured outro-to-intro compatibility: {ctx.compatibility_score:.2f}."
    )

    # --- Confidence adjustments ------------------------------------------
    conf_penalty = 0.0
    if ctx.beat_confidence_a is not None and ctx.beat_confidence_a < 0.45:
        conf_penalty += 0.10
        rationale.append("Low beat confidence on Track A; avoid aggressive tempo changes.")
    if ctx.beat_confidence_b is not None and ctx.beat_confidence_b < 0.45:
        conf_penalty += 0.10
        rationale.append("Low beat confidence on Track B; avoid aggressive tempo changes.")
    if not ctx.analysis_available:
        conf_penalty += 0.15
        rationale.append("No real audio measurement; preferring a reliable simple transition.")
    score -= conf_penalty

    score = round(clamp(score, 0.0, 1.0), 4)
    return score, rationale


# ---------------------------------------------------------------------------
# Combination evaluation
# ---------------------------------------------------------------------------


def _combination_score(primary: str, secondary: str, ctx: PairContext) -> tuple[float, str]:
    """Score a two-technique combination.  Returns (score, description)."""
    combos: dict[tuple[str, str], tuple[float, str]] = {
        ("beatmatched_crossfade", "bass_conscious_transition"): (
            0.12, "beat-aligned crossfade with bass-conscious EQ"),
        ("smooth_crossfade", "filter_transition"): (
            0.10, "long equal-power crossfade with a filter sweep"),
        ("crossfade_eq", "filter_transition"): (
            0.08, "EQ-aware crossfade with gradual filtering"),
        ("short_crossfade", "filter_transition"): (
            0.06, "compact crossfade with a filter tail"),
    }
    key = (primary, secondary)
    if key in combos:
        return combos[key]
    # Generic combination bonus when risks are complementary
    bonus = 0.0
    desc = f"{primary} + {secondary}"
    if ctx.bass_clash_risk == "high" and secondary == "bass_conscious_transition":
        bonus += 0.08
    if (ctx.energy_diff or 0) > 0.2 and secondary == "gradual_filter_transition":
        bonus += 0.06
    return bonus, desc


# ---------------------------------------------------------------------------
# Adaptive decision engine
# ---------------------------------------------------------------------------


class AdaptiveDJDecisionEngine:
    """Selects a transition technique for one track pair by reasoning about
    the measured audio, using BPM/Energy guidelines as context rather than
    fixed mappings.  Integrates the trained ML model when it is reliable;
    otherwise falls back to explicit guideline-based reasoning."""

    def __init__(
        self,
        planner: TransitionPlanner,
        feedback_store,
        ml_engine: MixDecisionEngine | None = None,
        validator: TransitionPlanValidator | None = None,
    ) -> None:
        self.planner = planner
        self.feedback_store = feedback_store
        self.ml_engine = ml_engine
        self.validator = validator or TransitionPlanValidator()

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------
    def decide(
        self,
        from_song: SegmentFeatures | object,
        to_song: SegmentFeatures | object,
        from_analysis: AudioAnalysis | None,
        to_analysis: AudioAnalysis | None,
        compatibility: CompatibilityAnalysis | None,
        *,
        from_duration_sec: float | None = None,
        to_duration_sec: float | None = None,
        from_loudness_db: float | None = None,
        to_loudness_db: float | None = None,
    ) -> TransitionPlan:
        """Choose the most musically appropriate transition for this pair."""
        ctx = build_pair_context(
            from_analysis, to_analysis, compatibility,
            from_duration_sec, to_duration_sec,
        )

        # 1. Generate bounded candidate plans (one per technique).
        candidates = self.planner.candidates(
            from_song, to_song,
            compatibility=compatibility,
            from_duration_sec=from_duration_sec,
            to_duration_sec=to_duration_sec,
            from_loudness_db=from_loudness_db,
            to_loudness_db=to_loudness_db,
            can_render_audio=bool(from_analysis and to_analysis),
        )
        if not candidates:
            raise ValueError("No transition candidates available for this pair.")

        # 2. Validate candidates against rendering and musical constraints.
        candidates = self.validator.filter(
            candidates,
            from_duration_sec=from_duration_sec,
            to_duration_sec=to_duration_sec,
        )
        if not candidates:
            # Fall back to unvalidated candidates rather than failing hard.
            candidates = self.planner.candidates(
                from_song, to_song,
                compatibility=compatibility,
                from_duration_sec=from_duration_sec,
                to_duration_sec=to_duration_sec,
                from_loudness_db=from_loudness_db,
                to_loudness_db=to_loudness_db,
                can_render_audio=bool(from_analysis and to_analysis),
            )

        # 2. Score each candidate with guideline-based reasoning.
        scored: list[tuple[float, TransitionPlan, list[str]]] = []
        for plan in candidates:
            c_score, rationale = _score_candidate(plan, ctx)
            scored.append((c_score, plan, rationale))

        # 3. Evaluate technique combinations.
        best_primary = max(scored, key=lambda item: item[0])
        combo_bonus = 0.0
        combo_desc = ""
        for i in range(len(scored)):
            for j in range(i + 1, len(scored)):
                p_a = scored[i][1].technique
                p_b = scored[j][1].technique
                bonus, desc = _combination_score(p_a, p_b, ctx)
                if bonus > combo_bonus:
                    combo_bonus = bonus
                    combo_desc = desc
                    combo_pair = (scored[i], scored[j])

        # 4. Select: ML model if reliable, else guideline-based winner.
        use_ml = self._ml_usable()
        chosen_plan: TransitionPlan
        chosen_reason: str
        chosen_rationale: list[str] = []

        if use_ml and self.ml_engine is not None:
            # Let the ML model pick among candidates, then blend with
            # guideline reasoning so the ML does not override musical context.
            ml_chosen = self.ml_engine.select(
                [p for _, p, _ in scored], from_analysis, to_analysis, compatibility
            )
            ml_score = next((s for s, p, _ in scored if p.technique == ml_chosen.technique), 0.5)
            # Blend ML score (0..1 via predicted quality) with guideline score.
            pq = (ml_chosen.predicted_quality or 3.0) / 5.0
            blended = 0.5 * pq + 0.5 * ml_score
            guideline_best_score = best_primary[0] + combo_bonus
            if blended >= guideline_best_score - 0.05 and ml_chosen.predicted_quality is not None:
                chosen_plan = ml_chosen
                chosen_reason = (
                    f"Trained ML model selected '{ml_chosen.technique}' "
                    f"(predicted quality {ml_chosen.predicted_quality:.2f}/5), "
                    f"consistent with guideline reasoning ({blended:.2f})."
                )
                chosen_rationale = list(ml_chosen.reasons)
            else:
                chosen_plan = best_primary[1]
                chosen_reason = (
                    f"Guideline-based selection: '{best_primary[1].technique}' "
                    f"scored {best_primary[0]:.2f}; ML guidance "
                    f"({blended:.2f}) did not outweigh musical context."
                )
                chosen_rationale = list(best_primary[2])
        else:
            chosen_plan = best_primary[1]
            guideline_best_score = best_primary[0] + combo_bonus
            ml_status = self.ml_engine.status() if self.ml_engine else None
            valid = ml_status.dataset.valid_examples if ml_status else 0
            required = ml_status.dataset.min_examples_required if ml_status else 0
            chosen_reason = (
                f"Guideline-based adaptive selection: '{best_primary[1].technique}' "
                f"scored {guideline_best_score:.2f} for this pair "
                f"(BPM diff {ctx.bpm_diff_bpm} BPM, energy diff "
                f"{abs(ctx.energy_diff or 0):.2f}, "
                f"compatibility {ctx.compatibility_score:.2f}). "
                f"Rule-based fallback active ({valid}/{required} valid feedback examples)."
            )
            chosen_rationale = list(best_primary[2])

        # 5. If a combination meaningfully improves the result, annotate it.
        if combo_bonus > 0.05:
            chosen_reason += (
                f" Consider combining with {combo_desc} "
                f"(estimated improvement +{combo_bonus:.2f})."
            )

        # 6. Attach the pair context as explanation + confidence info.
        chosen_plan = self._attach_explanation(
            chosen_plan, ctx, chosen_reason, chosen_rationale,
            use_ml=use_ml, combo_bonus=combo_bonus, combo_desc=combo_desc,
        )
        return chosen_plan

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _ml_usable(self) -> bool:
        if self.ml_engine is None:
            return False
        status = self.ml_engine.status()
        return status.trained and not status.fallback_active

    # ------------------------------------------------------------------
    # Delegation to the underlying ML engine (keeps DJMixingService API
    # compatible while the adaptive engine owns the selection decision).
    # ------------------------------------------------------------------
    def status(self):
        """Return ML model status, delegating to the wrapped engine."""
        if self.ml_engine is None:
            from app.dj_ml import ModelStatus, DatasetStats
            empty = DatasetStats(
                transitions=0, feedback_count=0, valid_examples=0,
                invalid_examples=0, ready_for_training=False,
                min_examples_required=12,
            )
            return ModelStatus(
                trained=False, fallback_active=True, active_version=None,
                dataset=empty, feature_count=0, versions=[],
            )
        return self.ml_engine.status()

    def train(self) -> dict:
        """Train the underlying ML model on accumulated feedback."""
        if self.ml_engine is None:
            raise MixModelError("No ML engine available for training.")
        return self.ml_engine.train()

    def _attach_explanation(
        self,
        plan: TransitionPlan,
        ctx: PairContext,
        reason: str,
        rationale: list[str],
        *,
        use_ml: bool,
        combo_bonus: float,
        combo_desc: str,
    ) -> TransitionPlan:
        """Rewrite the plan's reasons with a full, human-readable explanation."""
        lines: list[str] = []
        lines.append(reason)

        # BPM narrative.
        if ctx.bpm_a is not None and ctx.bpm_b is not None:
            lines.append(
                f"Track A outro {ctx.bpm_a} BPM -> Track B intro {ctx.bpm_b} BPM "
                f"(diff {ctx.bpm_diff_bpm} BPM, {ctx.bpm_diff_percent}%). "
                + ("Half/double-time relationship detected. "
                   if ctx.half_double_time else "")
                + f"Beat-grid alignment: {ctx.beat_alignment if ctx.beat_alignment is not None else 'unavailable'}.")
        else:
            lines.append("BPM not reliably measured; tempo decisions are conservative.")

        # Energy narrative.
        if ctx.energy_a is not None and ctx.energy_b is not None:
            lines.append(
                f"Energy {ctx.energy_a:.2f} -> {ctx.energy_b:.2f} "
                f"({ctx.energy_direction}, diff {abs(ctx.energy_diff or 0):.2f})."
            )
        else:
            lines.append("Energy not reliably measured.")

        # Harmonic / key narrative.
        if ctx.harmonic_score is not None:
            lines.append(f"Camelot key compatibility: {ctx.harmonic_score:.2f} "
                         f"({ctx.key_a} -> {ctx.key_b}).")
        else:
            lines.append("Key/harmonic data unavailable or low confidence.")

        # Risk narrative.
        lines.append(
            f"Vocal-overlap risk: {ctx.vocal_overlap_risk}; "
            f"bass-clash risk: {ctx.bass_clash_risk}."
        )

        # Confidence / missing data.
        if not ctx.analysis_available:
            lines.append("LOW CONFIDENCE: no real audio measurement; using a simple, reliable transition.")
        if ctx.beat_confidence_a is not None and ctx.beat_confidence_a < 0.45:
            lines.append(f"Low beat confidence on Track A ({ctx.beat_confidence_a:.2f}); avoiding aggressive tempo changes.")
        if ctx.beat_confidence_b is not None and ctx.beat_confidence_b < 0.45:
            lines.append(f"Low beat confidence on Track B ({ctx.beat_confidence_b:.2f}); avoiding aggressive tempo changes.")

        # Guideline-specific narratives.
        if ctx.bpm_diff_bpm is not None:
            if ctx.bpm_diff_bpm <= 3:
                lines.append("BPM guideline: 0-3 BPM favors beatmatching + EQ swap.")
            elif ctx.bpm_diff_bpm <= 6:
                lines.append("BPM guideline: 3-6 BPM favors gradual tempo adjustment + beatmatching.")
            elif ctx.bpm_diff_bpm <= 10:
                lines.append("BPM guideline: 6-10 BPM favors controlled tempo adjustment or shorter transition.")
            elif ctx.bpm_diff_bpm <= 20:
                lines.append("BPM guideline: 10-20 BPM favors phrase mixing, drop swap, or filter transition.")
            else:
                lines.append("BPM guideline: >20 BPM favors a creative transition (echo out, filter, etc.).")

        if ctx.energy_diff is not None:
            d = abs(ctx.energy_diff)
            if d <= 0.10:
                lines.append("Energy guideline: 0-0.10 favors smooth EQ swap or crossfade.")
            elif d <= 0.20:
                lines.append("Energy guideline: 0.10-0.20 favors gradual energy build or reduction.")
            elif d <= 0.35:
                lines.append("Energy guideline: 0.20-0.35 favors filter transition or controlled build-up.")
            else:
                lines.append("Energy guideline: >0.35 favors drop swap, echo out, or creative transition.")

        all_reasons = list(rationale) + lines
        return TransitionPlan(
            **{**plan.to_dict(),
               "reasons": all_reasons,
               "decision_source": "ml_model" if use_ml else "rule_based_fallback",
               "model_version": plan.model_version,
               "predicted_quality": plan.predicted_quality,
               "model_confidence": plan.model_confidence,
               "beat_alignment": ctx.beat_alignment,
               "harmonic_score": ctx.harmonic_score,
               "spectral_score": ctx.spectral_score,
               "tempo_ratio": ctx.tempo_ratio,
               "half_double_time": ctx.half_double_time,
               }
        )
