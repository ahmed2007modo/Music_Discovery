"""Validation of transition plans before ML selection or rendering.

This is the fourth separated layer of the DJ mixing engine. It enforces physical
and musical bounds on candidate plans: window/overlap geometry, file duration
limits, safe tempo nudges, EQ/volume ranges and declared technique/curve names.
Invalid candidates are rejected rather than silently corrected.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.transition_planner import TECHNIQUES, TransitionPlan

MIN_OVERLAP_SEC = 2.0
MAX_OVERLAP_SEC = 20.0
MAX_TEMPO_DEVIATION = 0.06
MIN_WINDOW_MARGIN_SEC = 0.5
MAX_ABS_GAIN_DB = 12.0
VOLUME_CURVES = {
    "equal_power_in",
    "equal_power_out",
    "linear_in",
    "linear_out",
    "exponential_in",
    "exponential_out",
}
RISK_LEVELS = {"low", "medium", "high", "unknown"}


@dataclass(frozen=True)
class ValidationResult:
    valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class TransitionPlanValidator:
    """Check a candidate plan against rendering and musical constraints."""

    def validate(
        self,
        plan: TransitionPlan,
        *,
        from_duration_sec: float | None = None,
        to_duration_sec: float | None = None,
    ) -> ValidationResult:
        errors: list[str] = []
        warnings: list[str] = []

        if plan.technique not in TECHNIQUES:
            errors.append(f"Unknown technique {plan.technique!r}.")
        if not (MIN_OVERLAP_SEC <= plan.overlap_sec <= MAX_OVERLAP_SEC):
            errors.append(
                f"Overlap {plan.overlap_sec:.2f}s outside "
                f"[{MIN_OVERLAP_SEC}, {MAX_OVERLAP_SEC}]s."
            )
        if abs(plan.transition_duration_sec - plan.overlap_sec) > 0.02:
            errors.append("Transition duration and overlap disagree.")
        if plan.from_window_sec < plan.overlap_sec + MIN_WINDOW_MARGIN_SEC - 0.02:
            errors.append("Outgoing window is shorter than the overlap plus margin.")
        if plan.to_window_sec < plan.overlap_sec + MIN_WINDOW_MARGIN_SEC - 0.02:
            errors.append("Incoming window is shorter than the overlap plus margin.")
        if plan.transition_start_sec < -0.01:
            errors.append("Negative transition start time.")
        if from_duration_sec is not None and plan.transition_start_sec + plan.from_window_sec > from_duration_sec + 0.05:
            errors.append("Outgoing window exceeds the available audio duration.")
        if to_duration_sec is not None and plan.to_window_sec > to_duration_sec + 0.05:
            errors.append("Incoming window exceeds the available audio duration.")
        if not (1.0 - MAX_TEMPO_DEVIATION <= plan.tempo_factor <= 1.0 + MAX_TEMPO_DEVIATION):
            errors.append(f"Tempo factor {plan.tempo_factor:.4f} exceeds safe nudge bounds.")
        if plan.beatmatch and abs(plan.tempo_factor - 1.0) < 0.005:
            warnings.append("Beatmatch flagged without a measurable tempo nudge.")

        for name in ("key_score", "bpm_score", "energy_score", "compatibility_score",
                     "beat_alignment", "harmonic_score", "spectral_score"):
            value = getattr(plan, name)
            if value is not None and not (0.0 <= float(value) <= 1.0):
                errors.append(f"{name}={value} outside [0, 1].")
        if plan.vocal_overlap_risk not in RISK_LEVELS:
            errors.append(f"Unknown vocal risk {plan.vocal_overlap_risk!r}.")
        if plan.bass_clash_risk not in RISK_LEVELS:
            errors.append(f"Unknown bass clash risk {plan.bass_clash_risk!r}.")

        eq = plan.eq_plan
        for key in ("highpass_next_hz", "lowpass_prev_hz", "bass_crossover_hz"):
            value = eq.get(key)
            if value is None or not (20.0 <= float(value) <= 20000.0):
                errors.append(f"EQ {key} out of range.")
        if float(eq.get("highpass_next_hz", 0.0)) >= float(eq.get("lowpass_prev_hz", 0.0)):
            errors.append("EQ highpass frequency must be below outgoing lowpass frequency.")
        for key in ("duck_prev_bass_db", "duck_next_bass_db"):
            value = eq.get(key)
            if value is None or not (-12.0 <= float(value) <= 0.0):
                errors.append(f"EQ {key} out of range.")

        volume = plan.volume_automation
        if volume.get("from_curve") not in VOLUME_CURVES:
            errors.append(f"Unknown outgoing volume curve {volume.get('from_curve')!r}.")
        if volume.get("to_curve") not in VOLUME_CURVES:
            errors.append(f"Unknown incoming volume curve {volume.get('to_curve')!r}.")
        for key in ("from_gain_db", "to_gain_db"):
            value = volume.get(key)
            if value is None or abs(float(value)) > MAX_ABS_GAIN_DB:
                errors.append(f"Volume {key} out of range.")
        target_lufs = volume.get("target_lufs")
        if target_lufs is not None and not (-40.0 <= float(target_lufs) <= -5.0):
            errors.append("Target loudness out of range.")

        if plan.can_render_audio and not plan.render_notes:
            warnings.append("Render notes are empty for a renderable plan.")

        return ValidationResult(valid=not errors, errors=errors, warnings=warnings)

    def filter(
        self,
        plans: list[TransitionPlan],
        *,
        from_duration_sec: float | None = None,
        to_duration_sec: float | None = None,
    ) -> list[TransitionPlan]:
        """Return only candidates that pass validation."""
        return [
            plan
            for plan in plans
            if self.validate(
                plan,
                from_duration_sec=from_duration_sec,
                to_duration_sec=to_duration_sec,
            ).valid
        ]
