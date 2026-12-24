"""Coordination layer for the AI DJ mixing engine.

Connects real audio analysis, cached feature extraction, validated candidate
planning, the ML decision layer and the SoundFile/SciPy/Librosa renderer.
Recommendation ranking remains independent of this service.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

from app.audio_features import (
    AudioAnalysis,
    AudioAnalysisError,
    CompatibilityAnalysis,
    analyze_audio_file,
    analyze_compatibility,
    audio_fingerprint,
)
from app.config import SETTINGS, Settings
from app.dj_features import build_feature_row
from app.dj_ml import MixDecisionEngine, MixFeedbackStore, MixModelError
from app.models import Song
from app.transition_analyzer import TransitionAnalyzer
from app.transition_planner import TransitionPlanner, TransitionPlan
from app.transition_renderer import RenderResult, TransitionRenderer, TransitionRenderError
from app.transition_validator import TransitionPlanValidator


class AudioAnalysisCache:
    """Persist measured analyses keyed by song id and audio file fingerprint."""

    def __init__(self, directory: Path):
        self.directory = directory
        self._lock = threading.RLock()

    def _path(self, song_id: str) -> Path:
        safe = "".join(ch for ch in song_id if ch.isalnum() or ch in "-_")
        return self.directory / f"{safe}.json"

    def get(self, song_id: str, audio_path: Path | None) -> AudioAnalysis | None:
        if audio_path is None or not audio_path.is_file():
            return None
        fingerprint = audio_fingerprint(audio_path)
        with self._lock:
            path = self._path(song_id)
            if not path.is_file():
                return None
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                if raw.get("fingerprint") != fingerprint:
                    return None
                from app.audio_features import SegmentAnalysis

                raw.pop("is_available", None)
                raw["segments"] = {
                    name: SegmentAnalysis(**segment)
                    for name, segment in raw["segments"].items()
                }
                return AudioAnalysis(**raw)
            except (OSError, ValueError, TypeError, KeyError):
                return None

    def store(self, analysis: AudioAnalysis) -> None:
        with self._lock:
            self.directory.mkdir(parents=True, exist_ok=True)
            path = self._path(analysis.song_id)
            temporary = path.with_suffix(".json.tmp")
            temporary.write_text(
                json.dumps(analysis.to_dict(), indent=2) + "\n", encoding="utf-8"
            )
            temporary.replace(path)

    def clear(self, song_id: str) -> None:
        with self._lock:
            path = self._path(song_id)
            try:
                path.unlink()
            except OSError:
                pass


class DJMixingService:
    """End-to-end service for real audio analysis and AI-assisted mixing."""

    def __init__(self, settings: Settings = SETTINGS):
        self.settings = settings
        self.planner = TransitionPlanner(TransitionAnalyzer(settings))
        self.validator = TransitionPlanValidator()
        self.renderer = TransitionRenderer()
        self.analysis_cache = AudioAnalysisCache(settings.analysis_dir)
        self.feedback_store = MixFeedbackStore(
            settings.mix_db_path, min_examples=settings.min_training_examples
        )
        self.decision_engine = MixDecisionEngine(self.feedback_store)

    # ------------------------------------------------------------------
    # Layer 1: Real audio analysis
    # ------------------------------------------------------------------
    def analyze(
        self, song_id: str, audio_path: Path | None, *, force: bool = False
    ) -> AudioAnalysis | None:
        """Return cached or freshly measured analysis; ``None`` if no audio."""
        if audio_path is None or not audio_path.is_file():
            return None
        if not force:
            cached = self.analysis_cache.get(song_id, audio_path)
            if cached is not None:
                return cached
        analysis = analyze_audio_file(audio_path, song_id)
        self.analysis_cache.store(analysis)
        return analysis

    def get_analysis(self, song_id: str, audio_path: Path | None) -> AudioAnalysis | None:
        return self.analysis_cache.get(song_id, audio_path)

    def compatibility(
        self,
        from_id: str,
        from_path: Path | None,
        to_id: str,
        to_path: Path | None,
    ) -> CompatibilityAnalysis | None:
        if from_path is None or to_path is None:
            return None
        from_analysis = self.analyze(from_id, from_path)
        to_analysis = self.analyze(to_id, to_path)
        if from_analysis is None or to_analysis is None:
            return None
        return analyze_compatibility(from_analysis, to_analysis)

    # ------------------------------------------------------------------
    # Layers 2-4: Representation, ML decision, validated candidate plans
    # ------------------------------------------------------------------
    def plan(
        self,
        from_song: Song,
        to_song: Song,
        from_path: Path | None,
        to_path: Path | None,
    ) -> TransitionPlan:
        from_analysis = self.analyze(from_song.song_id, from_path) if from_path else None
        to_analysis = self.analyze(to_song.song_id, to_path) if to_path else None
        compatibility = None
        if from_analysis and to_analysis:
            compatibility = analyze_compatibility(from_analysis, to_analysis)

        candidates = self.planner.candidates(
            from_song,
            to_song,
            compatibility=compatibility,
            from_duration_sec=from_analysis.duration_sec if from_analysis else None,
            to_duration_sec=to_analysis.duration_sec if to_analysis else None,
            from_loudness_db=from_analysis.loudness_lufs if from_analysis else None,
            to_loudness_db=to_analysis.loudness_lufs if to_analysis else None,
            can_render_audio=bool(from_path and to_path),
        )
        valid_candidates = self.validator.filter(
            candidates,
            from_duration_sec=from_analysis.duration_sec if from_analysis else None,
            to_duration_sec=to_analysis.duration_sec if to_analysis else None,
        )
        return self.decision_engine.select(
            valid_candidates or candidates, from_analysis, to_analysis, compatibility
        )

    def features_for_plan(
        self,
        plan: TransitionPlan,
        from_path: Path | None,
        to_path: Path | None,
    ) -> dict[str, float]:
        from_analysis = self.get_analysis(plan.from_song_id, from_path)
        to_analysis = self.get_analysis(plan.to_song_id, to_path)
        compatibility = None
        if from_analysis and to_analysis:
            compatibility = analyze_compatibility(from_analysis, to_analysis)
        return build_feature_row(plan, from_analysis, to_analysis, compatibility)

    # ------------------------------------------------------------------
    # Layer 5: Rendering
    # ------------------------------------------------------------------
    def render(
        self,
        *,
        from_audio: Path,
        to_audio: Path,
        plan: TransitionPlan,
        output_path: Path,
    ) -> RenderResult:
        result = self.renderer.render(
            from_audio=from_audio, to_audio=to_audio, plan=plan, output_path=output_path
        )
        return self._with_render_notes(plan, result)

    @staticmethod
    def _with_render_notes(plan: TransitionPlan, result: RenderResult) -> RenderResult:
        notes = list(result.quality_notes)
        if result.tempo_stretch_used:
            notes.append("Pitch preserved with Librosa phase vocoder (no external time-stretch binary).")
        if result.applied_limiter:
            notes.append("Soft limiting applied; output peak kept below -1 dBFS.")
        else:
            notes.append("No clipping detected; peak below -1 dBFS without limiting.")
        return RenderResult(
            output_path=result.output_path,
            duration_sec=result.duration_sec,
            command=result.command,
            stdout=result.stdout,
            stderr=result.stderr,
            sample_rate=result.sample_rate,
            channels=result.channels,
            peak_dbfs=result.peak_dbfs,
            applied_limiter=result.applied_limiter,
            tempo_stretch_used=result.tempo_stretch_used,
            quality_notes=notes,
        )

    # ------------------------------------------------------------------
    # Layer 6: Feedback, dataset and training
    # ------------------------------------------------------------------
    def record_transition(
        self,
        transition_id: str,
        plan: TransitionPlan,
        from_path: Path | None,
        to_path: Path | None,
        output_path: Path | None = None,
        render_success: bool = False,
    ) -> None:
        features = self.features_for_plan(plan, from_path, to_path)
        self.feedback_store.record_transition(
            transition_id=transition_id,
            plan=plan,
            features=features,
            render_path=output_path,
            render_success=render_success,
        )

    def add_feedback(self, transition_id: str, payload) -> dict:
        return self.feedback_store.add_feedback(transition_id=transition_id, **payload)

    def status(self) -> dict:
        return self.decision_engine.status().to_dict()

    def dataset_stats(self) -> dict:
        return self.feedback_store.dataset_stats().to_dict()

    def export_csv(self) -> str:
        return self.feedback_store.export_csv()

    def train(self) -> dict:
        return self.decision_engine.train()


__all__ = [
    "AudioAnalysisCache",
    "DJMixingService",
    "AudioAnalysisError",
    "TransitionRenderError",
    "MixModelError",
]
