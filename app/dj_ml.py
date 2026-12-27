"""Feedback collection, dataset validation, and Scikit-learn mixing decisions.

The model learns only from real user feedback submitted after listening to a
rendered transition. Rule-based plans are candidate actions, never ground-truth
labels. Until enough valid feedback examples exist, the rule-based
``TransitionPlanner`` is used explicitly as a fallback.
"""

from __future__ import annotations

import json
import math
import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.audio_features import AudioAnalysis, CompatibilityAnalysis
from app.dj_features import build_feature_row, feature_names, vector_from_row
from app.transition_planner import TECHNIQUES, TransitionPlan


class MixModelError(ValueError):
    """Raised for invalid feedback or training requests."""


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@dataclass(frozen=True)
class DatasetStats:
    transitions: int
    feedback_count: int
    valid_examples: int
    invalid_examples: int
    ready_for_training: bool
    min_examples_required: int
    quality_mean: float | None = None
    would_use_rate: float | None = None
    technique_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "transitions": self.transitions,
            "feedback_count": self.feedback_count,
            "valid_examples": self.valid_examples,
            "invalid_examples": self.invalid_examples,
            "ready_for_training": self.ready_for_training,
            "min_examples_required": self.min_examples_required,
            "quality_mean": self.quality_mean,
            "would_use_rate": self.would_use_rate,
            "technique_counts": self.technique_counts,
        }


@dataclass(frozen=True)
class ModelStatus:
    trained: bool
    fallback_active: bool
    active_version: str | None
    dataset: DatasetStats
    metrics: dict[str, float] = field(default_factory=dict)
    model_type: str = "sklearn_random_forest"
    feature_count: int = 0
    trained_at: str | None = None
    versions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "trained": self.trained,
            "fallback_active": self.fallback_active,
            "active_version": self.active_version,
            "dataset": self.dataset.to_dict(),
            "metrics": dict(self.metrics),
            "model_type": self.model_type,
            "feature_count": self.feature_count,
            "trained_at": self.trained_at,
            "versions": list(self.versions),
        }


class MixFeedbackStore:
    """SQLite persistence for generated transitions and listening feedback."""

    def __init__(self, db_path: Path, min_examples: int = 12):
        self.db_path = db_path
        self.min_examples = int(min_examples)
        self._lock = threading.RLock()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(str(self.db_path), timeout=30.0)
        connection.row_factory = sqlite3.Row
        return connection

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS transitions (
                    transition_id TEXT PRIMARY KEY,
                    from_song_id TEXT NOT NULL,
                    to_song_id TEXT NOT NULL,
                    from_title TEXT NOT NULL,
                    to_title TEXT NOT NULL,
                    technique TEXT NOT NULL,
                    plan_json TEXT NOT NULL,
                    features_json TEXT NOT NULL,
                    analysis_source TEXT NOT NULL,
                    decision_source TEXT NOT NULL,
                    model_version TEXT,
                    render_path TEXT,
                    render_success INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS feedback (
                    feedback_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    transition_id TEXT NOT NULL UNIQUE
                        REFERENCES transitions(transition_id) ON DELETE CASCADE,
                    quality INTEGER NOT NULL CHECK (quality BETWEEN 1 AND 5),
                    smoothness INTEGER NOT NULL CHECK (smoothness BETWEEN 1 AND 5),
                    beat_alignment INTEGER NOT NULL CHECK (beat_alignment BETWEEN 1 AND 5),
                    energy_progression INTEGER NOT NULL CHECK (energy_progression BETWEEN 1 AND 5),
                    vocals_clash INTEGER NOT NULL CHECK (vocals_clash IN (0, 1)),
                    would_use INTEGER NOT NULL CHECK (would_use IN (0, 1)),
                    notes TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS models (
                    version TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    sample_count INTEGER NOT NULL,
                    validation_count INTEGER NOT NULL,
                    metrics_json TEXT NOT NULL,
                    feature_names_json TEXT NOT NULL,
                    active INTEGER NOT NULL DEFAULT 0
                );
                """
            )

    # ------------------------------------------------------------------
    # Transitions and feedback
    # ------------------------------------------------------------------
    def record_transition(
        self,
        *,
        transition_id: str,
        plan: TransitionPlan,
        features: dict[str, float],
        render_path: Path | None = None,
        render_success: bool = False,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO transitions (
                    transition_id, from_song_id, to_song_id, from_title, to_title,
                    technique, plan_json, features_json, analysis_source,
                    decision_source, model_version, render_path, render_success,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    transition_id,
                    plan.from_song_id,
                    plan.to_song_id,
                    plan.from_title,
                    plan.to_title,
                    plan.technique,
                    json.dumps(plan.to_dict()),
                    json.dumps(features),
                    plan.analysis_source,
                    plan.decision_source,
                    plan.model_version,
                    str(render_path) if render_path else None,
                    1 if render_success else 0,
                    _now(),
                ),
            )

    def get_transition(self, transition_id: str) -> dict | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM transitions WHERE transition_id = ?", (transition_id,)
            ).fetchone()
            return dict(row) if row else None

    def add_feedback(
        self,
        *,
        transition_id: str,
        quality: int,
        smoothness: int,
        beat_alignment: int,
        energy_progression: int,
        vocals_clash: bool,
        would_use: bool,
        notes: str = "",
    ) -> dict:
        with self._lock, self._connect() as conn:
            transition = conn.execute(
                "SELECT * FROM transitions WHERE transition_id = ?", (transition_id,)
            ).fetchone()
            if transition is None:
                raise MixModelError(f"Unknown transition {transition_id!r}")
            conn.execute(
                """
                INSERT OR REPLACE INTO feedback (
                    transition_id, quality, smoothness, beat_alignment,
                    energy_progression, vocals_clash, would_use, notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    transition_id,
                    int(quality),
                    int(smoothness),
                    int(beat_alignment),
                    int(energy_progression),
                    1 if vocals_clash else 0,
                    1 if would_use else 0,
                    notes.strip()[:1000],
                    _now(),
                ),
            )
            row = conn.execute(
                "SELECT * FROM feedback WHERE transition_id = ?", (transition_id,)
            ).fetchone()
            return dict(row)

    def get_feedback(self, transition_id: str) -> dict | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM feedback WHERE transition_id = ?", (transition_id,)
            ).fetchone()
            return dict(row) if row else None

    def remove_transitions_for_song(self, song_id: str) -> int:
        """Delete all transitions (and their feedback) that reference ``song_id``
        as either the source or target track. Returns the number of transitions
        removed.
        """
        with self._lock, self._connect() as conn:
            transition_rows = conn.execute(
                """
                SELECT transition_id FROM transitions
                WHERE from_song_id = ? OR to_song_id = ?
                """,
                (song_id, song_id),
            ).fetchall()
            transition_ids = [row["transition_id"] for row in transition_rows]
            for transition_id in transition_ids:
                conn.execute(
                    "DELETE FROM feedback WHERE transition_id = ?",
                    (transition_id,),
                )
            conn.execute(
                """
                DELETE FROM transitions
                WHERE from_song_id = ? OR to_song_id = ?
                """,
                (song_id, song_id),
            )
            return len(transition_ids)

    def training_rows(self) -> tuple[list[dict], int]:
        """Return validated labeled examples and the count of rejected rows."""
        expected = feature_names()
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT t.transition_id, t.technique, t.features_json, t.render_success,
                       f.quality, f.smoothness, f.beat_alignment, f.energy_progression,
                       f.vocals_clash, f.would_use
                FROM feedback f
                JOIN transitions t ON t.transition_id = f.transition_id
                ORDER BY f.created_at, f.feedback_id
                """
            ).fetchall()
        valid: list[dict] = []
        rejected = 0
        for row in rows:
            try:
                features = json.loads(row["features_json"])
            except (TypeError, json.JSONDecodeError):
                rejected += 1
                continue
            if not isinstance(features, dict):
                rejected += 1
                continue
            vector = vector_from_row(features, expected)
            # Require real audio analysis on both sides and fully finite values.
            if features.get("analysis_available") != 1.0:
                rejected += 1
                continue
            if not np.all(np.isfinite(vector)) or len(features) < len(expected):
                rejected += 1
                continue
            valid.append(
                {
                    "transition_id": row["transition_id"],
                    "technique": row["technique"],
                    "features": features,
                    "vector": vector,
                    "quality": int(row["quality"]),
                    "smoothness": int(row["smoothness"]),
                    "beat_alignment": int(row["beat_alignment"]),
                    "energy_progression": int(row["energy_progression"]),
                    "vocals_clash": int(row["vocals_clash"]),
                    "would_use": int(row["would_use"]),
                }
            )
        return valid, rejected

    def dataset_stats(self) -> DatasetStats:
        with self._lock, self._connect() as conn:
            t_count = conn.execute("SELECT COUNT(*) FROM transitions").fetchone()[0]
            f_count = conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
        valid, invalid = self.training_rows()
        qualities = [row["quality"] for row in valid]
        uses = [row["would_use"] for row in valid]
        techniques: dict[str, int] = {}
        for row in valid:
            techniques[row["technique"]] = techniques.get(row["technique"], 0) + 1
        return DatasetStats(
            transitions=int(t_count),
            feedback_count=int(f_count),
            valid_examples=len(valid),
            invalid_examples=invalid,
            ready_for_training=len(valid) >= self.min_examples,
            min_examples_required=self.min_examples,
            quality_mean=round(float(np.mean(qualities)), 3) if qualities else None,
            would_use_rate=round(float(np.mean(uses)), 3) if uses else None,
            technique_counts=techniques,
        )

    def export_csv(self) -> str:
        """Export validated training examples as CSV."""
        import csv
        import io

        valid, _ = self.training_rows()
        columns = (
            ["transition_id", "technique", "quality", "smoothness", "beat_alignment",
             "energy_progression", "vocals_clash", "would_use"]
            + feature_names()
        )
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=columns)
        writer.writeheader()
        for row in valid:
            line = {key: row[key] for key in columns[:8]}
            line.update(row["features"])
            writer.writerow(line)
        return buffer.getvalue()

    # ------------------------------------------------------------------
    # Models
    # ------------------------------------------------------------------
    def save_model(
        self,
        *,
        version: str,
        bundle: dict,
        sample_count: int,
        validation_count: int,
        metrics: dict[str, float],
        names: list[str],
        path: Path,
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, path)
        with self._lock, self._connect() as conn:
            conn.execute("UPDATE models SET active = 0")
            conn.execute(
                """
                INSERT OR REPLACE INTO models (
                    version, created_at, sample_count, validation_count,
                    metrics_json, feature_names_json, active
                ) VALUES (?, ?, ?, ?, ?, ?, 1)
                """,
                (
                    version,
                    _now(),
                    sample_count,
                    validation_count,
                    json.dumps(metrics),
                    json.dumps(names),
                ),
            )

    def active_model(self) -> tuple[str, dict, dict[str, float], list[str], str] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM models WHERE active = 1 ORDER BY created_at DESC LIMIT 1"
            ).fetchone()
        if row is None:
            return None
        path = self.models_dir / f"{row['version']}.joblib"
        if not path.is_file():
            return None
        try:
            bundle = joblib.load(path)
        except Exception:
            return None
        return (
            row["version"],
            bundle,
            json.loads(row["metrics_json"]),
            json.loads(row["feature_names_json"]),
            row["created_at"],
        )

    def list_versions(self) -> list[str]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT version FROM models ORDER BY created_at DESC"
            ).fetchall()
        return [row["version"] for row in rows]

    @property
    def models_dir(self) -> Path:
        return self.db_path.parent / "models"


class MixDecisionEngine:
    """Selects or falls back from a trained model to candidate transitions."""

    # A model is only used when it meets minimal validation quality.
    MAX_ALLOWED_QUALITY_MAE = 1.25
    MIN_VALIDATION_SAMPLES = 3

    def __init__(self, store: MixFeedbackStore):
        self.store = store
        self._active: tuple[str, dict, dict[str, float], list[str], str] | None = (
            store.active_model()
        )

    @property
    def active_version(self) -> str | None:
        return self._active[0] if self._active else None

    def status(self) -> ModelStatus:
        dataset = self.store.dataset_stats()
        if self._active is None:
            return ModelStatus(
                trained=False,
                fallback_active=True,
                active_version=None,
                dataset=dataset,
                feature_count=len(feature_names()),
                versions=self.store.list_versions(),
            )
        version, _, metrics, names, trained_at = self._active
        usable = self._model_is_usable(metrics, dataset)
        return ModelStatus(
            trained=True,
            fallback_active=not usable,
            active_version=version,
            dataset=dataset,
            metrics=metrics,
            feature_count=len(names),
            trained_at=trained_at,
            versions=self.store.list_versions(),
        )

    def _model_is_usable(self, metrics: dict[str, float], dataset: DatasetStats) -> bool:
        if dataset.valid_examples < self.store.min_examples:
            return False
        if metrics.get("validation_samples", 0) < self.MIN_VALIDATION_SAMPLES:
            return False
        mae = metrics.get("quality_mae")
        if mae is None or not math.isfinite(mae) or mae > self.MAX_ALLOWED_QUALITY_MAE:
            return False
        return True

    def train(self) -> dict:
        """Train and evaluate quality/would-use models on validated feedback."""
        rows, _ = self.store.training_rows()
        if len(rows) < self.store.min_examples:
            raise MixModelError(
                f"Need at least {self.store.min_examples} valid feedback examples "
                f"to train (found {len(rows)})."
            )
        names = feature_names()
        X = np.vstack([row["vector"] for row in rows]).astype(np.float32)
        y_quality = np.array([row["quality"] for row in rows], dtype=np.float32)
        y_use = np.array([row["would_use"] for row in rows], dtype=np.int32)

        stratify = y_use if np.min(np.bincount(y_use)) >= 2 and len(rows) >= 8 else None
        test_size = 0.25 if len(rows) >= 8 else 0.2
        try:
            X_train, X_val, q_train, q_val, u_train, u_val = train_test_split(
                X, y_quality, y_use,
                test_size=test_size,
                random_state=42,
                stratify=stratify,
            )
        except ValueError as exc:
            raise MixModelError(f"Could not build a train/validation split: {exc}") from exc

        quality_model = Pipeline(
            [
                ("scale", StandardScaler()),
                ("regressor", RandomForestRegressor(
                    n_estimators=60, max_depth=6, min_samples_leaf=1, random_state=42
                )),
            ]
        )
        use_model = Pipeline(
            [
                ("scale", StandardScaler()),
                ("classifier", RandomForestClassifier(
                    n_estimators=60, max_depth=5, min_samples_leaf=1, random_state=42
                )),
            ]
        )
        quality_model.fit(X_train, q_train)
        use_model.fit(X_train, u_train)

        q_pred = np.clip(quality_model.predict(X_val), 1.0, 5.0)
        u_pred = use_model.predict(X_val)
        u_proba = (
            use_model.predict_proba(X_val)[:, 1]
            if hasattr(use_model, "predict_proba") and len(use_model.classes_) == 2
            else u_pred.astype(float)
        )
        mae = float(mean_absolute_error(q_val, q_pred))
        rmse = float(math.sqrt(mean_squared_error(q_val, q_pred)))
        r2 = float(r2_score(q_val, q_pred)) if len(np.unique(q_val)) > 1 else 0.0
        # Balanced accuracy over the fixed {0, 1} label space, robust to a
        # validation split that contains only one class (scikit-learn 1.10
        # removed the ``labels`` argument from ``balanced_accuracy_score``).
        recalls = []
        for label in (0, 1):
            mask = u_val == label
            recalls.append(float(np.mean(u_pred[mask] == label)) if np.any(mask) else 0.0)
        balanced_accuracy = float(np.mean(recalls))
        metrics = {
            "quality_mae": round(mae, 4),
            "quality_rmse": round(rmse, 4),
            "quality_r2": round(r2, 4),
            "would_use_accuracy": round(float(accuracy_score(u_val, u_pred)), 4),
            "would_use_balanced_accuracy": round(balanced_accuracy, 4),
            "would_use_f1": round(float(f1_score(u_val, u_pred, zero_division=0)), 4),
            "train_samples": len(X_train),
            "validation_samples": len(X_val),
        }
        bundle = {
            "quality_model": quality_model,
            "would_use_model": use_model,
            "feature_names": names,
            "metrics": metrics,
        }
        version = f"dj-mix-v{len(self.store.list_versions()) + 1:02d}-{datetime.now(timezone.utc):%Y%m%d%H%M%S}"
        path = self.store.models_dir / f"{version}.joblib"
        self.store.save_model(
            version=version,
            bundle=bundle,
            sample_count=len(rows),
            validation_count=len(X_val),
            metrics=metrics,
            names=names,
            path=path,
        )
        self._active = self.store.active_model()
        return {
            "version": version,
            "used_by_default": self._model_is_usable(metrics, self.store.dataset_stats()),
            "metrics": metrics,
            "dataset": self.store.dataset_stats().to_dict(),
        }

    def select(
        self,
        candidates: list[TransitionPlan],
        from_analysis: AudioAnalysis | None,
        to_analysis: AudioAnalysis | None,
        compatibility: CompatibilityAnalysis | None,
    ) -> TransitionPlan:
        """Choose the best candidate using the active ML model, or fall back."""
        if not candidates:
            raise MixModelError("No transition candidates available.")
        status = self.status()
        if self._active is None or not status.trained or status.fallback_active:
            base = candidates[0]
            reason = (
                "Rule-based fallback active: "
                f"{status.dataset.valid_examples}/{status.dataset.min_examples_required} "
                "valid feedback examples available"
                + (
                    "; trained model did not meet validation thresholds"
                    if status.trained
                    else ""
                )
                + "."
            )
            return self._with_reason(base, reason)

        version, bundle, metrics, names, _ = self._active
        quality_model = bundle["quality_model"]
        use_model = bundle["would_use_model"]
        scored: list[tuple[float, float, TransitionPlan]] = []
        for candidate in candidates:
            row = build_feature_row(candidate, from_analysis, to_analysis, compatibility)
            X = vector_from_row(row, names).reshape(1, -1)
            predicted_quality = float(np.clip(quality_model.predict(X)[0], 1.0, 5.0))
            if hasattr(use_model, "predict_proba") and len(use_model.classes_) == 2:
                probability = float(use_model.predict_proba(X)[0, 1])
            else:
                probability = float(use_model.predict(X)[0])
            combined = 0.6 * (predicted_quality / 5.0) + 0.4 * probability
            scored.append((combined, predicted_quality, probability, candidate))

        scored.sort(key=lambda item: item[0], reverse=True)
        best_score, predicted_quality, probability, chosen = scored[0]
        return chosen.__class__(
            **{
                **chosen.to_dict(),
                "decision_source": "ml_model",
                "model_version": version,
                "predicted_quality": round(predicted_quality, 3),
                "model_confidence": round(probability, 3),
                "reasons": [
                    *chosen.reasons,
                    f"ML model {version} selected '{chosen.technique}' "
                    f"(predicted quality {predicted_quality:.2f}/5, "
                    f"would-use probability {probability:.2f}; "
                    f"validation quality MAE {metrics['quality_mae']:.2f}).",
                ],
            }
        )

    @staticmethod
    def _with_reason(plan: TransitionPlan, reason: str) -> TransitionPlan:
        return plan.__class__(**{**plan.to_dict(), "reasons": [*plan.reasons, reason]})
