"""Configurable settings for transition planning/rendering."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TransitionSettings:
    default_overlap_sec: float = 8.0
    min_overlap_sec: float = 3.0
    max_overlap_sec: float = 14.0
    min_tempo_factor: float = 0.94
    max_tempo_factor: float = 1.06
    render_bitrate: str = "192k"
    target_lufs: float = -14.0

