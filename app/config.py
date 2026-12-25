"""Project-wide configuration.

All tunable scoring values live here so the recommendation logic does not
contain magic numbers. Everything can be overridden by constructing a
different ``Settings`` instance (useful in tests).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def _writable_data_dir() -> Path:
    """Directory for user-uploaded content.

    Bundled (PyInstaller) builds extract their data to a temporary directory,
    so uploads are persisted next to the executable instead. Source checkouts
    keep uploads in ``user_data/`` so the bundled synthetic dataset in
    ``data/`` stays read-only.
    """
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent / "user_data"
    return PROJECT_ROOT / "user_data"


USER_DATA_DIR = _writable_data_dir()
USER_LIBRARY_FILENAME = "user_library.json"
AUDIO_SUBDIR = "audio"
TRANSITIONS_SUBDIR = "transitions"
WEB_DIR = PROJECT_ROOT / "web"

VERSION = "0.3.0"
DATA_SOURCE = "public_domain_and_generated"
# All 200 bundled songs have deterministic original synthesized WAV audio
# generated on demand and measured with Librosa/SciPy/SoundFile.
AUDIO_ANALYSIS = "measured_synthesized_audio"
DJ_AUDIO_ANALYSIS = "librosa_real_audio"

# Base graph strength for the *semantic* path between two songs.
# A direct shared entity (2 graph edges) is strongest, a collaborator bridge
# (3 edges) is next, and a label roster path (4 edges) is weakest.
PATH_STRENGTHS: dict[str, float] = {
    "album": 0.60,
    "artist": 0.55,
    "producer": 0.50,
    "artist>artist": 0.40,
    "genre": 0.35,
    "artist>label>artist": 0.25,
    "artist>artist>artist": 0.15,
}

DEFAULT_WEIGHTS: dict[str, float] = {
    "graph": 0.25,
    "transition": 0.30,
    "musical_similarity": 0.30,
    "instrument": 0.15,
    "novelty": 0.00,
}

# Applied to the default weights before normalization. Preferences such as
# "higher BPM" do not change weights -- they contribute a separate
# preference score. Intent modes below change what the system prioritizes.
INTENT_ADJUSTMENTS: dict[str, dict[str, float]] = {
    "smooth_transition": {
        "graph": -0.05,
        "transition": +0.15,
        "musical_similarity": -0.07,
        "instrument": -0.03,
    },
    "discover_new": {
        "graph": -0.10,
        "transition": -0.05,
        "musical_similarity": -0.05,
        "instrument": 0.00,
        "novelty": +0.20,
    },
    "familiar": {
        "graph": +0.10,
        "transition": -0.05,
        "musical_similarity": -0.05,
    },
    "similar_vibe": {
        "graph": -0.05,
        "transition": -0.05,
        "musical_similarity": +0.10,
    },
}

# Every sub-comparison maps onto [0, 1] through a tolerance:
#   score = clip(1 - |a - b| / tolerance)
MIDDLE_WEIGHTS: dict[str, float] = {
    "tempo": 0.20,
    "energy": 0.25,
    "valence": 0.20,
    "danceability": 0.10,
    "acousticness": 0.10,
    "instrumentalness": 0.05,
    "key": 0.10,
}

MIDDLE_TOLERANCES: dict[str, float] = {
    "energy": 0.35,
    "valence": 0.40,
    "danceability": 0.35,
    "acousticness": 0.35,
    "instrumentalness": 0.30,
}

TRANSITION_WEIGHTS: dict[str, float] = {
    "tempo": 0.30,
    "energy": 0.25,
    "key": 0.20,
    "instruments": 0.15,
    "texture": 0.10,
}

INSTRUMENT_WEIGHTS: dict[str, float] = {
    "overall": 0.55,
    "local": 0.45,
}


@dataclass(frozen=True)
class Settings:
    """Runtime configuration for the whole application."""

    data_dir: Path = DATA_DIR
    songs_filename: str = "songs.json"
    catalog_filename: str = "catalog.json"
    recipes_filename: str = "audio_recipes.json"
    user_data_dir: Path = USER_DATA_DIR
    user_library_filename: str = USER_LIBRARY_FILENAME
    audio_subdir: str = AUDIO_SUBDIR
    transitions_subdir: str = TRANSITIONS_SUBDIR
    analysis_subdir: str = "analysis"
    mix_db_filename: str = "mix_engine.db"
    min_training_examples: int = 12
    max_audio_bytes: int = 40 * 1024 * 1024
    web_dir: Path = WEB_DIR
    serve_web: bool = True
    # Kept for Settings constructor compatibility; the DJ renderer no longer
    # invokes FFmpeg.
    ffmpeg_bin: str = ""
    ffprobe_bin: str = ""

    # Graph
    max_graph_hops: int = 4
    max_candidates: int = 60
    max_paths: int = 5000
    max_relation_strength: float = 0.60
    path_strengths: dict[str, float] = field(
        default_factory=lambda: dict(PATH_STRENGTHS)
    )

    # Ranking
    default_weights: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_WEIGHTS)
    )
    intent_adjustments: dict[str, dict[str, float]] = field(
        default_factory=lambda: {
            name: dict(values)
            for name, values in INTENT_ADJUSTMENTS.items()
        }
    )
    preference_blend: float = 0.30
    tempo_tolerance: float = 0.20
    energy_continuity_tolerance: float = 0.50
    preference_tempo_delta: float = 30.0
    preference_energy_delta: float = 0.25

    # Audio comparison
    middle_weights: dict[str, float] = field(
        default_factory=lambda: dict(MIDDLE_WEIGHTS)
    )
    middle_tolerances: dict[str, float] = field(
        default_factory=lambda: dict(MIDDLE_TOLERANCES)
    )
    transition_weights: dict[str, float] = field(
        default_factory=lambda: dict(TRANSITION_WEIGHTS)
    )
    instrument_weights: dict[str, float] = field(
        default_factory=lambda: dict(INSTRUMENT_WEIGHTS)
    )
    embedding_weight: float = 0.25

    @property
    def songs_path(self) -> Path:
        return self.data_dir / self.songs_filename

    @property
    def catalog_path(self) -> Path:
        return self.data_dir / self.catalog_filename

    @property
    def recipes_path(self) -> Path:
        return self.data_dir / self.recipes_filename

    @property
    def user_library_path(self) -> Path:
        return self.user_data_dir / self.user_library_filename

    @property
    def audio_dir(self) -> Path:
        return self.user_data_dir / self.audio_subdir

    @property
    def transitions_dir(self) -> Path:
        return self.user_data_dir / self.transitions_subdir

    @property
    def analysis_dir(self) -> Path:
        return self.user_data_dir / self.analysis_subdir

    @property
    def mix_db_path(self) -> Path:
        return self.user_data_dir / self.mix_db_filename


SETTINGS = Settings()
