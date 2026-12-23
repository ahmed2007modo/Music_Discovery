"""Pydantic request/response schemas for the FastAPI layer."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.models import (
    DiscoveryPreference,
    EnergyPreference,
    TempoPreference,
    TransitionPreference,
    VibePreference,
)

WEIGHT_NAMES = {"graph", "transition", "musical_similarity", "instrument", "novelty"}
CAMELOT_PATTERN = r"^(?:[1-9]|1[0-2])[AB]$"


class APIModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PreferencesIn(APIModel):
    tempo: TempoPreference = TempoPreference.ANY
    energy: EnergyPreference = EnergyPreference.ANY
    vibe: VibePreference = VibePreference.ANY
    transition: TransitionPreference = TransitionPreference.ANY
    discovery: DiscoveryPreference = DiscoveryPreference.ANY


class RecommendationRequest(APIModel):
    song_id: str = Field(min_length=1)
    limit: int = Field(default=5, ge=1, le=20)
    preferences: PreferencesIn = Field(default_factory=PreferencesIn)
    weights: dict[str, float] | None = None

    @field_validator("weights")
    @classmethod
    def _validate_weights(
        cls, value: dict[str, float] | None
    ) -> dict[str, float] | None:
        if value is None:
            return value
        unknown = set(value) - WEIGHT_NAMES
        if unknown:
            raise ValueError(f"Unknown weight names: {sorted(unknown)}")
        if any(weight < 0 for weight in value.values()):
            raise ValueError("Weights must be non-negative")
        if sum(value.values()) <= 0:
            raise ValueError("At least one weight must be positive")
        return value


class SongCreateRequest(APIModel):
    """Metadata for a user-uploaded song.

    Only the fields that create graph edges are required: singer and at least
    one genre. Audio numbers are optional and are stored as provided (or as
    neutral defaults). No audio is decoded or analyzed.
    """

    title: str = Field(min_length=1, max_length=200)
    singer: str = Field(min_length=1, max_length=120)
    genres: list[str] = Field(min_length=1)
    collaborations: list[str] = Field(default_factory=list)
    production_team: list[str] = Field(default_factory=list)
    album: str | None = Field(default=None, max_length=200)
    duration_sec: int = Field(default=210, gt=0, le=3600)
    bpm: float = Field(default=110.0, gt=0, le=400)
    energy: float = Field(default=0.5, ge=0, le=1)
    danceability: float = Field(default=0.5, ge=0, le=1)
    valence: float = Field(default=0.5, ge=0, le=1)
    acousticness: float = Field(default=0.2, ge=0, le=1)
    instrumentalness: float = Field(default=0.05, ge=0, le=1)
    key: str | None = Field(default=None, pattern=CAMELOT_PATTERN)
    instruments: list[str] = Field(default_factory=list)
    playlist_id: str | None = Field(default=None, min_length=1)

    @field_validator("title", "singer")
    @classmethod
    def _strip_required(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must not be blank")
        return cleaned

    @field_validator("album")
    @classmethod
    def _strip_optional(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @field_validator("key", mode="before")
    @classmethod
    def _normalize_key(cls, value: object) -> object:
        if value is None:
            return None
        if isinstance(value, str):
            cleaned = value.strip().upper()
            return cleaned or None
        return value

    @field_validator("genres", "collaborations", "production_team", "instruments")
    @classmethod
    def _clean_list(cls, value: list[str], info) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in value:
            name = item.strip()
            if not name:
                continue
            key = name.casefold()
            if key in seen:
                continue
            seen.add(key)
            cleaned.append(name)
        if info.field_name == "genres" and not cleaned:
            raise ValueError("at least one non-empty genre is required")
        return cleaned


class PlaylistCreateRequest(APIModel):
    name: str = Field(min_length=1, max_length=100)

    @field_validator("name")
    @classmethod
    def _strip_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must not be blank")
        return cleaned


class PlaylistAddSongRequest(APIModel):
    song_id: str = Field(min_length=1)


class TransitionRequest(APIModel):
    from_song_id: str = Field(min_length=1)
    to_song_id: str = Field(min_length=1)
    render: bool = True


class KeyOut(APIModel):
    tonic: str
    mode: str
    camelot: str


class SegmentOut(APIModel):
    bpm: float
    energy: float
    danceability: float
    valence: float
    acousticness: float
    instrumentalness: float
    key: KeyOut | None
    instruments: list[str]
    embedding_available: bool


class SegmentsOut(APIModel):
    intro: SegmentOut
    middle: SegmentOut
    outro: SegmentOut


class SongSummaryOut(APIModel):
    song_id: str
    title: str
    artist: str
    album: str
    genres: list[str]
    bpm: float
    energy: float
    key: KeyOut | None
    source: str
    has_audio: bool = False
    audio_url: str | None = None


class SongDetailOut(SongSummaryOut):
    artist_id: str
    album_id: str
    label: str
    producers: list[str]
    duration_sec: int
    danceability: float
    valence: float
    acousticness: float
    instrumentalness: float
    instruments: list[str]
    segments: SegmentsOut


class ExplanationFactorOut(APIModel):
    name: str
    score: float
    detail: str


class ExplanationOut(APIModel):
    summary: str
    factors: list[ExplanationFactorOut]
    caveats: list[str]


class RecommendationOut(APIModel):
    rank: int
    song_id: str
    title: str
    artist: str
    album: str
    final_score: float
    graph_score: float
    transition_score: float
    musical_similarity_score: float
    instrument_score: float
    novelty_score: float
    preference_score: float | None
    explanation: ExplanationOut
    has_audio: bool = False
    audio_url: str | None = None


class MetaOut(APIModel):
    data_source: str
    audio_analysis: str
    embeddings: str
    candidate_count: int
    intent_profile: str
    scoring_version: str


class RecommendationResponse(APIModel):
    seed: SongSummaryOut
    preferences: PreferencesIn
    weights_used: dict[str, float]
    recommendations: list[RecommendationOut]
    meta: MetaOut


class PlaylistOut(APIModel):
    playlist_id: str
    name: str
    song_ids: list[str]
    songs: list[SongSummaryOut]
    created_at: str


class TransitionPlanOut(APIModel):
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
    reasons: list[str]
    warnings: list[str]
    compatibility_score: float
    can_render_audio: bool
    rendered: bool = False
    audio_url: str | None = None
    transition_id: str | None = None


class HealthOut(APIModel):
    status: str
    songs: int
    user_songs: int = 0
    graph_nodes: int
    graph_edges: int
    data_source: str
    audio_analysis: str
