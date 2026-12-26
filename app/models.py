"""Domain models shared by the loader, graph, analyzers and API layer.

The models are intentionally strict: invalid sample data should fail at
startup rather than produce quietly wrong recommendations.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# Camelot wheel -> (tonic, mode). Used both to validate keys and to keep the
# human-readable key name consistent with the harmonic-mixing code.
CAMELOT_TO_KEY: dict[str, tuple[str, str]] = {
    "1A": ("Ab", "minor"),
    "1B": ("B", "major"),
    "2A": ("Eb", "minor"),
    "2B": ("F#", "major"),
    "3A": ("Bb", "minor"),
    "3B": ("Db", "major"),
    "4A": ("F", "minor"),
    "4B": ("Ab", "major"),
    "5A": ("C", "minor"),
    "5B": ("Eb", "major"),
    "6A": ("G", "minor"),
    "6B": ("Bb", "major"),
    "7A": ("D", "minor"),
    "7B": ("F", "major"),
    "8A": ("A", "minor"),
    "8B": ("C", "major"),
    "9A": ("E", "minor"),
    "9B": ("G", "major"),
    "10A": ("B", "minor"),
    "10B": ("D", "major"),
    "11A": ("F#", "minor"),
    "11B": ("A", "major"),
    "12A": ("C#", "minor"),
    "12B": ("E", "major"),
}


class StrictModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class TempoPreference(str, Enum):
    ANY = "any"
    HIGHER = "higher"
    LOWER = "lower"
    SIMILAR = "similar"


class EnergyPreference(str, Enum):
    ANY = "any"
    MORE = "more"
    LESS = "less"
    SIMILAR = "similar"


class VibePreference(str, Enum):
    ANY = "any"
    SIMILAR = "similar"
    DIFFERENT = "different"


class TransitionPreference(str, Enum):
    ANY = "any"
    SMOOTH = "smooth"


class DiscoveryPreference(str, Enum):
    ANY = "any"
    NEW = "new"
    FAMILIAR = "familiar"


class MusicalKey(StrictModel):
    tonic: str = Field(min_length=1, max_length=3)
    mode: str = Field(pattern=r"^(major|minor)$")
    camelot: str = Field(pattern=r"^(?:[1-9]|1[0-2])[AB]$")

    @model_validator(mode="after")
    def _check_consistency(self) -> "MusicalKey":
        expected = CAMELOT_TO_KEY.get(self.camelot)
        if expected is None:
            raise ValueError(f"Unknown Camelot code {self.camelot!r}")
        if (self.tonic, self.mode) != expected:
            raise ValueError(
                f"{self.camelot} should be {expected[0]} {expected[1]}, "
                f"got {self.tonic} {self.mode}"
            )
        return self


class SongFeatures(StrictModel):
    bpm: float = Field(gt=0, le=400)
    energy: float = Field(ge=0, le=1)
    danceability: float = Field(ge=0, le=1)
    valence: float = Field(ge=0, le=1)
    acousticness: float = Field(ge=0, le=1)
    instrumentalness: float = Field(ge=0, le=1)
    key: MusicalKey | None = None
    instruments: list[str] = Field(default_factory=list)
    embedding: list[float] | None = None

    @field_validator("instruments")
    @classmethod
    def _deduplicate_instruments(cls, value: list[str]) -> list[str]:
        return list(dict.fromkeys(value))


class SegmentFeatures(SongFeatures):
    """Audio characteristics for one conceptual section of a song."""


class Segments(StrictModel):
    intro: SegmentFeatures
    middle: SegmentFeatures
    outro: SegmentFeatures


class Song(StrictModel):
    song_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    artist_id: str = Field(min_length=1)
    album_id: str = Field(min_length=1)
    genre_ids: list[str] = Field(min_length=1)
    producer_ids: list[str] = Field(min_length=1)
    label_id: str = Field(min_length=1)
    duration_sec: int = Field(gt=0)
    features: SongFeatures
    segments: Segments
    source: Literal["generated", "public_domain", "synthetic", "user"] = "generated"
    license: str | None = None
    audio_url: str | None = None

    @field_validator("genre_ids", "producer_ids")
    @classmethod
    def _deduplicate_ids(cls, value: list[str]) -> list[str]:
        return list(dict.fromkeys(value))


class Artist(StrictModel):
    artist_id: str
    name: str = Field(min_length=1)
    label_id: str
    collaborator_ids: list[str] = Field(default_factory=list)


class Album(StrictModel):
    album_id: str
    title: str = Field(min_length=1)
    artist_id: str
    year: int | None = Field(default=None, ge=1900, le=2100)


class Genre(StrictModel):
    genre_id: str
    name: str = Field(min_length=1)


class Producer(StrictModel):
    producer_id: str
    name: str = Field(min_length=1)


class Label(StrictModel):
    label_id: str
    name: str = Field(min_length=1)


class MusicCatalog(StrictModel):
    songs: dict[str, Song]
    artists: dict[str, Artist]
    albums: dict[str, Album]
    genres: dict[str, Genre]
    producers: dict[str, Producer]
    labels: dict[str, Label]

    @property
    def song_count(self) -> int:
        return len(self.songs)

    def song(self, song_id: str) -> Song:
        return self.songs[song_id]

    def artist_name(self, artist_id: str) -> str:
        return self.artists[artist_id].name

    def album_title(self, album_id: str) -> str:
        return self.albums[album_id].title

    def genre_names(self, genre_ids: list[str]) -> list[str]:
        return [self.genres[genre_id].name for genre_id in genre_ids]

    def producer_names(self, producer_ids: list[str]) -> list[str]:
        return [self.producers[producer_id].name for producer_id in producer_ids]

    def label_name(self, label_id: str) -> str:
        return self.labels[label_id].name
