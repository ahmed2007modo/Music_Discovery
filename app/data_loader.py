"""Load and validate the synthetic sample dataset.

The loader is the only component that reads files. It performs referential
integrity checks so malformed data fails at startup, not mid-request.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import ValidationError

from app.config import SETTINGS, Settings
from app.models import (
    Album,
    Artist,
    Genre,
    Label,
    MusicCatalog,
    Producer,
    Song,
)


class DataValidationError(ValueError):
    """Raised when the sample dataset is inconsistent."""


def _read_json(path: Path) -> object:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError as exc:
        raise DataValidationError(f"Dataset file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise DataValidationError(f"Invalid JSON in {path}: {exc}") from exc


def _build_entities(
    name: str,
    raw: object,
    model: type,
    id_field: str,
) -> dict:
    if not isinstance(raw, dict):
        raise DataValidationError(f"catalog.{name} must be an object keyed by ID")
    result = {}
    for entity_id, payload in raw.items():
        if not isinstance(payload, dict):
            raise DataValidationError(f"catalog.{name}.{entity_id} must be an object")
        try:
            result[entity_id] = model.model_validate(
                {**payload, id_field: entity_id}
            )
        except ValidationError as exc:
            raise DataValidationError(
                f"Invalid {name[:-1]} {entity_id!r}: {exc}"
            ) from exc
    return result


def _validate_catalog(catalog: MusicCatalog) -> None:
    # Minimum song count removed: the catalog can start empty.
    # Songs are added manually via the DJ Set upload endpoint.
    pass

    for artist in catalog.artists.values():
        if artist.label_id not in catalog.labels:
            raise DataValidationError(
                f"Artist {artist.artist_id} references unknown label "
                f"{artist.label_id}"
            )
        for collaborator_id in artist.collaborator_ids:
            if collaborator_id == artist.artist_id:
                raise DataValidationError(
                    f"Artist {artist.artist_id} cannot collaborate with itself"
                )
            if collaborator_id not in catalog.artists:
                raise DataValidationError(
                    f"Artist {artist.artist_id} references unknown collaborator "
                    f"{collaborator_id}"
                )

    for album in catalog.albums.values():
        if album.artist_id not in catalog.artists:
            raise DataValidationError(
                f"Album {album.album_id} references unknown artist "
                f"{album.artist_id}"
            )

    for song in catalog.songs.values():
        if song.artist_id not in catalog.artists:
            raise DataValidationError(
                f"Song {song.song_id} references unknown artist {song.artist_id}"
            )
        if song.album_id not in catalog.albums:
            raise DataValidationError(
                f"Song {song.song_id} references unknown album {song.album_id}"
            )
        if song.label_id not in catalog.labels:
            raise DataValidationError(
                f"Song {song.song_id} references unknown label {song.label_id}"
            )
        for genre_id in song.genre_ids:
            if genre_id not in catalog.genres:
                raise DataValidationError(
                    f"Song {song.song_id} references unknown genre {genre_id}"
                )
        for producer_id in song.producer_ids:
            if producer_id not in catalog.producers:
                raise DataValidationError(
                    f"Song {song.song_id} references unknown producer "
                    f"{producer_id}"
                )

        # For user-sourced (Spotify-imported) songs, skip strict
        # artist-album/label matching: a track can appear on an album by
        # a different artist (collaborations, compilations, soundtracks).
        if song.source != "user":
            artist = catalog.artists[song.artist_id]
            album = catalog.albums[song.album_id]
            if album.artist_id != song.artist_id:
                raise DataValidationError(
                    f"Song {song.song_id} is by {song.artist_id} but its "
                    f"album belongs to {album.artist_id}"
                )
            if song.label_id != artist.label_id:
                raise DataValidationError(
                    f"Song {song.song_id} label {song.label_id} does not "
                    f"match artist label {artist.label_id}"
                )


def validate_catalog(catalog: MusicCatalog) -> None:
    """Public entry point for validating a merged catalog."""
    _validate_catalog(catalog)


def load_catalog(settings: Settings = SETTINGS) -> MusicCatalog:
    catalog_raw = _read_json(settings.catalog_path)
    songs_raw = _read_json(settings.songs_path)

    if not isinstance(catalog_raw, dict):
        raise DataValidationError("catalog.json must contain an object")
    if not isinstance(songs_raw, list):
        raise DataValidationError("songs.json must contain a list of songs")

    genres = _build_entities(
        "genres", catalog_raw.get("genres"), Genre, "genre_id"
    )
    producers = _build_entities(
        "producers", catalog_raw.get("producers"), Producer, "producer_id"
    )
    labels = _build_entities(
        "labels", catalog_raw.get("labels"), Label, "label_id"
    )
    artists = _build_entities(
        "artists", catalog_raw.get("artists"), Artist, "artist_id"
    )
    albums = _build_entities(
        "albums", catalog_raw.get("albums"), Album, "album_id"
    )

    songs = {}
    for index, payload in enumerate(songs_raw):
        if not isinstance(payload, dict):
            raise DataValidationError(f"songs[{index}] must be an object")
        song_id = payload.get("song_id", f"index-{index}")
        if song_id in songs:
            raise DataValidationError(f"Duplicate song_id {song_id!r}")
        try:
            songs[song_id] = Song.model_validate(payload)
        except ValidationError as exc:
            raise DataValidationError(f"Invalid song {song_id!r}: {exc}") from exc

    catalog = MusicCatalog(
        songs=songs,
        artists=artists,
        albums=albums,
        genres=genres,
        producers=producers,
        labels=labels,
    )
    _validate_catalog(catalog)
    return catalog
