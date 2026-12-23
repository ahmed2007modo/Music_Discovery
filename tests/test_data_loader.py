"""Tests for data loading and referential integrity."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from app.config import SETTINGS, Settings
from app.data_loader import DataValidationError, load_catalog


def test_sample_dataset_loads(catalog):
    assert catalog.song_count == 24
    assert len(catalog.artists) == 14
    assert len(catalog.genres) == 8
    assert all(song.song_id in catalog.songs for song in catalog.songs.values())


def test_seed_song_has_segments_and_key(catalog):
    song = catalog.song("s003")
    assert song.title == "Neon Rainfall"
    assert song.segments.intro.energy < song.segments.middle.energy
    assert song.segments.outro.energy > song.segments.middle.energy
    assert song.features.key is not None
    assert song.features.key.camelot == "11A"


def test_loader_rejects_unknown_reference(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    shutil.copy(SETTINGS.catalog_path, data_dir / "catalog.json")
    shutil.copy(SETTINGS.songs_path, data_dir / "songs.json")

    songs_path = data_dir / "songs.json"
    songs = json.loads(songs_path.read_text(encoding="utf-8"))
    songs[0]["artist_id"] = "missing-artist"
    songs_path.write_text(json.dumps(songs), encoding="utf-8")

    with pytest.raises(DataValidationError, match="unknown artist"):
        load_catalog(Settings(data_dir=data_dir))


def test_loader_rejects_duplicate_song_id(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    shutil.copy(SETTINGS.catalog_path, data_dir / "catalog.json")
    shutil.copy(SETTINGS.songs_path, data_dir / "songs.json")

    songs_path = data_dir / "songs.json"
    songs = json.loads(songs_path.read_text(encoding="utf-8"))
    songs[1]["song_id"] = songs[0]["song_id"]
    songs_path.write_text(json.dumps(songs), encoding="utf-8")

    with pytest.raises(DataValidationError, match="Duplicate song_id"):
        load_catalog(Settings(data_dir=data_dir))
