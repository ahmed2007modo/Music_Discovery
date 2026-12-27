"""Mutable runtime library: catalog + uploaded songs + playlists.

The bundled 200-song catalog (100 original compositions and 100 public-domain
classics) is read-only. Every catalog song has a deterministic original audio
recipe in ``data/audio_recipes.json``; the WAV file is generated on first
request into ``user_data/audio`` and cached there. Songs uploaded through the
API are persisted to ``user_library.json`` next to the app (or next to the
executable in a frozen build) and merged into the in-memory catalog.

Recommendation scoring uses catalog features measured from those synthesized
waveforms, or user-provided/neutral metadata for uploads. The DJ mixing engine
(``app/dj_service.py``) measures real audio on demand from every available file.
"""

from __future__ import annotations

import json
import shutil
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from app.audio_analyzer import AudioAnalyzer
from app.audio_features import AudioAnalysis, AudioAnalysisError, CompatibilityAnalysis
from app.catalog_audio import ensure_catalog_audio, load_recipes
from app.config import SETTINGS, Settings
from app.data_loader import DataValidationError, load_catalog, validate_catalog
from app.dj_ml import MixModelError
from app.dj_service import DJMixingService
from app.graph_engine import GraphEngine
from app.metrics import clamp
from app.models import (
    CAMELOT_TO_KEY,
    Album,
    Artist,
    Genre,
    Label,
    MusicCatalog,
    MusicalKey,
    Producer,
    SegmentFeatures,
    Segments,
    Song,
    SongFeatures,
)
from app.recommendation_engine import RecommendationEngine
from app.schemas import SongCreateRequest
from app.transition_analyzer import TransitionAnalyzer
from app.transition_planner import TransitionPlanner, TransitionPlan
from app.transition_renderer import RenderResult, TransitionRenderer, TransitionRenderError


class LibraryError(ValueError):
    """Raised when a library mutation cannot be completed."""


class NotFoundError(LookupError):
    """Raised when a requested song or playlist does not exist."""


@dataclass
class PlaylistRecord:
    playlist_id: str
    name: str
    song_ids: list[str] = field(default_factory=list)
    created_at: str = ""


# User-created entities use a dedicated ID prefix so they can be persisted
# without duplicating the read-only bundled catalog.
ENTITY_PREFIXES: dict[str, str] = {
    "artists": "auser_",
    "albums": "aluser_",
    "genres": "guser_",
    "producers": "puser_",
    "labels": "luser_",
}
USER_LABEL_ID = "luser_main"
USER_LABEL_NAME = "User Uploads"
DEFAULT_PRODUCER_NAME = "Self-produced"

# Audio is stored byte-for-byte for playback; these extensions are just what we
# accept. Nothing decodes or analyzes the contents.
AUDIO_EXTENSIONS: set[str] = {
    ".mp3",
    ".wav",
    ".m4a",
    ".aac",
    ".ogg",
    ".oga",
    ".opus",
    ".flac",
    ".webm",
}
AUDIO_TYPE_HINT = "mp3, wav, m4a, aac, ogg, opus, flac or webm"

# Browsers are picky about media types; these are the canonical values rather
# than whatever the platform's mimetypes table happens to return.
AUDIO_MEDIA_TYPES: dict[str, str] = {
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".ogg": "audio/ogg",
    ".oga": "audio/ogg",
    ".opus": "audio/ogg",
    ".flac": "audio/flac",
    ".webm": "audio/webm",
}

ENTITY_SPECS = (
    ("artists", Artist, "artist_id"),
    ("albums", Album, "album_id"),
    ("genres", Genre, "genre_id"),
    ("producers", Producer, "producer_id"),
    ("labels", Label, "label_id"),
)


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class MusicLibrary:
    """Owns the catalog, graph and recommendation engine.

    Mutating methods rebuild the graph and engine so new songs immediately
    participate in recommendations. A re-entrant lock keeps concurrent API
    requests from interleaving writes.
    """

    def __init__(self, settings: Settings = SETTINGS):
        self.settings = settings
        self._lock = threading.RLock()
        self.counters: dict[str, int] = {}
        self.playlists: dict[str, PlaylistRecord] = {}
        self.catalog: MusicCatalog = load_catalog(settings)
        self._load_user_data()
        self._audio_files: dict[str, Path] = self._scan_audio_files()
        self._catalog_recipes = load_recipes(settings)
        self._suppressed_catalog_audio: set[str] = set()
        self.graph = GraphEngine(self.catalog, settings)
        self.transition_analyzer = TransitionAnalyzer(settings)
        self.transition_planner = TransitionPlanner(self.transition_analyzer)
        self.dj = DJMixingService(settings)
        self.transition_renderer = self.dj.renderer
        self.engine = RecommendationEngine(
            catalog=self.catalog,
            graph=self.graph,
            audio=AudioAnalyzer(settings),
            transition=self.transition_analyzer,
            settings=settings,
        )

    # ------------------------------------------------------------------
    # Loading and persistence
    # ------------------------------------------------------------------
    def _read_user_file(self) -> dict:
        path = self.settings.user_library_path
        if not path.exists():
            return {}
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise DataValidationError(
                f"Invalid JSON in user library {path}: {exc}"
            ) from exc
        if not isinstance(raw, dict):
            raise DataValidationError(
                f"User library {path} must contain a JSON object"
            )
        return raw

    def _load_user_data(self) -> None:
        raw = self._read_user_file()
        if not raw:
            return

        counters = raw.get("counters", {})
        if isinstance(counters, dict):
            self.counters = {
                str(key): int(value)
                for key, value in counters.items()
                if isinstance(value, (int, float))
            }

        merged = {
            "songs": dict(self.catalog.songs),
            "artists": dict(self.catalog.artists),
            "albums": dict(self.catalog.albums),
            "genres": dict(self.catalog.genres),
            "producers": dict(self.catalog.producers),
            "labels": dict(self.catalog.labels),
        }

        for kind, model, id_field in ENTITY_SPECS:
            payload = raw.get(kind, {})
            if not isinstance(payload, dict):
                raise DataValidationError(f"user_library.{kind} must be an object")
            for entity_id, record in payload.items():
                if not isinstance(record, dict):
                    raise DataValidationError(
                        f"user_library.{kind}.{entity_id} must be an object"
                    )
                merged[kind][entity_id] = model.model_validate(
                    {**record, id_field: entity_id}
                )

        songs = raw.get("songs", [])
        if not isinstance(songs, list):
            raise DataValidationError("user_library.songs must be a list")
        for record in songs:
            song = Song.model_validate(record)
            if song.song_id in merged["songs"]:
                raise DataValidationError(
                    f"Duplicate song_id {song.song_id!r} in user library"
                )
            merged["songs"][song.song_id] = song

        catalog = MusicCatalog(**merged)
        validate_catalog(catalog)
        self.catalog = catalog

        for record in raw.get("playlists", []) or []:
            playlist = PlaylistRecord(
                playlist_id=record["playlist_id"],
                name=record["name"],
                song_ids=list(record.get("song_ids", [])),
                created_at=record.get("created_at") or _now(),
            )
            for song_id in playlist.song_ids:
                if song_id not in self.catalog.songs:
                    raise DataValidationError(
                        f"Playlist {playlist.playlist_id} references unknown "
                        f"song {song_id}"
                    )
            self.playlists[playlist.playlist_id] = playlist

        self._recompute_counters()

    def _recompute_counters(self) -> None:
        specs = (
            ("song", self.catalog.songs, "u"),
            ("artist", self.catalog.artists, ENTITY_PREFIXES["artists"]),
            ("album", self.catalog.albums, ENTITY_PREFIXES["albums"]),
            ("genre", self.catalog.genres, ENTITY_PREFIXES["genres"]),
            ("producer", self.catalog.producers, ENTITY_PREFIXES["producers"]),
            ("playlist", self.playlists, "pl"),
        )
        for key, items, prefix in specs:
            highest = 0
            for item_id in items:
                if not item_id.startswith(prefix):
                    continue
                suffix = item_id[len(prefix):]
                if suffix.isdigit():
                    highest = max(highest, int(suffix))
            self.counters[key] = max(self.counters.get(key, 0), highest)

    def _save(self) -> None:
        user_songs = [
            song for song in self.catalog.songs.values() if song.source == "user"
        ]
        user_artists = {
            entity_id: artist
            for entity_id, artist in self.catalog.artists.items()
            if entity_id.startswith(ENTITY_PREFIXES["artists"])
        }
        user_albums = {
            entity_id: album
            for entity_id, album in self.catalog.albums.items()
            if entity_id.startswith(ENTITY_PREFIXES["albums"])
        }
        retained_entity_ids = {
            "artists": (
                set(user_artists)
                | {song.artist_id for song in user_songs}
                | {album.artist_id for album in user_albums.values()}
                | {
                    collaborator_id
                    for artist in user_artists.values()
                    for collaborator_id in artist.collaborator_ids
                }
            ),
            "albums": set(user_albums)
            | {song.album_id for song in user_songs},
            "genres": {
                entity_id
                for entity_id in self.catalog.genres
                if entity_id.startswith(ENTITY_PREFIXES["genres"])
            }
            | {genre_id for song in user_songs for genre_id in song.genre_ids},
            "producers": {
                entity_id
                for entity_id in self.catalog.producers
                if entity_id.startswith(ENTITY_PREFIXES["producers"])
            }
            | {
                producer_id
                for song in user_songs
                for producer_id in song.producer_ids
            },
            "labels": {
                entity_id
                for entity_id in self.catalog.labels
                if entity_id.startswith(ENTITY_PREFIXES["labels"])
            }
            | {song.label_id for song in user_songs}
            | {artist.label_id for artist in user_artists.values()},
        }
        payload: dict = {
            "version": 1,
            "counters": self.counters,
            "songs": [
                json.loads(song.model_dump_json()) for song in user_songs
            ],
            "playlists": [
                asdict(playlist) for playlist in self.playlists.values()
            ],
        }
        for kind in ENTITY_PREFIXES:
            payload[kind] = {
                entity_id: json.loads(entity.model_dump_json())
                for entity_id, entity in getattr(self.catalog, kind).items()
                if entity_id in retained_entity_ids[kind]
            }

        path = self.settings.user_library_path
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)

    # ------------------------------------------------------------------
    # ID and entity helpers
    # ------------------------------------------------------------------
    def _next_id(self, kind: str, prefix: str, existing) -> str:
        number = self.counters.get(kind, 0)
        while True:
            number += 1
            candidate = f"{prefix}{number:03d}"
            if candidate not in existing:
                self.counters[kind] = number
                return candidate

    def _ensure_user_label(self) -> Label:
        label = self.catalog.labels.get(USER_LABEL_ID)
        if label is None:
            label = Label(label_id=USER_LABEL_ID, name=USER_LABEL_NAME)
            self.catalog.labels[USER_LABEL_ID] = label
        return label

    def _find_artist_by_name(self, name: str) -> Artist | None:
        folded = name.casefold()
        for artist in self.catalog.artists.values():
            if artist.name.casefold() == folded:
                return artist
        return None

    def _find_or_create_artist(self, name: str, default_label_id: str) -> Artist:
        existing = self._find_artist_by_name(name)
        if existing is not None:
            return existing
        artist_id = self._next_id("artist", ENTITY_PREFIXES["artists"], self.catalog.artists)
        artist = Artist(
            artist_id=artist_id,
            name=name,
            label_id=default_label_id,
            collaborator_ids=[],
        )
        self.catalog.artists[artist_id] = artist
        return artist

    def _link_collaboration(self, left_id: str, right_id: str) -> None:
        for source, target in ((left_id, right_id), (right_id, left_id)):
            artist = self.catalog.artists[source]
            if target in artist.collaborator_ids:
                continue
            self.catalog.artists[source] = artist.model_copy(
                update={"collaborator_ids": [*artist.collaborator_ids, target]}
            )

    def _find_or_create_genre(self, name: str) -> Genre:
        folded = name.casefold()
        for genre in self.catalog.genres.values():
            if genre.name.casefold() == folded:
                return genre
        genre_id = self._next_id("genre", ENTITY_PREFIXES["genres"], self.catalog.genres)
        genre = Genre(genre_id=genre_id, name=name)
        self.catalog.genres[genre_id] = genre
        return genre

    def _find_or_create_producer(self, name: str) -> Producer:
        folded = name.casefold()
        for producer in self.catalog.producers.values():
            if producer.name.casefold() == folded:
                return producer
        producer_id = self._next_id(
            "producer", ENTITY_PREFIXES["producers"], self.catalog.producers
        )
        producer = Producer(producer_id=producer_id, name=name)
        self.catalog.producers[producer_id] = producer
        return producer

    def _find_or_create_album(
        self,
        artist_id: str,
        song_title: str,
        album_name: str | None,
    ) -> Album:
        title = (album_name or f"{song_title} — Single").strip()
        folded = title.casefold()
        for album in self.catalog.albums.values():
            if album.artist_id == artist_id and album.title.casefold() == folded:
                return album
        album_id = self._next_id("album", ENTITY_PREFIXES["albums"], self.catalog.albums)
        album = Album(album_id=album_id, title=title, artist_id=artist_id, year=None)
        self.catalog.albums[album_id] = album
        return album

    # ------------------------------------------------------------------
    # Features
    # ------------------------------------------------------------------
    @staticmethod
    def _features_from_request(request: SongCreateRequest) -> SongFeatures:
        key = None
        if request.key:
            tonic, mode = CAMELOT_TO_KEY[request.key]
            key = MusicalKey(tonic=tonic, mode=mode, camelot=request.key)
        return SongFeatures(
            bpm=request.bpm,
            energy=request.energy,
            danceability=request.danceability,
            valence=request.valence,
            acousticness=request.acousticness,
            instrumentalness=request.instrumentalness,
            key=key,
            instruments=request.instruments,
            embedding=None,
        )

    @staticmethod
    def _segments_from_features(features: SongFeatures) -> Segments:
        """Derive sections from one feature row.

        These are fixed deltas, not measurements. They exist so an uploaded
        song can participate in segment-based scoring; explanations mark them
        as user-provided/default rather than analyzed.
        """
        base = features.model_dump()

        def derive(bpm_delta: float, energy_delta: float, acoustic_delta: float):
            payload = dict(base)
            payload["bpm"] = max(1.0, features.bpm + bpm_delta)
            payload["energy"] = clamp(features.energy + energy_delta)
            payload["acousticness"] = clamp(features.acousticness + acoustic_delta)
            return SegmentFeatures(**payload)

        return Segments(
            intro=derive(-2.0, -0.15, +0.05),
            middle=SegmentFeatures(**base),
            outro=derive(+2.0, +0.08, -0.03),
        )

    # ------------------------------------------------------------------
    # Mutations
    # ------------------------------------------------------------------
    def add_song(self, request: SongCreateRequest) -> Song:
        with self._lock:
            label = self._ensure_user_label()
            artist = self._find_or_create_artist(request.singer, label.label_id)
            artist_id = artist.artist_id

            collaborator_ids: list[str] = []
            for name in request.collaborations:
                if name.casefold() == artist.name.casefold():
                    continue
                collaborator = self._find_or_create_artist(name, label.label_id)
                if collaborator.artist_id == artist_id:
                    continue
                collaborator_ids.append(collaborator.artist_id)
            for collaborator_id in collaborator_ids:
                self._link_collaboration(artist_id, collaborator_id)

            genre_ids = [
                self._find_or_create_genre(name).genre_id
                for name in request.genres
            ]
            if request.production_team:
                producer_ids = [
                    self._find_or_create_producer(name).producer_id
                    for name in request.production_team
                ]
            else:
                producer_ids = [
                    self._find_or_create_producer(DEFAULT_PRODUCER_NAME).producer_id
                ]

            album = self._find_or_create_album(
                artist_id, request.title, request.album
            )
            features = self._features_from_request(request)
            song = Song(
                song_id=self._next_id("song", "u", self.catalog.songs),
                title=request.title,
                artist_id=artist_id,
                album_id=album.album_id,
                genre_ids=genre_ids,
                producer_ids=producer_ids,
                label_id=self.catalog.artists[artist_id].label_id,
                duration_sec=request.duration_sec,
                features=features,
                segments=self._segments_from_features(features),
                source="user",
            )
            self.catalog.songs[song.song_id] = song
            self._save()
            self._rebuild()
            return song

    def create_playlist(self, name: str) -> PlaylistRecord:
        with self._lock:
            playlist_id = self._next_id("playlist", "pl", self.playlists)
            record = PlaylistRecord(
                playlist_id=playlist_id,
                name=name,
                song_ids=[],
                created_at=_now(),
            )
            self.playlists[playlist_id] = record
            self._save()
            return record

    def add_song_to_playlist(self, playlist_id: str, song_id: str) -> PlaylistRecord:
        with self._lock:
            record = self.playlists.get(playlist_id)
            if record is None:
                raise NotFoundError(f"Unknown playlist {playlist_id!r}")
            if song_id not in self.catalog.songs:
                raise NotFoundError(f"Unknown song {song_id!r}")
            if song_id not in record.song_ids:
                record.song_ids.append(song_id)
                self._save()
            return record

    def get_playlist(self, playlist_id: str) -> PlaylistRecord:
        record = self.playlists.get(playlist_id)
        if record is None:
            raise NotFoundError(f"Unknown playlist {playlist_id!r}")
        return record

    def has_playlist(self, playlist_id: str) -> bool:
        return playlist_id in self.playlists

    def list_playlists(self) -> list[PlaylistRecord]:
        return sorted(self.playlists.values(), key=lambda item: item.playlist_id)

    # ------------------------------------------------------------------
    # Uploaded audio files (playback + on-demand real DJ analysis)
    # ------------------------------------------------------------------
    def _scan_audio_files(self) -> dict[str, Path]:
        """Map song id -> stored audio file, ignoring stale/unknown files."""

        found: dict[str, Path] = {}
        directory = self.settings.audio_dir
        if not directory.is_dir():
            return found
        try:
            entries = sorted(directory.iterdir())
        except OSError:
            return found
        for path in entries:
            if not path.is_file():
                continue
            if path.suffix.lower() not in AUDIO_EXTENSIONS:
                continue
            if path.stem not in self.catalog.songs:
                continue
            found[path.stem] = path
        return found

    @property
    def audio_song_ids(self) -> set[str]:
        return set(self._audio_files) | (
            set(self._catalog_recipes) - self._suppressed_catalog_audio
        )

    def has_audio(self, song_id: str) -> bool:
        return song_id in self._audio_files or (
            song_id in self._catalog_recipes
            and song_id not in self._suppressed_catalog_audio
        )

    def audio_file(self, song_id: str) -> Path | None:
        path = self._audio_files.get(song_id)
        if path is not None and path.is_file():
            return path
        if (
            song_id in self._catalog_recipes
            and song_id not in self._suppressed_catalog_audio
        ):
            with self._lock:
                generated = ensure_catalog_audio(song_id, self.settings)
                if generated is not None:
                    self._audio_files[song_id] = generated
                    return generated
        return None

    def save_audio(self, song_id: str, filename: str, data: bytes) -> Path:
        """Store bytes for ``song_id``; replaces any previous file.

        The extension is validated so the browser receives a sensible media
        type, then the bytes are written verbatim. Any cached DJ audio analysis
        for this song is invalidated when the file changes.
        """

        suffix = Path(filename or "").suffix.lower()
        if suffix not in AUDIO_EXTENSIONS:
            raise LibraryError(
                f"Unsupported audio type {suffix or '(none)'!r}; "
                f"use {AUDIO_TYPE_HINT}."
            )
        if not data:
            raise LibraryError("The uploaded audio file is empty.")

        with self._lock:
            if song_id not in self.catalog.songs:
                raise NotFoundError(f"Unknown song {song_id!r}")
            directory = self.settings.audio_dir
            directory.mkdir(parents=True, exist_ok=True)
            target = directory / f"{song_id}{suffix}"
            previous = self._audio_files.get(song_id)
            if previous is not None and previous != target:
                try:
                    previous.unlink()
                except OSError:
                    pass
            temporary = target.with_suffix(target.suffix + ".part")
            temporary.write_bytes(data)
            temporary.replace(target)
            self._audio_files[song_id] = target
            self._suppressed_catalog_audio.discard(song_id)
            self.dj.analysis_cache.clear(song_id)
            return target

    def save_audio_streamed(
        self, song_id: str, filename: str, source_path: Path
    ) -> Path:
        """Register an already-written audio file for ``song_id``.

        ``source_path`` is a temporary file that has been streamed to disk chunk
        by chunk (so large mixes never accumulate in memory). It is validated and
        moved into place, replacing any previous file. Any cached DJ audio
        analysis for this song is invalidated.
        """

        suffix = Path(filename or "").suffix.lower()
        if suffix not in AUDIO_EXTENSIONS:
            raise LibraryError(
                f"Unsupported audio type {suffix or '(none)'!r}; "
                f"use {AUDIO_TYPE_HINT}."
            )
        if not source_path.is_file() or source_path.stat().st_size == 0:
            raise LibraryError("The uploaded audio file is empty.")

        with self._lock:
            if song_id not in self.catalog.songs:
                raise NotFoundError(f"Unknown song {song_id!r}")
            directory = self.settings.audio_dir
            directory.mkdir(parents=True, exist_ok=True)
            target = directory / f"{song_id}{suffix}"
            previous = self._audio_files.get(song_id)
            if previous is not None and previous != target:
                try:
                    previous.unlink()
                except OSError:
                    pass
            shutil.move(str(source_path), str(target))
            self._audio_files[song_id] = target
            self._suppressed_catalog_audio.discard(song_id)
            self.dj.analysis_cache.clear(song_id)
            return target

    def delete_audio(self, song_id: str) -> None:
        with self._lock:
            if song_id not in self.catalog.songs:
                raise NotFoundError(f"Unknown song {song_id!r}")
            path = self._audio_files.pop(song_id, None)
            if path is None and (
                song_id not in self._catalog_recipes
                or song_id in self._suppressed_catalog_audio
            ):
                raise NotFoundError(f"No audio stored for song {song_id!r}")
            self._suppressed_catalog_audio.add(song_id)
            self.dj.analysis_cache.clear(song_id)
            if path is not None:
                try:
                    path.unlink()
                except OSError:
                    pass

    def delete_song(self, song_id: str) -> dict:
        """Delete a song and all of its associated data.

        Removes the song from the catalog, the recommendation graph, all
        playlists, its locally stored audio file, its cached audio analysis,
        and any transition feedback that references it. Returns a confirmation
        dict with the deleted song's id and title.
        """
        with self._lock:
            if song_id not in self.catalog.songs:
                raise NotFoundError(f"Unknown song {song_id!r}")

            song = self.catalog.songs[song_id]

            # Delete locally stored audio file if one exists.
            path = self._audio_files.pop(song_id, None)
            if path is not None:
                try:
                    path.unlink()
                except OSError:
                    pass

            # Clear cached audio analysis / embeddings.
            self.dj.analysis_cache.clear(song_id)

            # Remove the song from all playlists.
            for playlist in self.playlists.values():
                if song_id in playlist.song_ids:
                    playlist.song_ids.remove(song_id)

            # Remove any transition feedback referencing this song.
            self.dj.feedback_store.remove_transitions_for_song(song_id)

            # Remove from catalog.
            del self.catalog.songs[song_id]
            self._suppressed_catalog_audio.discard(song_id)

            # Persist changes to disk.
            self._save()

            # Rebuild graph (removes the song node and all its edges) and
            # recommendation engine so no orphaned nodes or broken references
            # remain.
            self._rebuild()

            return {
                "song_id": song_id,
                "title": song.title,
                "deleted": True,
            }

    def _rebuild(self) -> None:
        self.graph = GraphEngine(self.catalog, self.settings)
        self.transition_analyzer = TransitionAnalyzer(self.settings)
        self.transition_planner = TransitionPlanner(self.transition_analyzer)
        self.engine = RecommendationEngine(
            catalog=self.catalog,
            graph=self.graph,
            audio=AudioAnalyzer(self.settings),
            transition=self.transition_analyzer,
            settings=self.settings,
        )

    @property
    def user_song_count(self) -> int:
        return sum(
            1 for song in self.catalog.songs.values() if song.source == "user"
        )

    # ------------------------------------------------------------------
    # Transitions (planned separately from recommendation scoring)
    # ------------------------------------------------------------------
    def _transition_key(self, from_song_id: str, to_song_id: str, plan: TransitionPlan) -> str:
        # Include key plan parameters so changed plans don't reuse stale audio.
        model_tag = (plan.model_version or "fallback").replace("-", "_")
        return (
            f"{from_song_id}__to__{to_song_id}__{plan.technique}__"
            f"{int(plan.overlap_sec * 1000)}ms__{int(plan.tempo_factor * 10000)}__"
            f"{plan.analysis_source}__{model_tag}"
        )

    def transition_file(self, transition_id: str) -> Path | None:
        for suffix in (".wav", ".mp3"):
            path = self.settings.transitions_dir / f"{transition_id}{suffix}"
            if path.is_file():
                return path
        return None

    def analyze_song(self, song_id: str, *, force: bool = False) -> AudioAnalysis | None:
        if song_id not in self.catalog.songs:
            raise NotFoundError(f"Unknown song {song_id!r}")
        with self._lock:
            try:
                return self.dj.analyze(song_id, self.audio_file(song_id), force=force)
            except AudioAnalysisError as exc:
                raise LibraryError(str(exc)) from exc

    def get_analysis(self, song_id: str) -> AudioAnalysis | None:
        with self._lock:
            return self.dj.get_analysis(song_id, self.audio_file(song_id))

    def compatibility(
        self, from_song_id: str, to_song_id: str
    ) -> CompatibilityAnalysis | None:
        with self._lock:
            return self.dj.compatibility(
                from_song_id,
                self.audio_file(from_song_id),
                to_song_id,
                self.audio_file(to_song_id),
            )

    def plan_transition(self, from_song_id: str, to_song_id: str) -> TransitionPlan:
        if from_song_id not in self.catalog.songs:
            raise NotFoundError(f"Unknown song {from_song_id!r}")
        if to_song_id not in self.catalog.songs:
            raise NotFoundError(f"Unknown song {to_song_id!r}")
        with self._lock:
            try:
                return self.dj.plan(
                    self.catalog.songs[from_song_id],
                    self.catalog.songs[to_song_id],
                    self.audio_file(from_song_id),
                    self.audio_file(to_song_id),
                )
            except AudioAnalysisError as exc:
                raise LibraryError(str(exc)) from exc

    def render_transition(self, from_song_id: str, to_song_id: str) -> tuple[TransitionPlan, Path]:
        with self._lock:
            plan = self.plan_transition(from_song_id, to_song_id)
            from_audio = self.audio_file(from_song_id)
            to_audio = self.audio_file(to_song_id)
            if from_audio is None or to_audio is None:
                raise LibraryError(
                    "Both songs must have audio files before a playable transition can be rendered."
                )
            transition_id = self._transition_key(from_song_id, to_song_id, plan)
            output = self.settings.transitions_dir / f"{transition_id}.wav"
            result: RenderResult | None = None
            if not output.exists():
                result = self.dj.render(
                    from_audio=from_audio,
                    to_audio=to_audio,
                    plan=plan,
                    output_path=output,
                )
            else:
                result = RenderResult(
                    output_path=output,
                    duration_sec=self.dj.renderer.probe_duration(output) or 0.0,
                )
            plan = TransitionPlan(
                **{**plan.to_dict(), "render_notes": list(result.quality_notes)}
            )
            self.dj.record_transition(
                transition_id,
                plan,
                from_audio,
                to_audio,
                output_path=output,
                render_success=True,
            )
            return plan, output

    def transition_audio_url(self, transition_id: str) -> str:
        return f"/api/v1/transitions/{transition_id}/audio"
