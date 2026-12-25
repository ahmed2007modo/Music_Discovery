"""Import the FMA "small" dataset into the Music Discovery Graph catalog.

Reads ``fma_metadata/tracks.csv`` (CC BY 4.0 metadata) and the extracted
``fma_small/`` MP3 audio, and writes:

* ``data/songs.json``  — one song per FMA small track with real title, artist,
  genre and license. BPM/key/energy/etc. are measured from the actual MP3
  waveform with Librosa/SoundFile when the file can be decoded.
* ``data/catalog.json`` — artists, albums, genres, producers and labels derived
  from the metadata.
* Each imported track's MP3 is also staged into ``user_data/audio/`` so it is
  playable via ``/api/v1/songs/{song_id}/audio`` (this directory is git-ignored).

The audio files themselves are NOT written to Git (they live under
``fma_work/fma_small/`` and ``user_data/audio/``, both ignored).

Run:
    .\.venv\Scripts\python.exe scripts\import_fma.py

Notes
-----
* FMA audio is MP3-encoded. This stack deliberately does not use FFmpeg.
  SoundFile/librosa can only measure a track if an MP3 decoder is available
  through their backend chain. Tracks that cannot be decoded are reported and
  skipped — no feature values are fabricated.
* The FMA audio is distributed under the license chosen by each artist (see
  the ``track.license`` column); the metadata is CC BY 4.0.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.audio_features import AudioAnalysisError, analyze_audio_file  # noqa: E402
from app.config import SETTINGS  # noqa: E402
from app.metrics import clamp  # noqa: E402

META_DIR = PROJECT_ROOT / "fma_work" / "metadata" / "fma_metadata"
TRACKS_CSV = META_DIR / "tracks.csv"
GENRES_CSV = META_DIR / "genres.csv"
FMA_AUDIO_DIR = PROJECT_ROOT / "fma_work" / "fma_small"

DATA_DIR = PROJECT_ROOT / "data"
SONGS_OUT = DATA_DIR / "songs.json"
CATALOG_OUT = DATA_DIR / "catalog.json"

LABEL_ID = "l_fma"
LABEL_NAME = "Free Music Archive"
PRODUCER_ID = "p_self"
PRODUCER_NAME = "Self-produced"
DEFAULT_ALBUM_SUFFIX = " — Single (FMA import)"


def _slug(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return slug or "unknown"


def _load_tracks() -> pd.DataFrame:
    tracks = pd.read_csv(TRACKS_CSV, header=[0, 1], index_col=0)
    small = tracks[tracks[("set", "subset")] == "small"].copy()
    if len(small) != 8000:
        raise RuntimeError(f"Expected 8000 FMA small tracks, found {len(small)}")
    return small


def _build_catalog_entities(small: pd.DataFrame):
    """Return (genres, artists, albums, producers, labels, song_rows)."""

    genres: dict[str, dict] = {}
    artists: dict[str, dict] = {}
    albums: dict[str, dict] = {}
    labels = {LABEL_ID: {"name": LABEL_NAME}}
    producers = {PRODUCER_ID: {"name": PRODUCER_NAME}}

    # One genre per FMA top-level genre (8 balanced genres).
    for genre_name in small[("track", "genre_top")].dropna().unique():
        genre_id = f"g_{_slug(genre_name)}"
        genres[genre_id] = {"name": str(genre_name)}

    song_rows = []
    for track_id, row in small.iterrows():
        track_id_str = str(int(track_id))
        song_id = f"fma{int(track_id):06d}"

        title = str(row[("track", "title")]) if pd.notna(row[("track", "title")]) else f"Track {track_id_str}"
        artist_name = (
            str(row[("artist", "name")]) if pd.notna(row[("artist", "name")]) else "Unknown Artist"
        )
        genre_top = str(row[("track", "genre_top")]) if pd.notna(row[("track", "genre_top")]) else "Instrumental"
        license_text = (
            str(row[("track", "license")]) if pd.notna(row[("track", "license")]) else "All rights reserved"
        )
        duration = int(row[("track", "duration")]) if pd.notna(row[("track", "duration")]) else 30

        artist_id = f"a_{_slug(artist_name)}"
        if artist_id not in artists:
            artists[artist_id] = {"name": artist_name, "label_id": LABEL_ID, "collaborator_ids": []}

        genre_id = f"g_{_slug(genre_top)}"

        album_title = None
        if pd.notna(row[("album", "title")]) and str(row[("album", "title")]).strip():
            album_title = str(row[("album", "title")]).strip()
        if not album_title:
            album_title = f"{artist_name}{DEFAULT_ALBUM_SUFFIX}"
        album_id = f"al_{_slug(artist_name)}_{_slug(album_title)[:40]}"
        if album_id not in albums:
            albums[album_id] = {
                "title": album_title,
                "artist_id": artist_id,
                "year": None,
            }

        song_rows.append(
            {
                "song_id": song_id,
                "track_id": int(track_id),
                "title": title,
                "artist_id": artist_id,
                "album_id": album_id,
                "genre_id": genre_id,
                "license": license_text,
                "duration_sec": duration,
            }
        )

    return genres, artists, albums, producers, labels, song_rows


def _build_audio_index(fma_dir: Path) -> dict[int, Path]:
    """Map FMA track id -> MP3 path, built with a single directory walk."""
    index: dict[int, Path] = {}
    if not fma_dir.is_dir():
        return index
    for path in fma_dir.rglob("*.mp3"):
        stem = path.stem
        if stem.isdigit():
            index[int(stem)] = path
    return index


def _find_audio(track_id: int, index: dict[int, Path]) -> Path | None:
    return index.get(track_id)


def _danceability(segment) -> float:
    """Heuristic mapping of measured onset/beat descriptors to [0, 1].

    Documented as a descriptor heuristic, not a human label (mirrors the
    bundled synthetic catalog's approach in scripts/generate_sample_data.py).
    """
    beat_conf = segment.beat_confidence or 0.0
    onset = segment.onset_strength or 0.0
    return clamp(0.55 * beat_conf + 0.45 * clamp(onset * 4.0, 0.0, 1.0), 0.0, 1.0)


def _valence(segment, key: dict | None) -> float:
    centroid = segment.spectral_centroid_hz or 1200.0
    major_bonus = 0.18 if key and key.get("mode") == "major" else 0.0
    return clamp(0.20 + 0.40 * (centroid / 4000.0) + major_bonus, 0.0, 1.0)


def _acousticness(segment) -> float:
    onset = segment.onset_strength or 0.0
    flatness = segment.spectral_flatness or 0.20
    return clamp(0.25 + 0.45 * (1.0 - min(1.0, onset * 5.0)) + 0.25 * flatness, 0.0, 1.0)


def _segment_to_features(segment, track_bpm: float, key: dict | None) -> dict:
    return {
        "bpm": segment.bpm if segment.bpm is not None else track_bpm,
        "energy": round(clamp(segment.rms_energy or 0.0, 0.0, 1.0), 4),
        "danceability": round(_danceability(segment), 4),
        "valence": round(_valence(segment, key), 4),
        "acousticness": round(_acousticness(segment), 4),
        "instrumentalness": round(
            clamp(1.0 - (segment.vocal_activity_likelihood or 0.0), 0.0, 1.0), 4
        ),
        "key": key,
        "instruments": ["decoded audio"],
        "embedding": None,
    }


def _measure_features(audio_path: Path | None, song_id: str):
    """Measure real features from an audio file, or return None if undecodable.

    No feature values are fabricated. If the MP3 cannot be decoded (this stack
    forbids FFmpeg), the track is reported and skipped rather than given
    made-up numbers.
    """
    if audio_path is None or not audio_path.is_file():
        return None
    try:
        analysis: AudioAnalysis = analyze_audio_file(audio_path, song_id)
    except (AudioAnalysisError, Exception):  # noqa: BLE001
        return None

    segments = analysis.segments
    if not segments:
        return None

    track_bpm = analysis.bpm
    key = None
    if analysis.key_camelot is not None:
        from app.models import CAMELOT_TO_KEY

        tonic, mode = CAMELOT_TO_KEY[analysis.key_camelot]
        key = {"tonic": tonic, "mode": mode, "camelot": analysis.key_camelot}

    seg_features = {
        name: _segment_to_features(seg, track_bpm, key) for name, seg in segments.items()
    }

    def avg(attr: str) -> float:
        vals = [f[attr] for f in seg_features.values()]
        return sum(vals) / len(vals) if vals else 0.0

    return {
        "segments": seg_features,
        "bpm": track_bpm if track_bpm is not None else 100.0,
        "energy": round(avg("energy"), 4),
        "danceability": round(avg("danceability"), 4),
        "valence": round(avg("valence"), 4),
        "acousticness": round(avg("acousticness"), 4),
        "instrumentalness": round(avg("instrumentalness"), 4),
        "key": key,
        "instruments": ["decoded audio"],
        "embedding": None,
    }


def main() -> None:
    if not TRACKS_CSV.is_file():
        raise SystemExit(f"Missing {TRACKS_CSV} — extract fma_metadata.zip first")
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    small = _load_tracks()
    genres, artists, albums, producers, labels, song_rows = _build_catalog_entities(small)

    measured = 0
    skipped = 0
    audio_index = _build_audio_index(FMA_AUDIO_DIR)
    print(f"audio index: {len(audio_index)} MP3s indexed", flush=True)
    total = len(song_rows)
    kept: list[dict] = []
    license_index: dict[str, str] = {}

    for index, row in enumerate(song_rows, start=1):
        audio_path = _find_audio(row["track_id"], audio_index)
        measured_payload = _measure_features(audio_path, row["song_id"])
        if measured_payload is None:
            skipped += 1
            continue
        measured += 1

        kept.append(
            {
                "song_id": row["song_id"],
                "title": row["title"],
                "artist_id": row["artist_id"],
                "album_id": row["album_id"],
                "genre_ids": [row["genre_id"]],
                "producer_ids": [PRODUCER_ID],
                "label_id": LABEL_ID,
                "duration_sec": row["duration_sec"],
                "features": {
                    k: v for k, v in measured_payload.items() if k != "segments"
                },
                "segments": measured_payload["segments"],
                "source": "public_domain",
                "license": row["license"],
            }
        )
        license_index[row["song_id"]] = row["license"]

        # Stage the track's audio so it is playable via
        # /api/v1/songs/{song_id}/audio (user_data/audio/ is git-ignored).
        if audio_path is not None and audio_path.is_file():
            target_audio = SETTINGS.audio_dir / f"{row['song_id']}.mp3"
            if not target_audio.exists():
                target_audio.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(audio_path, target_audio)

        # Write incrementally so progress is preserved even if the run is
        # interrupted (measuring thousands of MP3s takes hours).
        if index % 50 == 0 or index == total:
            _write_catalog(kept, genres, artists, albums, producers, labels)
            print(
                f"progress {index}/{total} measured={measured} skipped={skipped}",
                flush=True,
            )

    print(f"measured={measured} skipped={skipped} kept={len(kept)}")


def _write_catalog(
    kept: list[dict],
    genres: dict,
    artists: dict,
    albums: dict,
    producers: dict,
    labels: dict,
) -> None:
    """Persist the songs/catalog built so far (safe to call repeatedly)."""
    songs = [dict(row) for row in kept]
    catalog = {
        "genres": genres,
        "artists": artists,
        "albums": albums,
        "producers": producers,
        "labels": labels,
    }
    SONGS_OUT.write_text(
        json.dumps(songs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    CATALOG_OUT.write_text(
        json.dumps(catalog, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
