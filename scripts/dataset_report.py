"""Print a pandas summary of the measured 200-song catalog.

Useful for inspecting the catalog without starting the API. This is a
development utility; it reports values measured from the synthesized audio.

Run from the project root:
    python scripts/dataset_report.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.data_loader import load_catalog  # noqa: E402


def main() -> None:
    catalog = load_catalog()
    rows = []
    for song in catalog.songs.values():
        rows.append(
            {
                "song_id": song.song_id,
                "title": song.title,
                "artist": catalog.artist_name(song.artist_id),
                "album": catalog.album_title(song.album_id),
                "genres": ", ".join(catalog.genre_names(song.genre_ids)),
                "producers": ", ".join(catalog.producer_names(song.producer_ids)),
                "label": catalog.label_name(song.label_id),
                "bpm": song.features.bpm,
                "energy": song.features.energy,
                "danceability": song.features.danceability,
                "valence": song.features.valence,
                "acousticness": song.features.acousticness,
                "instrumentalness": song.features.instrumentalness,
                "key": song.features.key.camelot if song.features.key else None,
            }
        )

    frame = pd.DataFrame(rows).sort_values("song_id")
    print(f"{len(frame)} catalog songs across {frame['artist'].nunique()} artists")
    print()
    print(frame.to_string(index=False))
    print()
    print("Feature summary:")
    print(
        frame[
            [
                "bpm",
                "energy",
                "danceability",
                "valence",
                "acousticness",
                "instrumentalness",
            ]
        ].describe().round(2).to_string()
    )


if __name__ == "__main__":
    main()
