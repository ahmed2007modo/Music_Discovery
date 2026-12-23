"""Generate the synthetic sample dataset.

This script is intentionally committed so the mock data is transparent and
reproducible. It does NOT analyze audio. Every BPM/energy/key/instrument value
is hand-authored fiction.

Run from the project root:
    python scripts/generate_sample_data.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.models import CAMELOT_TO_KEY  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data"

LABELS = {
    "l01": {"name": "Night Signal Records"},
    "l02": {"name": "Blue Room Records"},
    "l03": {"name": "Northlight"},
    "l04": {"name": "Golden Mile"},
}

GENRES = {
    "g01": {"name": "synthpop"},
    "g02": {"name": "dream pop"},
    "g03": {"name": "neo-soul"},
    "g04": {"name": "jazz"},
    "g05": {"name": "indie electronic"},
    "g06": {"name": "ambient"},
    "g07": {"name": "funk"},
    "g08": {"name": "disco"},
}

PRODUCERS = {
    "p01": {"name": "Kai Sato"},
    "p02": {"name": "Nia Brooks"},
    "p03": {"name": "Emil Rao"},
    "p04": {"name": "Lena Ortiz"},
    "p05": {"name": "Priya Nandakumar"},
}

ARTISTS = {
    "a01": {"name": "Mira Vale", "label_id": "l01", "collaborator_ids": ["a05", "a07"]},
    "a02": {"name": "The Midnight Echo", "label_id": "l01", "collaborator_ids": ["a09"]},
    "a03": {"name": "Lumen Park", "label_id": "l01", "collaborator_ids": []},
    "a04": {"name": "Sable June", "label_id": "l02", "collaborator_ids": ["a10"]},
    "a05": {"name": "Orion Grey", "label_id": "l02", "collaborator_ids": ["a01"]},
    "a06": {"name": "The Velvet Hours", "label_id": "l02", "collaborator_ids": []},
    "a07": {"name": "Kite Assembly", "label_id": "l03", "collaborator_ids": ["a01", "a12"]},
    "a08": {"name": "Hollow Coast", "label_id": "l03", "collaborator_ids": []},
    "a09": {"name": "Iris Bloom", "label_id": "l03", "collaborator_ids": ["a02"]},
    "a10": {"name": "Ruby Static", "label_id": "l04", "collaborator_ids": ["a04"]},
    "a11": {"name": "Daylight Club", "label_id": "l04", "collaborator_ids": []},
    "a12": {"name": "Marlowe", "label_id": "l04", "collaborator_ids": ["a07"]},
    "a13": {"name": "Nova Lake", "label_id": "l01", "collaborator_ids": ["a14"]},
    "a14": {"name": "Pale Arcade", "label_id": "l03", "collaborator_ids": ["a13"]},
}

ALBUMS = {
    "al01": {"title": "Glass Horizon", "artist_id": "a01", "year": 2024},
    "al02": {"title": "Soft Static", "artist_id": "a01", "year": 2022},
    "al03": {"title": "Signal Fade", "artist_id": "a02", "year": 2023},
    "al04": {"title": "Park Lights", "artist_id": "a03", "year": 2024},
    "al05": {"title": "Blue Hour", "artist_id": "a04", "year": 2021},
    "al06": {"title": "Room Service", "artist_id": "a04", "year": 2023},
    "al07": {"title": "Grey Areas", "artist_id": "a05", "year": 2022},
    "al08": {"title": "Slow Signal", "artist_id": "a06", "year": 2024},
    "al09": {"title": "Maps of Air", "artist_id": "a07", "year": 2023},
    "al10": {"title": "Coastlines", "artist_id": "a08", "year": 2020},
    "al11": {"title": "Bloom Sequence", "artist_id": "a09", "year": 2025},
    "al12": {"title": "Mile Zero", "artist_id": "a10", "year": 2022},
    "al13": {"title": "Low Orbit", "artist_id": "a13", "year": 2024},
    "al14": {"title": "Open Late", "artist_id": "a11", "year": 2023},
    "al15": {"title": "Title Sequence", "artist_id": "a12", "year": 2021},
    "al16": {"title": "Transit", "artist_id": "a14", "year": 2025},
}

# Each song defines global features plus intro/outro deltas. Middle equals the
# global feature row. The deltas are authored, not measured from audio.
SONGS = [
    {
        "song_id": "s001", "title": "Afterglow Avenue", "artist_id": "a01",
        "album_id": "al01", "genre_ids": ["g02"], "producer_ids": ["p01"],
        "label_id": "l01", "duration_sec": 228,
        "global": {
            "bpm": 108, "energy": 0.60, "danceability": 0.55, "valence": 0.62,
            "acousticness": 0.25, "instrumentalness": 0.02, "camelot": "9A",
            "instruments": ["acoustic guitar", "synth pad", "brushed drums", "female vocal"],
        },
        "intro": {
            "bpm_delta": -6, "energy_delta": -0.35,
            "instruments": ["acoustic guitar", "synth pad"],
        },
        "outro": {
            "bpm_delta": -4, "energy_delta": +0.22,
            "instruments": ["acoustic guitar", "synth pad", "female vocal"],
        },
    },
    {
        "song_id": "s002", "title": "Satellite Hearts", "artist_id": "a01",
        "album_id": "al02", "genre_ids": ["g01"], "producer_ids": ["p05"],
        "label_id": "l01", "duration_sec": 201,
        "global": {
            "bpm": 124, "energy": 0.82, "danceability": 0.74, "valence": 0.58,
            "acousticness": 0.05, "instrumentalness": 0.03, "camelot": "10A",
            "instruments": ["synth pad", "drum machine", "electric bass", "female vocal"],
        },
        "intro": {
            "bpm_delta": +4, "energy_delta": +0.02,
            "instruments": ["synth lead", "drum machine", "electric bass"],
        },
        "outro": {
            "bpm_delta": +4, "energy_delta": +0.06,
            "instruments": ["synth pad", "drum machine", "electric bass", "female vocal"],
        },
    },
    {
        "song_id": "s003", "title": "Neon Rainfall", "artist_id": "a01",
        "album_id": "al01", "genre_ids": ["g01", "g02"], "producer_ids": ["p01"],
        "label_id": "l01", "duration_sec": 214,
        "global": {
            "bpm": 112, "energy": 0.71, "danceability": 0.66, "valence": 0.48,
            "acousticness": 0.12, "instrumentalness": 0.05, "camelot": "11A",
            "instruments": ["synth pad", "drum machine", "electric bass", "female vocal"],
        },
        "intro": {
            "bpm_delta": -2, "energy_delta": -0.29,
            "instruments": ["synth pad", "drum machine"],
        },
        "outro": {
            "bpm_delta": +1, "energy_delta": +0.07,
            "instruments": ["synth pad", "drum machine", "electric bass"],
        },
    },
    {
        "song_id": "s004", "title": "Midnight Receiver", "artist_id": "a02",
        "album_id": "al03", "genre_ids": ["g01"], "producer_ids": ["p01"],
        "label_id": "l01", "duration_sec": 219,
        "global": {
            "bpm": 116, "energy": 0.75, "danceability": 0.70, "valence": 0.45,
            "acousticness": 0.08, "instrumentalness": 0.04, "camelot": "11A",
            "instruments": ["synth pad", "drum machine", "electric bass", "male vocal"],
        },
        "intro": {
            "bpm_delta": 0, "energy_delta": -0.01,
            "instruments": ["synth pad", "drum machine", "electric bass"],
        },
        "outro": {
            "bpm_delta": +2, "energy_delta": +0.05,
            "instruments": ["synth pad", "drum machine", "electric bass", "male vocal"],
        },
    },
    {
        "song_id": "s005", "title": "Paper Moons", "artist_id": "a13",
        "album_id": "al13", "genre_ids": ["g02"], "producer_ids": ["p03"],
        "label_id": "l01", "duration_sec": 236,
        "global": {
            "bpm": 96, "energy": 0.52, "danceability": 0.48, "valence": 0.55,
            "acousticness": 0.38, "instrumentalness": 0.12, "camelot": "9A",
            "instruments": ["synth pad", "electric piano", "brushed drums", "female vocal"],
        },
        "intro": {
            "bpm_delta": -2, "energy_delta": -0.17,
            "instruments": ["synth pad", "electric piano"],
        },
        "outro": {
            "bpm_delta": +2, "energy_delta": +0.05,
            "instruments": ["synth pad", "electric piano", "female vocal"],
        },
    },
    {
        "song_id": "s006", "title": "Chrome Lullaby", "artist_id": "a03",
        "album_id": "al04", "genre_ids": ["g01", "g05"], "producer_ids": ["p03"],
        "label_id": "l01", "duration_sec": 205,
        "global": {
            "bpm": 118, "energy": 0.68, "danceability": 0.64, "valence": 0.40,
            "acousticness": 0.15, "instrumentalness": 0.35, "camelot": "11A",
            "instruments": ["synth pad", "drum machine", "electric bass", "arpeggiator"],
        },
        "intro": {
            "bpm_delta": +2, "energy_delta": -0.06,
            "instruments": ["synth pad", "drum machine", "arpeggiator"],
        },
        "outro": {
            "bpm_delta": +2, "energy_delta": +0.04,
            "instruments": ["synth pad", "drum machine", "electric bass"],
        },
    },
    {
        "song_id": "s007", "title": "Velvet Morning", "artist_id": "a04",
        "album_id": "al05", "genre_ids": ["g03"], "producer_ids": ["p02"],
        "label_id": "l02", "duration_sec": 242,
        "global": {
            "bpm": 84, "energy": 0.48, "danceability": 0.58, "valence": 0.60,
            "acousticness": 0.30, "instrumentalness": 0.03, "camelot": "5A",
            "instruments": ["electric piano", "upright bass", "brushed drums", "female vocal"],
        },
        "intro": {
            "bpm_delta": -2, "energy_delta": -0.10,
            "instruments": ["electric piano", "brushed drums"],
        },
        "outro": {
            "bpm_delta": +2, "energy_delta": +0.06,
            "instruments": ["electric piano", "upright bass", "brushed drums", "female vocal"],
        },
    },
    {
        "song_id": "s008", "title": "Honey Static", "artist_id": "a04",
        "album_id": "al05", "genre_ids": ["g03", "g04"], "producer_ids": ["p02"],
        "label_id": "l02", "duration_sec": 251,
        "global": {
            "bpm": 88, "energy": 0.55, "danceability": 0.62, "valence": 0.66,
            "acousticness": 0.25, "instrumentalness": 0.02, "camelot": "5A",
            "instruments": ["electric piano", "upright bass", "brushed drums", "female vocal", "trumpet"],
        },
        "intro": {
            "bpm_delta": -2, "energy_delta": -0.08,
            "instruments": ["electric piano", "brushed drums"],
        },
        "outro": {
            "bpm_delta": +2, "energy_delta": +0.05,
            "instruments": ["electric piano", "upright bass", "brushed drums", "female vocal", "trumpet"],
        },
    },
    {
        "song_id": "s009", "title": "Late Checkout", "artist_id": "a04",
        "album_id": "al06", "genre_ids": ["g03"], "producer_ids": ["p02"],
        "label_id": "l02", "duration_sec": 233,
        "global": {
            "bpm": 92, "energy": 0.62, "danceability": 0.66, "valence": 0.58,
            "acousticness": 0.18, "instrumentalness": 0.02, "camelot": "6A",
            "instruments": ["electric piano", "electric bass", "drum machine", "female vocal"],
        },
        "intro": {
            "bpm_delta": -3, "energy_delta": -0.12,
            "instruments": ["electric piano", "drum machine"],
        },
        "outro": {
            "bpm_delta": +3, "energy_delta": +0.07,
            "instruments": ["electric piano", "electric bass", "drum machine", "female vocal"],
        },
    },
    {
        "song_id": "s010", "title": "Smoke & Silk", "artist_id": "a05",
        "album_id": "al07", "genre_ids": ["g04"], "producer_ids": ["p05"],
        "label_id": "l02", "duration_sec": 265,
        "global": {
            "bpm": 76, "energy": 0.42, "danceability": 0.40, "valence": 0.35,
            "acousticness": 0.55, "instrumentalness": 0.20, "camelot": "4A",
            "instruments": ["upright bass", "brushed drums", "electric piano", "male vocal"],
        },
        "intro": {
            "bpm_delta": +2, "energy_delta": -0.12,
            "instruments": ["upright bass", "electric piano"],
        },
        "outro": {
            "bpm_delta": +2, "energy_delta": +0.08,
            "instruments": ["upright bass", "brushed drums", "electric piano"],
        },
    },
    {
        "song_id": "s011", "title": "Blue Room Theory", "artist_id": "a05",
        "album_id": "al07", "genre_ids": ["g03", "g04"], "producer_ids": ["p02"],
        "label_id": "l02", "duration_sec": 247,
        "global": {
            "bpm": 82, "energy": 0.50, "danceability": 0.52, "valence": 0.44,
            "acousticness": 0.45, "instrumentalness": 0.08, "camelot": "5A",
            "instruments": ["electric piano", "upright bass", "brushed drums", "female vocal"],
        },
        "intro": {
            "bpm_delta": +2, "energy_delta": -0.12,
            "instruments": ["electric piano", "brushed drums"],
        },
        "outro": {
            "bpm_delta": +2, "energy_delta": +0.06,
            "instruments": ["electric piano", "upright bass", "brushed drums", "female vocal"],
        },
    },
    {
        "song_id": "s012", "title": "Sunday Amplitude", "artist_id": "a06",
        "album_id": "al08", "genre_ids": ["g03"], "producer_ids": ["p05"],
        "label_id": "l02", "duration_sec": 238,
        "global": {
            "bpm": 90, "energy": 0.58, "danceability": 0.60, "valence": 0.52,
            "acousticness": 0.35, "instrumentalness": 0.04, "camelot": "6A",
            "instruments": ["electric piano", "electric bass", "brushed drums", "female vocal"],
        },
        "intro": {
            "bpm_delta": -2, "energy_delta": -0.10,
            "instruments": ["electric piano", "brushed drums"],
        },
        "outro": {
            "bpm_delta": +2, "energy_delta": +0.05,
            "instruments": ["electric piano", "electric bass", "brushed drums", "female vocal"],
        },
    },
    {
        "song_id": "s013", "title": "Glass Cartography", "artist_id": "a07",
        "album_id": "al09", "genre_ids": ["g05"], "producer_ids": ["p03"],
        "label_id": "l03", "duration_sec": 221,
        "global": {
            "bpm": 122, "energy": 0.66, "danceability": 0.62, "valence": 0.52,
            "acousticness": 0.10, "instrumentalness": 0.18, "camelot": "11A",
            "instruments": ["synth pad", "drum machine", "electric bass", "arpeggiator"],
        },
        "intro": {
            "bpm_delta": 0, "energy_delta": -0.06,
            "instruments": ["synth pad", "drum machine", "arpeggiator"],
        },
        "outro": {
            "bpm_delta": +2, "energy_delta": +0.05,
            "instruments": ["synth pad", "drum machine", "electric bass"],
        },
    },
    {
        "song_id": "s014", "title": "Static Bloom", "artist_id": "a07",
        "album_id": "al09", "genre_ids": ["g05", "g06"], "producer_ids": ["p03"],
        "label_id": "l03", "duration_sec": 244,
        "global": {
            "bpm": 110, "energy": 0.59, "danceability": 0.54, "valence": 0.60,
            "acousticness": 0.22, "instrumentalness": 0.10, "camelot": "11A",
            "instruments": ["synth pad", "drum machine", "electric bass", "ambient texture"],
        },
        "intro": {
            "bpm_delta": -2, "energy_delta": -0.01,
            "instruments": ["synth pad", "ambient texture"],
        },
        "outro": {
            "bpm_delta": +2, "energy_delta": +0.05,
            "instruments": ["synth pad", "drum machine", "ambient texture"],
        },
    },
    {
        "song_id": "s015", "title": "Tidal Glass", "artist_id": "a08",
        "album_id": "al10", "genre_ids": ["g06"], "producer_ids": ["p03"],
        "label_id": "l03", "duration_sec": 286,
        "global": {
            "bpm": 72, "energy": 0.28, "danceability": 0.30, "valence": 0.40,
            "acousticness": 0.65, "instrumentalness": 0.85, "camelot": "8A",
            "instruments": ["ambient texture", "field recording", "synth pad", "cello"],
        },
        "intro": {
            "bpm_delta": 0, "energy_delta": -0.05,
            "instruments": ["ambient texture", "field recording"],
        },
        "outro": {
            "bpm_delta": +1, "energy_delta": +0.04,
            "instruments": ["ambient texture", "synth pad", "cello"],
        },
    },
    {
        "song_id": "s016", "title": "Slow Current", "artist_id": "a08",
        "album_id": "al10", "genre_ids": ["g06"], "producer_ids": ["p03"],
        "label_id": "l03", "duration_sec": 301,
        "global": {
            "bpm": 68, "energy": 0.24, "danceability": 0.26, "valence": 0.36,
            "acousticness": 0.70, "instrumentalness": 0.90, "camelot": "8A",
            "instruments": ["ambient texture", "field recording", "synth pad", "cello"],
        },
        "intro": {
            "bpm_delta": +1, "energy_delta": -0.04,
            "instruments": ["ambient texture", "field recording"],
        },
        "outro": {
            "bpm_delta": +2, "energy_delta": +0.04,
            "instruments": ["ambient texture", "synth pad", "cello"],
        },
    },
    {
        "song_id": "s017", "title": "Iris Field", "artist_id": "a09",
        "album_id": "al11", "genre_ids": ["g05"], "producer_ids": ["p01"],
        "label_id": "l03", "duration_sec": 216,
        "global": {
            "bpm": 118, "energy": 0.73, "danceability": 0.68, "valence": 0.50,
            "acousticness": 0.06, "instrumentalness": 0.03, "camelot": "11A",
            "instruments": ["synth pad", "drum machine", "electric bass", "female vocal"],
        },
        "intro": {
            "bpm_delta": 0, "energy_delta": -0.03,
            "instruments": ["synth pad", "drum machine", "electric bass"],
        },
        "outro": {
            "bpm_delta": +2, "energy_delta": +0.03,
            "instruments": ["synth pad", "drum machine", "electric bass", "female vocal"],
        },
    },
    {
        "song_id": "s018", "title": "Neon Orchard", "artist_id": "a09",
        "album_id": "al11", "genre_ids": ["g05", "g02"], "producer_ids": ["p01"],
        "label_id": "l03", "duration_sec": 226,
        "global": {
            "bpm": 114, "energy": 0.69, "danceability": 0.62, "valence": 0.56,
            "acousticness": 0.20, "instrumentalness": 0.09, "camelot": "11A",
            "instruments": ["synth pad", "drum machine", "electric bass", "female vocal"],
        },
        "intro": {
            "bpm_delta": 0, "energy_delta": -0.09,
            "instruments": ["synth pad", "drum machine", "electric bass", "female vocal"],
        },
        "outro": {
            "bpm_delta": +2, "energy_delta": +0.03,
            "instruments": ["synth pad", "drum machine", "electric bass", "female vocal"],
        },
    },
    {
        "song_id": "s019", "title": "Golden Static", "artist_id": "a10",
        "album_id": "al12", "genre_ids": ["g07"], "producer_ids": ["p04"],
        "label_id": "l04", "duration_sec": 208,
        "global": {
            "bpm": 106, "energy": 0.78, "danceability": 0.72, "valence": 0.70,
            "acousticness": 0.04, "instrumentalness": 0.02, "camelot": "5A",
            "instruments": ["funk guitar", "electric bass", "drum machine", "claps", "male vocal"],
        },
        "intro": {
            "bpm_delta": -2, "energy_delta": -0.10,
            "instruments": ["funk guitar", "electric bass", "drum machine"],
        },
        "outro": {
            "bpm_delta": +2, "energy_delta": +0.06,
            "instruments": ["funk guitar", "electric bass", "drum machine", "claps", "male vocal"],
        },
    },
    {
        "song_id": "s020", "title": "Mirrorball Fever", "artist_id": "a10",
        "album_id": "al12", "genre_ids": ["g08"], "producer_ids": ["p04"],
        "label_id": "l04", "duration_sec": 214,
        "global": {
            "bpm": 120, "energy": 0.86, "danceability": 0.80, "valence": 0.78,
            "acousticness": 0.03, "instrumentalness": 0.01, "camelot": "6A",
            "instruments": ["funk guitar", "electric bass", "drum machine", "claps", "female vocal", "synth lead"],
        },
        "intro": {
            "bpm_delta": -4, "energy_delta": -0.08,
            "instruments": ["funk guitar", "electric bass", "drum machine", "claps"],
        },
        "outro": {
            "bpm_delta": +2, "energy_delta": +0.05,
            "instruments": ["funk guitar", "electric bass", "drum machine", "claps", "female vocal", "synth lead"],
        },
    },
    {
        "song_id": "s021", "title": "Daylight Drive", "artist_id": "a11",
        "album_id": "al14", "genre_ids": ["g07", "g08"], "producer_ids": ["p04"],
        "label_id": "l04", "duration_sec": 212,
        "global": {
            "bpm": 114, "energy": 0.81, "danceability": 0.76, "valence": 0.72,
            "acousticness": 0.05, "instrumentalness": 0.01, "camelot": "6A",
            "instruments": ["funk guitar", "electric bass", "drum machine", "claps", "male vocal"],
        },
        "intro": {
            "bpm_delta": -2, "energy_delta": -0.06,
            "instruments": ["funk guitar", "electric bass", "drum machine"],
        },
        "outro": {
            "bpm_delta": +2, "energy_delta": +0.05,
            "instruments": ["funk guitar", "electric bass", "drum machine", "claps", "male vocal"],
        },
    },
    {
        "song_id": "s022", "title": "Super 8 Sunset", "artist_id": "a11",
        "album_id": "al14", "genre_ids": ["g08"], "producer_ids": ["p05"],
        "label_id": "l04", "duration_sec": 207,
        "global": {
            "bpm": 126, "energy": 0.88, "danceability": 0.82, "valence": 0.80,
            "acousticness": 0.02, "instrumentalness": 0.01, "camelot": "7A",
            "instruments": ["synth lead", "electric bass", "drum machine", "claps", "female vocal"],
        },
        "intro": {
            "bpm_delta": -4, "energy_delta": -0.08,
            "instruments": ["synth lead", "electric bass", "drum machine"],
        },
        "outro": {
            "bpm_delta": +2, "energy_delta": +0.05,
            "instruments": ["synth lead", "electric bass", "drum machine", "claps", "female vocal"],
        },
    },
    {
        "song_id": "s023", "title": "Marlowe's Theme", "artist_id": "a12",
        "album_id": "al15", "genre_ids": ["g07"], "producer_ids": ["p02"],
        "label_id": "l04", "duration_sec": 256,
        "global": {
            "bpm": 98, "energy": 0.61, "danceability": 0.64, "valence": 0.55,
            "acousticness": 0.22, "instrumentalness": 0.06, "camelot": "4A",
            "instruments": ["electric piano", "funk guitar", "upright bass", "brushed drums", "male vocal"],
        },
        "intro": {
            "bpm_delta": -2, "energy_delta": -0.12,
            "instruments": ["electric piano", "upright bass"],
        },
        "outro": {
            "bpm_delta": +2, "energy_delta": +0.05,
            "instruments": ["electric piano", "funk guitar", "upright bass"],
        },
    },
    {
        "song_id": "s024", "title": "Night Bus Home", "artist_id": "a14",
        "album_id": "al16", "genre_ids": ["g05", "g06"], "producer_ids": ["p03"],
        "label_id": "l03", "duration_sec": 258,
        "global": {
            "bpm": 104, "energy": 0.51, "danceability": 0.50, "valence": 0.46,
            "acousticness": 0.34, "instrumentalness": 0.22, "camelot": "10A",
            "instruments": ["synth pad", "drum machine", "electric bass", "ambient texture"],
        },
        "intro": {
            "bpm_delta": -2, "energy_delta": -0.10,
            "instruments": ["synth pad", "ambient texture"],
        },
        "outro": {
            "bpm_delta": +2, "energy_delta": +0.05,
            "instruments": ["synth pad", "electric bass", "ambient texture"],
        },
    },
]


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def build_key(camelot: str) -> dict[str, str]:
    tonic, mode = CAMELOT_TO_KEY[camelot]
    return {"tonic": tonic, "mode": mode, "camelot": camelot}


def build_segment(
    base: dict,
    segment: dict,
) -> dict:
    energy_delta = segment["energy_delta"]
    bpm = round(base["bpm"] + segment.get("bpm_delta", 0), 1)
    energy = round(clamp(base["energy"] + energy_delta), 2)
    return {
        "bpm": bpm,
        "energy": energy,
        "danceability": round(
            clamp(base["danceability"] + energy_delta * 0.45), 2
        ),
        "valence": round(clamp(base["valence"] + energy_delta * 0.35), 2),
        "acousticness": round(
            clamp(base["acousticness"] - energy_delta * 0.35), 2
        ),
        "instrumentalness": round(
            clamp(base["instrumentalness"] + 0.04),
            2,
        ),
        "key": build_key(segment.get("camelot", base["camelot"])),
        "instruments": segment.get(
            "instruments",
            base["instruments"],
        ),
        "embedding": None,
    }


def build_song(definition: dict) -> dict:
    base = definition["global"]
    middle = {
        "bpm": base["bpm"],
        "energy": base["energy"],
        "danceability": base["danceability"],
        "valence": base["valence"],
        "acousticness": base["acousticness"],
        "instrumentalness": base["instrumentalness"],
        "key": build_key(base["camelot"]),
        "instruments": base["instruments"],
        "embedding": None,
    }
    return {
        "song_id": definition["song_id"],
        "title": definition["title"],
        "artist_id": definition["artist_id"],
        "album_id": definition["album_id"],
        "genre_ids": definition["genre_ids"],
        "producer_ids": definition["producer_ids"],
        "label_id": definition["label_id"],
        "duration_sec": definition["duration_sec"],
        "features": middle,
        "segments": {
            "intro": build_segment(base, definition["intro"]),
            "middle": middle,
            "outro": build_segment(base, definition["outro"]),
        },
    }


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    catalog = {
        "labels": LABELS,
        "genres": GENRES,
        "producers": PRODUCERS,
        "artists": ARTISTS,
        "albums": ALBUMS,
    }
    songs = [build_song(definition) for definition in SONGS]

    with (DATA_DIR / "catalog.json").open("w", encoding="utf-8") as handle:
        json.dump(catalog, handle, indent=2)
        handle.write("\n")
    with (DATA_DIR / "songs.json").open("w", encoding="utf-8") as handle:
        json.dump(songs, handle, indent=2)
        handle.write("\n")

    print(f"Wrote {len(songs)} synthetic songs to {DATA_DIR}")


if __name__ == "__main__":
    main()
