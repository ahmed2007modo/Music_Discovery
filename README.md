# Music Discovery Graph

A small, functional **music recommendation prototype** that combines:

- **Graph-based discovery** with NetworkX (songs, artists, albums, genres, producers, labels, collaborations).
- **Segment-level audio compatibility** using the intro, middle and outro of each song.
- **User intent** such as higher BPM, lower BPM, more energy, similar vibe, smooth transition, and discovery mode.
- **Explainable ranking**: every recommendation reports its graph, transition, musical similarity, instrument, and preference scores with a written explanation.
- **Web UI** for discovery, uploading songs (description + optional real audio file) and building playlists, served by the same FastAPI process.
- **Uploads and playlists** persisted locally in `user_data/user_library.json`; uploaded metadata joins the graph immediately. An uploaded MP3/FLAC/etc. is stored for playback in `user_data/audio/` and is **never analyzed**.
- **Split executables** (`backend.exe` + `frontend.exe`) for running the API and UI as separate processes, plus an all-in-one `run.exe`.

> **Important:** all song metadata and audio features in this prototype are **synthetic**.
> Nothing here decodes or analyzes real audio. The graph traversal, scoring, ranking and API are real implementations; the audio inputs are hand-authored mock values.

---

## Quick start

Requires Python 3.11+ (developed with Python 3.12).

```powershell
cd "E:\Work\Music Discovery Graph -first demo"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Or use the included launcher, which forwards to the same app:

```powershell
python run.py --reload --open
```

`run.py` accepts `--host`, `--port`, `--no-fallback`, `--reload`, `--open` and
`--log-level`.

Ready-to-use Windows executables are included at the project root (all-in-one
`run.exe`, plus split `backend.exe` and `frontend.exe`; see below):

```powershell
.\run.exe --port 8000 --open
```

It contains the app, the web UI and the synthetic dataset, so it needs no
Python install.
To rebuild it after changing code or data:

```powershell
.\.venv\Scripts\python.exe -m PyInstaller run.spec --noconfirm --clean
Copy-Item .\dist\run.exe .\run.exe -Force
```

### Split executables: frontend + backend

`run.exe` serves the UI and API together. If you want them as separate
processes, use the two split executables:

```powershell
# terminal 1 - API only (port 8000)
.\backend.exe

# terminal 2 - UI (port 8080), proxies /api, /health and /docs
.\frontend.exe --open
```

Both start on their default ports but **move to the next free port
automatically** if the preferred one is busy, blocked, or reserved by Windows
(port 8080 is commonly taken by Steam's webhelper, and 8000 by other dev
servers). The chosen port is printed at startup, and `frontend.exe` announces
the backend it found.

- **`backend.exe`** - FastAPI API, Swagger UI at `/docs`, no web UI. Uploads
  are written to `user_data/user_library.json` next to the executable.
- **`frontend.exe`** - serves `web/` and proxies API traffic to the backend.
  It is a small standard-library server (~8 MB).
- Start order does not matter. The backend publishes its real URL to
  `user_data/runtime.json`, and the frontend picks it up at startup - or on
  the first failed request if the backend started later.
- If no backend is running, the UI shows a clear “Backend not reachable”
  error instead of failing silently.
- Pass `--no-fallback` to fail instead of moving ports, or `--api <url>` (or
  the `MDG_API_URL` environment variable) to pin a specific backend.

If a console window closes immediately, the program will now print the reason
and wait for Enter instead of vanishing (only when attached to a console; set
`MDG_NO_PAUSE=1` to skip).

Rebuild the split executables with:

```powershell
.\.venv\Scripts\python.exe -m PyInstaller backend.spec --noconfirm --clean
.\.venv\Scripts\python.exe -m PyInstaller frontend.spec --noconfirm --clean
Copy-Item .\dist\backend.exe .\backend.exe -Force
Copy-Item .\dist\frontend.exe .\frontend.exe -Force
```

Open:

- Web UI: <http://127.0.0.1:8000/>
- Swagger UI: <http://127.0.0.1:8000/docs>
- Health: <http://127.0.0.1:8000/health>

The UI has four tabs: **Discover** (seed, intent, ranked results), **Library** (all songs, including uploads), **Upload**, and **Playlists**.

Uploads and playlists are stored in `user_data/user_library.json` next to the app (or next to `run.exe`). Delete that file to reset uploaded content. The synthetic dataset in `data/` is read-only.

**Uploading a real MP3:** in the **Upload** tab, fill in the description (title,
singer and genre are required) and pick a file in the **Audio file** field. The
file is copied to `user_data/audio/` and played back in the browser; it is
**never analyzed**. Delete `user_data/audio/` (and the matching entry in
`user_library.json`) to remove uploaded audio. See
[`PUT /api/v1/songs/{song_id}/audio`](#put-apiv1songssong_idaudiofilenametrackmp3)
for the API equivalent.

Example request:

```powershell
$body = @{
  song_id = "s003"
  limit = 5
  preferences = @{
    tempo = "similar"
    energy = "more"
    vibe = "similar"
    transition = "smooth"
    discovery = "new"
  }
} | ConvertTo-Json -Depth 5

Invoke-RestMethod `
  -Method Post `
  -Uri "http://127.0.0.1:8000/api/v1/recommendations" `
  -ContentType "application/json" `
  -Body $body | ConvertTo-Json -Depth 8
```

The demo seed **s003 / "Neon Rainfall"** is designed to show a different-artist song outranking same-artist songs when the audio fit is better.

---

## What is real vs simulated

| Component | Status |
|---|---|
| NetworkX graph construction | **Implemented** |
| Direct and indirect candidate generation | **Implemented** |
| Shared artist / album / producer / genre / label paths | **Implemented** |
| Collaborator bridges and extended collaborator chains | **Implemented** |
| Tempo compatibility including half/double time | **Implemented logic, mock inputs** |
| Camelot key compatibility | **Implemented logic, mock keys** |
| Outro A → Intro B transition scoring | **Implemented logic, mock inputs** |
| Middle-section musical similarity | **Implemented logic, mock inputs** |
| Instrument Jaccard compatibility | **Implemented logic, mock tags** |
| Weighted ranking, intent profiles, explanations | **Implemented** |
| FastAPI endpoints, Pydantic validation, tests | **Implemented** |
| Web UI (discover, library, upload, playlists) | **Implemented** |
| Upload metadata → artist/genre/producer/collaboration edges | **Implemented** |
| Playlist creation and song membership | **Implemented** |
| Local upload persistence (`user_data/user_library.json`) | **Implemented** |
| Uploaded audio file storage, streaming and seeking (`/audio`) | **Implemented** |
| Uploaded audio content | **Stored verbatim for playback; never decoded or analyzed** |
| Song titles, artists, albums, genres, producers | **Synthetic / fictional** |
| Uploaded song metadata | **User-provided** |
| BPM, energy, danceability, valence, key | **Hand-authored mock values, not measured** |
| Uploaded audio numbers | **User-provided or neutral defaults, never measured** |
| Intro / middle / outro features | **Hand-authored mock values, not audio-derived** |
| Audio embeddings | **Not used; `null` by default** |
| Real audio decoding (librosa / Essentia / CLAP) | **Not included** |

The API reports this explicitly:

```json
"meta": {
  "data_source": "synthetic",
  "audio_analysis": "simulated",
  "embeddings": "not_used"
}
```

---

## Architecture

```text
data/songs.json + data/catalog.json
                │
          DataLoader (validation)
                │
        MusicCatalog (domain objects)
          ┌─────┴──────────┐
          │                │
     GraphEngine      AudioAnalyzer
     (NetworkX)       TransitionAnalyzer
          │                │
     candidates +      component scores
     graph paths       + factor details
          └─────┬──────────┘
                │
      RecommendationEngine
      (intent weights, ranking,
       explanation builder)
                │
             FastAPI
```

Key design decisions:

- The graph layer knows only IDs and relationships.
- Audio analyzers know only `Song` objects and segment features.
- `RecommendationEngine` orchestrates both, so either side can be replaced independently.
- All scoring weights and tolerances live in `app/config.py`.
- Mock data is loaded and validated at startup; bad references fail fast.
- `MusicLibrary` (`app/library.py`) owns the catalog, graph and recommendation engine. Uploads mutate the catalog, rebuild the graph and persist to `user_data/user_library.json`; the synthetic files under `data/` are never modified.
- The frontend is plain HTML/CSS/JS served by FastAPI. It has no build step and no external dependencies.

### Project layout

```text
app/
  config.py                  scoring weights, tolerances, intent profiles
  models.py                  domain models and preference enums
  schemas.py                 API request/response models
  data_loader.py             JSON loading and referential-integrity checks
  metrics.py                 tempo/key/Jaccard/closeness primitives
  graph_engine.py            NetworkX graph, candidates, path evidence
  audio_analyzer.py          middle similarity and instrument compatibility
  transition_analyzer.py     outro → intro compatibility
  recommendation_engine.py   ranking and preference blending
  explanations.py            human-readable and structured explanations
  presenters.py              domain → API response mapping
  library.py                 mutable catalog, uploads, playlists, persistence
  main.py                    FastAPI app and endpoints
web/
  index.html                 single-page UI
  styles.css                 UI styling
  app.js                     UI logic (fetch-based, no build step)
data/
  songs.json                 24 synthetic songs with intro/middle/outro features
  catalog.json               artists, albums, genres, producers, labels, collaborations
user_data/
  user_library.json          created on first upload (ignored by git)
  audio/                     uploaded audio files, named <song_id>.<ext> (ignored by git)
  runtime.json               backend API URL published for frontend.exe
scripts/
  generate_sample_data.py    reproducible synthetic dataset generator
  dataset_report.py          pandas summary of the synthetic dataset
backend.py                   API-only launcher (backend.exe)
frontend.py                  UI server + API proxy (frontend.exe)
launcher_utils.py            port fallback, backend discovery, error pausing
run.py                       all-in-one launcher (run.exe)
backend.spec / frontend.spec / run.spec   PyInstaller build specs
tests/
  test_data_loader.py
  test_metrics.py
  test_graph_engine.py
  test_audio_analyzer.py
  test_recommendation_engine.py
  test_api.py
  test_library_api.py
  test_audio_upload.py
  test_split_servers.py
  test_launcher_utils.py
```

---

## Recommendation pipeline

1. Load and validate the synthetic catalog.
2. Build a typed NetworkX graph.
3. Find candidate songs connected to the seed through:
   - shared album, artist, producer, genre,
   - collaborator bridges,
   - label roster paths,
   - extended collaborator chains.
4. Compare **seed outro → candidate intro** for transition compatibility.
5. Compare **seed middle → candidate middle** for musical atmosphere.
6. Compare overall and local instrument palettes.
7. Compute a novelty signal for discovery mode.
8. Combine graph, transition, musical, instrument and novelty scores using the active intent profile.
9. Blend explicit tempo/energy/vibe preference scores.
10. Rank and generate explanations from the computed factors.

### Default component weights

```python
{
    "graph": 0.25,
    "transition": 0.30,
    "musical_similarity": 0.30,
    "instrument": 0.15,
    "novelty": 0.00,
}
```

Intent profiles adjust these weights:

- `smooth transition` increases the transition weight.
- `discover something new` activates novelty and reduces graph reliance.
- `similar vibe` increases middle-section similarity weight.
- `familiar` increases graph reliance.

Tempo and energy preferences are **separate scores** — “higher BPM” is never treated as “more energy”.

### Final score

```text
base_score = Σ(weight_i × component_score_i)

final_score = (1 − λ) × base_score + λ × preference_score
```

`λ` defaults to `0.30`. All component scores are bounded in `[0, 1]`.

### Example explanation

```json
{
  "summary": "Shares producer Kai Sato with the seed. The outro blends into the intro at 113→116 BPM with key 11A→11A and energy 0.78→0.74. Middle sections share a similar musical atmosphere. Different artist adds discovery value.",
  "factors": [
    {"name": "graph", "score": 0.8333, "detail": "Shares producer Kai Sato with the seed. Additional links: shared genre, same label roster."},
    {"name": "transition", "score": 0.9357, "detail": "Outro 113 BPM → Intro 116 BPM; key 11A → 11A; energy 0.78 → 0.74; local instruments 1.00 overlap..."},
    {"name": "musical_similarity", "score": 0.8962, "detail": "Middle sections: tempo 112→116 BPM, energy 0.71→0.75, valence 0.48→0.45..."}
  ],
  "caveats": [
    "Synthetic audio features: these scores are simulated, not measured audio."
  ]
}
```

---

## API

### `GET /health`

Dataset counts and simulation labels.

### `GET /api/v1/songs`

List all songs with title, artist, album, genres, BPM, energy and key.

### `GET /api/v1/songs/{song_id}`

Full song detail, including intro/middle/outro features and key.

### `POST /api/v1/recommendations`

Request:

```json
{
  "song_id": "s003",
  "limit": 5,
  "preferences": {
    "tempo": "similar",
    "energy": "more",
    "vibe": "similar",
    "transition": "smooth",
    "discovery": "new"
  },
  "weights": null
}
```

Valid preference values:

| Field | Values |
|---|---|
| `tempo` | `any`, `higher`, `lower`, `similar` |
| `energy` | `any`, `more`, `less`, `similar` |
| `vibe` | `any`, `similar`, `different` |
| `transition` | `any`, `smooth` |
| `discovery` | `any`, `new`, `familiar` |

Response includes:

- seed summary,
- preferences used,
- normalized weights used,
- ranked recommendations,
- `final_score`, `graph_score`, `transition_score`, `musical_similarity_score`, `instrument_score`, `novelty_score`, `preference_score`,
- summary, factor details and caveats,
- metadata marking the data as synthetic.

Optional `weights` lets you override the profile for a request:

```json
{
  "song_id": "s003",
  "weights": {"transition": 3, "instrument": 1}
}
```

Weights are validated, made non-negative, and normalized to sum to 1.

### `POST /api/v1/songs`

Adds a song to the catalog and the graph. **Singer** and at least one
**genre** are required; collaboration and production team are optional. The
fields exist because they create graph edges, not because they are displayed:

| Field | Graph edge | Why it matters |
|---|---|---|
| `singer` | song → artist | same-artist and collaborator discovery |
| `genres` | song → genre | style matches across artists |
| `collaborations` | artist ↔ artist | bridges two catalogs |
| `production_team` | song → producer | shared sonic signature |

Album and label are handled automatically: a blank album becomes
`"<title> — Single"` and new artists join a `User Uploads` label. Missing
production team becomes `Self-produced`.

```json
{
  "title": "Night Signal",
  "singer": "Nova Test",
  "genres": ["synthwave"],
  "collaborations": ["Iris Bloom"],
  "production_team": ["Kai Sato"],
  "bpm": 112,
  "energy": 0.72,
  "key": "11A",
  "instruments": ["synth pad", "drum machine"],
  "playlist_id": "pl001"
}
```

Audio fields are optional. If omitted, the song uses neutral defaults and
the explanation marks the values as user-provided/default, **not analyzed**.
Uploads are persisted to `user_data/user_library.json` and participate in
recommendations immediately. The synthetic files in `data/` are never
modified.

### `PUT /api/v1/songs/{song_id}/audio?filename=track.mp3`

Attaches a real audio file to an existing song. Send the raw file bytes as the
request body (not multipart) and use the file's MIME type:

```powershell
curl.exe -X PUT `
  -H "Content-Type: audio/mpeg" `
  --data-binary "@C:\Music\track.mp3" `
  "http://127.0.0.1:8000/api/v1/songs/u001/audio?filename=track.mp3"
```

- Accepted extensions: `.mp3 .wav .m4a .aac .ogg .oga .opus .flac .webm`
- Limit: **40 MB** per file (`413` when exceeded)
- The file is written byte-for-byte to `user_data/audio/<song_id><ext>` and
  **never decoded or analyzed**. Recommendations still use the typed-in
  metadata and numbers.
- Uploading again replaces the previous file; the extension may change.
- `filename` may be omitted; the extension is then guessed from `Content-Type`.

Adding audio does not change the song's score inputs.

### `GET /api/v1/songs/{song_id}/audio`

Streams the stored file with the correct media type and byte-range support, so
browsers can play and seek. Returns `404` when no file is attached.

### `DELETE /api/v1/songs/{song_id}/audio`

Deletes the stored file and returns the updated song detail. The song itself
stays in the library.

Song summaries, details, playlist entries and recommendations expose
`has_audio` and `audio_url` (`null` when absent), which is what the players in
the web UI use.

Response: the full song detail (including generated intro/middle/outro
segments) with status `201`.

### Playlists

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/v1/playlists` | list playlists with songs |
| `POST` | `/api/v1/playlists` | create a playlist (`{"name": "Late night"}`) |
| `GET` | `/api/v1/playlists/{playlist_id}` | read one playlist |
| `POST` | `/api/v1/playlists/{playlist_id}/songs` | add a song (`{"song_id": "s001"}`) |

Uploads can be added directly to a playlist by passing `playlist_id` to
`POST /api/v1/songs`. Adding the same song twice is a no-op.

### Web UI

The UI is served at `/` and calls the same API. It offers seed search,
intent controls, ranked results with factor bars and caveats, a searchable
library, the upload form, and playlist management.

---

## Sample dataset

24 fictional songs, 14 artists, 16 albums, 8 genres, 5 producers and 4 labels.

The data is intentionally arranged to test specific behaviors:

- same artist with a poor transition,
- different artist with a smooth transition,
- half/double-time BPM compatibility,
- Camelot-compatible songs across genres,
- producer links across clusters,
- collaborator bridges,
- label-roster discovery,
- missing-key fallback (covered by tests),
- distinct BPM and energy preferences.

The dataset is generated by:

```powershell
.\.venv\Scripts\python.exe scripts\generate_sample_data.py
```

This only writes mock JSON. It does not read or analyze audio.

To inspect the catalog and feature ranges with pandas:

```powershell
.\.venv\Scripts\python.exe scripts\dataset_report.py
```

---

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The suite currently has **77 passing tests**. Coverage includes:

- loader validation and referential integrity,
- tempo half/double-time logic,
- Camelot key compatibility,
- graph candidate paths,
- transition versus same-artist comparison,
- missing-key renormalization,
- different-artist outranking same-artist,
- independent tempo and energy preferences,
- intent weight changes,
- custom weight normalization,
- API contract and error handling,
- web UI assets being served,
- song upload validation and graph linking,
- uploaded songs recommending each other,
- playlist creation, upload-to-playlist and duplicate handling,
- user library persistence across app restarts,
- API-only backend mode serving no UI,
- frontend static serving, path-traversal rejection and API proxying,
- a clear 502 response when the frontend cannot reach the backend,
- automatic port fallback when 8080/8000 are busy,
- backend URL publication and frontend re-discovery after a restart,
- audio upload storage, streaming, range/seek support and replacement,
- audio size limits, extension validation and cleanup on delete,
- audio persistence across restarts and orphan-file scanning,
- audio players surfacing in the UI, the proxy and recommendations.

---

## Limitations and next steps

This prototype deliberately stops at structured mock features. To move toward real audio:

1. Add an `AudioFeatureProvider` interface that reads audio files.
2. Implement tempo/key/energy extraction with librosa or Essentia.
3. Detect intro/middle/outro boundaries with energy or novelty segmentation.
4. Add CLAP/OpenL3 embeddings and use the existing optional embedding path.
5. Replace the synthetic JSON with a real catalog while keeping the same domain models.
6. Replace the JSON user library with SQLite/Postgres and a scheduled graph rebuild.
7. Add diversity/novelty reranking and per-user feedback.

Until then, treat every BPM, energy value, key, and segment feature as **fiction for demonstration**.
Uploaded audio files are stored byte-for-byte for playback and are never opened
by the analyzer; uploaded audio numbers are stored exactly as entered (or as
neutral defaults) and are never measured.
