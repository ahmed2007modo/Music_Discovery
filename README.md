# Music Discovery Graph

A functional **music recommendation graph** plus a **commercially license-compatible,
AI-assisted DJ Mixing Engine** that combines:

- **Graph-based discovery** with NetworkX (songs, artists, albums, genres, producers, labels, collaborations).
- **Segment-level transition compatibility** using the intro, middle and outro of each song.
- **User intent** such as higher BPM, lower BPM, more energy, similar vibe, smooth transition, and discovery mode.
- **Explainable ranking**: every recommendation reports its graph, transition, musical similarity, instrument, and preference scores with a written explanation.
- **Real audio analysis** with Librosa/NumPy/SciPy/SoundFile on uploaded audio: BPM, beat grid/confidence, key (when reliable), chroma, MFCC, spectral descriptors, loudness, onset strength, tempo stability and intro/middle/outro segmentation.
- **Six-layer DJ mixing engine**: audio analysis → numeric feature representation → ML mixing decision → transition plan validator → playable WAV/FLAC rendering → SQLite feedback/training.
- **Web UI** for discovery, uploading songs (description + optional real audio file), building playlists, analyzing audio, previewing/rendering transitions, rating transitions and inspecting model status.
- **Uploads and playlists** persisted locally in `user_data/user_library.json`; uploaded metadata joins the graph immediately. Uploaded audio is stored in `user_data/audio/` for playback and **measured on demand** by the DJ engine (without altering recommendation ranking inputs).
- **All-in-one Windows launcher** `run.exe`, plus `frontend.py` for running the UI as a separate process.

> **Important:** the bundled 200-song catalog (`data/songs.json`, `data/catalog.json`,
> `data/audio_recipes.json`) contains **100 original modern compositions** and
> **100 well-known public-domain classics** (compositions published before 1930).
> Every song has real, playable original synthesized audio generated deterministically
> on first request into `user_data/audio/<song_id>.wav` and cached locally. Its
> BPM, key and segment energy values in `data/songs.json` are **measured from that
> generated waveform** using Librosa/SciPy/SoundFile; no hand-authored audio features
> or copyrighted recordings are bundled. Features that cannot be measured reliably
> are reported as unavailable (`null`), never fabricated. See
> [What is real vs measured](#what-is-real-vs-measured) and [LICENSE_AUDIT.md](LICENSE_AUDIT.md).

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

The included Windows launcher `run.exe` contains the app, the web UI, the
200-song catalog with its audio recipes and the AI DJ Mixing Engine, so it
needs no Python install:

```powershell
.\run.exe --port 8000 --open
```

To rebuild it after changing code or data (PyInstaller is a build-only tool with
a commercial-use exception; see [LICENSE_AUDIT.md](LICENSE_AUDIT.md)). Providing
UPX 5.3.1 via `--upx-dir` packs bundled DLLs so the single-file executable stays
under GitHub's 100 MiB limit (~86 MiB instead of ~113 MiB); the build also works
without UPX:

```powershell
.\.venv\Scripts\python.exe -m PyInstaller run.spec --noconfirm --clean --upx-dir "C:\path\to\upx-5.3.1-win64"
Copy-Item .\dist\run.exe .\run.exe -Force
```

### Separate frontend + backend processes

`run.exe` serves the UI and API together. To serve the UI separately while
running `uvicorn app.main:app` as the API (port 8000):

```powershell
# terminal 1 - API (port 8000)
.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000

# terminal 2 - UI (port 8080), proxies /api, /health and /docs
.\.venv\Scripts\python.exe frontend.py --open
```

`frontend.py` moves to the next free port automatically if 8080 is busy
(e.g. Steam's webhelper), prints the chosen port, and discovers the backend
URL from `user_data/runtime.json` or `--api <url>` / `MDG_API_URL`.
If no backend is reachable, the UI shows a clear "Backend not reachable" error.
Pass `--no-fallback` to fail instead of moving ports.

Open:

- Web UI: <http://127.0.0.1:8000/> (includes an **API Docs ↗** link in the header)
- Swagger UI: <http://127.0.0.1:8000/docs> — self-hosted, works offline and inside `run.exe`
- OpenAPI schema: <http://127.0.0.1:8000/openapi.json>
- Endpoint inventory: <http://127.0.0.1:8000/api/v1>
- Health: <http://127.0.0.1:8000/health>

Swagger UI groups all endpoints into nine tagged sections (**System**, **Songs**, **Song Audio**, **Recommendations**, **DJ Audio Analysis**, **DJ Transitions**, **DJ Feedback**, **DJ ML Training**, **Playlists**) with summaries, descriptions, request/response schemas and a live Try-it-out console. Its JavaScript/CSS are bundled locally in `web/swagger/` (Apache-2.0, see [LICENSE_AUDIT.md](LICENSE_AUDIT.md)), so no CDN access is needed.

The UI has five tabs: **Discover** (seed, intent, ranked results), **Library** (all songs, including uploads), **Upload**, **Playlists**, and **DJ Mix** (real audio analysis, measured compatibility, transition rendering, feedback and ML model status).

Uploads and playlists are stored in `user_data/user_library.json` next to the app (or next to `run.exe`). Delete that file to reset uploaded content. The bundled dataset in `data/` is read-only. Generated catalog WAV files are cached in `user_data/audio/`; delete that folder to regenerate them. DJ analysis caches, SQLite feedback, rendered transitions and trained models live in `user_data/analysis/`, `user_data/transitions/`, `user_data/mix_engine.db` and `user_data/models/`.

**Uploading real audio:** in the **Upload** tab, fill in the description (title,
singer and genre are required) and pick a file in the **Audio file** field. The
file is copied to `user_data/audio/` and played back in the browser. SoundFile's
bundled libsndfile decodes WAV, FLAC, OGG, AIFF and MP3 directly (no FFmpeg),
so the DJ Mixing Engine can measure those uploads on demand. Containers not
supported by libsndfile (e.g. m4a/aac/webm) remain playable in the browser but
are reported as unavailable for analysis. **Rendered transitions are written as
WAV or FLAC only** — no MP3 encoding. Delete `user_data/audio/` (and the
matching entry in `user_library.json`) to remove uploaded audio. See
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

The first request for any catalog song's audio (or a DJ analysis/transition involving it)
synthesizes its 14-second WAV on demand and caches it in `user_data/audio/`.

---

## What is real vs measured

| Component | Status |
|---|---|
| NetworkX graph construction | **Implemented** |
| Direct and indirect candidate generation | **Implemented** |
| Shared artist / album / producer / genre / label paths | **Implemented** |
| Collaborator bridges and extended collaborator chains | **Implemented** |
| Tempo compatibility including half/double time | **Implemented logic, measured catalog inputs** |
| Camelot key compatibility | **Implemented logic, measured catalog keys** |
| Outro A → Intro B transition scoring | **Implemented logic, measured catalog segments** |
| Middle-section musical similarity | **Implemented logic, measured catalog segments** |
| Instrument Jaccard compatibility | **Implemented logic, arrangement-derived instrument tags** |
| Weighted ranking, intent profiles, explanations | **Implemented** |
| FastAPI endpoints, Pydantic validation, tests | **Implemented** |
| Web UI (discover, library, upload, playlists) | **Implemented** |
| Upload metadata → artist/genre/producer/collaboration edges | **Implemented** |
| Playlist creation and song membership | **Implemented** |
| Local upload persistence (`user_data/user_library.json`) | **Implemented** |
| Catalog audio generation, streaming and seeking (`/audio`) | **Implemented** (deterministic original synthesis, cached WAV) |
| Uploaded audio file storage, streaming and seeking (`/audio`) | **Implemented** |
| 100 original modern tracks (`s001`–`s100`) | **Original algorithmic compositions and synthesized performances** |
| 100 public-domain classics (`s101`–`s200`) | **Pre-1930 compositions, original style-inspired synthesized arrangements (not commercial recordings or score transcriptions)** |
| Recommendation graph BPM, energy, key, segment descriptors | **Measured from generated catalog audio** (danceability, valence, acousticness are documented heuristic mappings of measured descriptors) |
| Uploaded song metadata | **User-provided or neutral defaults (not analyzed for ranking)** |
| DJ engine BPM, beat grid, key, chroma, MFCC, spectral, loudness | **Measured from catalog or uploaded audio with Librosa/SciPy/SoundFile** |
| DJ intro / middle / outro boundaries and segment descriptors | **Measured from audio (energy/novelty segmentation)** |
| Vocal activity, band-energy and percussive estimates | **Spectral density estimates, NOT stem separation** |
| Unreliable/missing audio features | **Reported as `null` (never fabricated)** |
| CLAP / Essentia / Demucs / Rubber Band / FFmpeg | **Not used** (see [LICENSE_AUDIT.md](LICENSE_AUDIT.md)) |
| ML mixing decision | **Scikit-learn on real user feedback; rule-based fallback until enough valid feedback** |
| Rendered transition audio | **Playable WAV via SoundFile/NumPy/SciPy/Librosa phase vocoder** |

The API reports this explicitly:

```json
"meta": {
  "data_source": "public_domain_and_generated",
  "audio_analysis": "measured_synthesized_audio",
  "dj_audio_analysis": "librosa_real_audio",
  "embeddings": "not_used"
}
```

`audio_analysis: "measured_synthesized_audio"` describes the **recommendation
graph inputs** measured from the synthesized catalog waveforms; transition
responses additionally carry `analysis_source: "librosa_real_audio"` or
`"catalog_measured_audio"`, `audio_analysis_available`, and
`decision_source: "ml_model" | "rule_based_fallback"`.

---

## Architecture

```text
data/audio_recipes.json ──(on-demand synth)──> user_data/audio/<song_id>.wav
                                                       │
data/songs.json + data/catalog.json                    │
                │                                      │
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

### DJ Mixing Engine (6 separated layers)

```text
Uploaded audio
      │
      ▼
1. Audio Analysis        app/audio_features.py       Librosa/SciPy/SoundFile
      │  AudioAnalysis + CompatibilityAnalysis
      ▼
2. Feature Representation app/dj_features.py         fixed numeric vector
      │
      ▼
3. ML Decision           app/dj_ml.py                Scikit-learn / fallback
      │  candidate plans from app/transition_planner.py
      ▼
4. Plan Validator        app/transition_validator.py geometry, tempo, EQ bounds
      │
      ▼
5. Audio Rendering       app/transition_renderer.py  WAV/FLAC, phase vocoder
      │
      ▼
6. Feedback / Training   app/dj_ml.py                SQLite + versioned joblib
```

Key design decisions:

- The graph layer knows only IDs and relationships; recommendation ranking is unchanged by the DJ engine.
- Audio analyzers know only `Song` objects and segment features.
- `RecommendationEngine` orchestrates both, so either side can be replaced independently.
- All scoring weights and tolerances live in `app/config.py`.
- Mock data is loaded and validated at startup; bad references fail fast.
- `MusicLibrary` (`app/library.py`) owns the catalog, graph and recommendation engine. Uploads mutate the catalog, rebuild the graph and persist to `user_data/user_library.json`; the synthetic files under `data/` are never modified.
- The DJ engine caches measurements by audio fingerprint; changing a file invalidates its cache automatically.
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
  catalog_audio.py           deterministic original audio synthesis from recipes
  audio_features.py          real audio measurement, segmentation, compatibility
  dj_features.py             fixed numeric feature representation for ML
  dj_service.py              DJMixingService + fingerprinted analysis cache
  dj_ml.py                   SQLite feedback/dataset, training, ML/fallback
  transition_planner.py      audio-aware planning + candidate action space
  transition_validator.py    candidate plan validation
  transition_renderer.py     WAV/FLAC rendering (SoundFile/NumPy/SciPy/Librosa)
web/
  index.html                 single-page UI
  styles.css                 UI styling
  app.js                     UI logic (fetch-based, no build step)
  swagger/                   self-hosted Swagger UI 5.36.0 assets (Apache-2.0)
data/
  songs.json                 200 songs with measured intro/middle/outro features
  catalog.json               artists, albums, genres, producers, labels, collaborations
  audio_recipes.json         deterministic synthesis recipe for every catalog song
user_data/
  user_library.json          created on first upload (ignored by git)
  audio/                     cached catalog WAVs + uploaded audio (<song_id>.<ext>, ignored by git)
  analysis/                  cached audio measurements by song/fingerprint
  mix_engine.db              SQLite transition + feedback dataset
  models/                    versioned joblib Scikit-learn models
  runtime.json               backend API URL published for frontend.py
scripts/
  generate_sample_data.py    reproducible generator: synthesize, measure, write catalog
  dataset_report.py          pandas summary of the catalog
frontend.py                  standalone UI server + API proxy
launcher_utils.py            port fallback, backend discovery, error pausing
run.py                       all-in-one launcher (run.exe)
run.spec                     PyInstaller build spec for run.exe
LICENSE_AUDIT.md             dependency/asset license and forbidden-tool audit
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
  dj_signals.py              deterministic generated-signal helpers
  test_dj_audio_features.py
  test_dj_planning.py
  test_dj_rendering.py
  test_dj_ml.py
```

---

## Recommendation pipeline

1. Load and validate the measured 200-song catalog.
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
- The file is written byte-for-byte to `user_data/audio/<song_id><ext>`.
- Recommendations still use the typed-in metadata and numbers; adding audio
  does **not** change recommendation graph score inputs.
- The DJ Mixing Engine decodes and measures the file on demand when you call
  an audio analysis or transition endpoint (see [DJ Mixing Engine API](#dj-mixing-engine-api)).
- Uploading again replaces the previous file; the extension may change.
- `filename` may be omitted; the extension is then guessed from `Content-Type`.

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

### DJ Mixing Engine API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/v1/audio/analyze` | Analyze a song's uploaded audio (`{"song_id": "...", "force": false}`) |
| `GET` | `/api/v1/audio/analyze/{song_id}` | Return cached real analysis or `404` |
| `GET` | `/api/v1/audio/analyze/{from}/compatibility/{to}` | Measured outro → intro compatibility |
| `POST` | `/api/v1/transitions` | Plan a transition (`render: true` writes a WAV) |
| `GET` | `/api/v1/transitions/{transition_id}/audio` | Stream rendered WAV |
| `POST` | `/api/v1/transitions/{transition_id}/feedback` | Submit user ratings (1–5 + booleans) |
| `GET` | `/api/v1/transitions/{transition_id}/feedback` | Read stored feedback |
| `GET` | `/api/v1/mix-model/status` | Dataset stats, active model version, metrics, fallback status |
| `POST` | `/api/v1/mix-model/train` | Train/evaluate/version Scikit-learn models on valid feedback |
| `GET` | `/api/v1/mix-model/dataset` | Detailed dataset summary |
| `GET` | `/api/v1/mix-model/dataset/export` | Export validated rows as CSV |

Example workflow (after uploading WAV/FLAC audio for two songs):

```powershell
# 1. Real audio measurement (BPM, beat grid, key, loudness, segments, ...)
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/api/v1/audio/analyze" `
  -ContentType "application/json" -Body '{"song_id":"u001"}'

# 2. Plan and render a playable WAV transition using measured outro/intro fit
$plan = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/api/v1/transitions" `
  -ContentType "application/json" `
  -Body '{"from_song_id":"u001","to_song_id":"u002","render":true,"analyze":true}'
$plan.decision_source      # "rule_based_fallback" or "ml_model"
$plan.analysis_source      # "librosa_real_audio" or "synthetic_metadata"
$plan.audio_url            # streamable WAV endpoint

# 3. Rate the listening experience (real user label, never rule-based output)
Invoke-RestMethod -Method Post `
  -Uri "http://127.0.0.1:8000/api/v1/transitions/$($plan.transition_id)/feedback" `
  -ContentType "application/json" `
  -Body '{"quality":4,"smoothness":5,"beat_alignment":4,"energy_progression":3,"vocals_clash":false,"would_use":true}'

# 4. Once >= 12 validated feedback examples exist, train a versioned model
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/api/v1/mix-model/train"
```

**Measured vs estimated vs unavailable:**

- **Measured:** BPM, beat positions, beat confidence, tempo stability, Camelot key
  with confidence (only when reliable), chroma, MFCC, spectral centroid/bandwidth/
  contrast/flatness, RMS, loudness (K-weighted LUFS approximation), peak dBFS,
  onset strength, zero-crossing rate, intro/middle/outro boundaries and segment
  descriptors, loudness delta.
- **Estimates (explicitly labeled):** vocal activity likelihood, vocal-band /
  low-band / high-band spectral energy, and percussive activity. These are
  **spectral-density heuristics, not stem separation**.
- **Unavailable:** features that cannot be measured reliably are `null` with a
  warning (e.g. key on silence, short files without reliable segmentation).
- **Replacement mappings:** Essentia-like descriptors → Librosa/SciPy;
  Rubber Band → Librosa phase vocoder; CLAP → project-specific numeric
  MFCC/chroma/spectral/rhythm/energy representation with Scikit-learn;
  FFmpeg → SoundFile/NumPy/SciPy/Librosa (WAV/FLAC output only).

**ML fallback and labels:** until at least 12 validated user-labeled examples
exist (real audio analysis + real feedback), `decision_source` is
`"rule_based_fallback"`. After training, `decision_source` becomes `"ml_model"`
with `model_version`, `predicted_quality` and `model_confidence`. If validation
metrics fall below thresholds, the service automatically falls back. Rule-based
planner outputs are **never** used as ground-truth labels; synthetic-metadata
transitions are excluded from training rows.

### Web UI

The UI is served at `/` and calls the same API. It offers seed search,
intent controls, ranked results with factor bars and caveats, a searchable
library, the upload form, playlist management, and a DJ Mix tab that clearly
distinguishes real measurements, estimates, missing features and synthetic
recommendation metadata.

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

The suite currently has **107 passing tests**. Coverage includes:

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
- real audio feature extraction from generated signals (BPM, beats, chroma, MFCC, loudness, spectral descriptors),
- energy-based intro/middle/outro segmentation and silent/unavailable-feature handling,
- fingerprinted analysis caching and invalidation on file changes,
- measured outro → intro compatibility and candidate plan validation,
- ML feature representation, fallback behavior, train/validation split, metrics, versioned persistence,
- WAV/FLAC rendering, equal-power crossfade quality, clipping/limiting, phase-vocoder time stretch,
- mono/stereo and mismatched sample-rate handling,
- end-to-end API analysis → render → feedback → training and legacy API compatibility,
- self-hosted Swagger UI assets, OpenAPI tag/summary coverage, and inventory consistency.

---

## Limitations and next steps

- The **recommendation graph** still uses synthetic/hand-authored BPM, energy,
  key and segment values for the bundled 24-song demo catalog; uploaded song
  numbers in `user_library.json` stay as entered (or neutral defaults). The DJ
  Mixing Engine measures uploaded audio without changing those ranking inputs.
- Vocal activity, frequency-band energy and percussive activity are **spectral
  estimates**, not stem separation; there is no source separation model.
- Key estimation uses chroma/template correlation and is marked unavailable
  when confidence is low. Beat/intro/outro segmentation is heuristic and works
  best on music with clear percussive onsets and at least ~4 seconds of audio.
- Rendering writes **WAV/FLAC only**; no MP3 encoder is bundled.
- `librosa 0.10.2.post1` pulls in `soxr` (LGPL-2.1-or-later) and `soundfile`
  bundles `libsndfile` (LGPL-2.1-or-later). Both are reviewed as commercially
  compatible with distribution obligations documented in
  [LICENSE_AUDIT.md](LICENSE_AUDIT.md).
- ML quality depends on real user-labeled feedback; the rule-based fallback
  remains active until enough validated examples exist and validation metrics
  pass thresholds.

Possible next steps (all within the approved permissive stack):

1. Expand the feedback dataset and add per-user personalization.
2. Improve segmentation with multi-feature novelty curves.
3. Add more candidate mixing strategies and learned per-strategy models.
4. Optionally replace the bundled synthetic catalog with a licensed real catalog
   while keeping the existing domain models and API contracts.
