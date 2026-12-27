"""FastAPI application for the Music Discovery Graph prototype."""

from __future__ import annotations

import mimetypes
import os
import shutil
import tempfile
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware

# Per-file ceiling for DJ Set bulk uploads. Streamed straight to disk so large
# mixes do not accumulate in memory.
DJ_SET_MAX_BYTES = 1024 * 1024 * 1024  # 1 GiB per file
DJ_SET_SINGER = "DJ Set Upload"
DJ_SET_GENRE = "dj-set"
AUDIO_EXTENSIONS_LOWER = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".oga", ".opus", ".flac", ".webm"}
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles

from app.config import (
    AUDIO_ANALYSIS,
    DATA_SOURCE,
    SETTINGS,
    VERSION,
    Settings,
)
from app.audio_features import AudioAnalysis, CompatibilityAnalysis
from app.data_loader import DataValidationError
from app.dj_ml import MixModelError
from app.library import (
    AUDIO_MEDIA_TYPES,
    LibraryError,
    MusicLibrary,
    NotFoundError,
)
from app.presenters import (
    playlist_out,
    recommendation_out,
    song_detail,
    song_summary,
)
from app.schemas import (
    AudioAnalysisRequest,
    AudioAnalysisSummaryOut,
    CompatibilityOut,
    DatasetStatsOut,
    FeedbackIn,
    FeedbackOut,
    HealthOut,
    MetaOut,
    ModelStatusOut,
    PlaylistAddSongRequest,
    PlaylistCreateRequest,
    PlaylistOut,
    RecommendationRequest,
    RecommendationResponse,
    SongCreateRequest,
    SongDetailOut,
    SongSummaryOut,
    TrainingResultOut,
    TransitionPlanOut,
    TransitionRequest,
)


API_DESCRIPTION = """
Interactive API reference for the **Music Discovery Graph** and its **AI DJ Mixing Engine**.

The 200-song catalog contains **100 original modern tracks** and **100 well-known
public-domain compositions** (pre-1930), all with real playable original synthesized
audio generated deterministically on demand and cached locally in `user_data/audio/`.
No copyrighted sound recordings, downloads or pretrained weights are bundled.

* **Recommendation graph** — NetworkX scoring over catalog features measured from the
  synthesized waveforms (or user-provided/neutral metadata for uploads).
* **DJ mixing engine** — real audio measurement via Librosa/SoundFile/SciPy, a feedback-trained
  Scikit-learn model with an explicit `rule_based_fallback`, and FFmpeg-free WAV/FLAC rendering.

Unreliable measurements are returned as `null` with warnings; they are never fabricated.
Audio never leaves your machine. Use the tags below to jump between endpoint groups,
or expand any endpoint to try it live.
"""

TAGS_METADATA = [
    {
        "name": "System",
        "description": "Service health, version information, and the complete endpoint inventory.",
    },
    {
        "name": "Songs",
        "description": "List, inspect, and create songs in the recommendation catalog.",
    },
    {
        "name": "Song Audio",
        "description": "Upload, stream, and delete user-provided audio files for songs.",
    },
    {
        "name": "Recommendations",
        "description": "Graph-based recommendations with segment similarity and intent profiles.",
    },
    {
        "name": "DJ Audio Analysis",
        "description": (
            "On-demand real audio measurement (BPM, beats, key, chroma, MFCC, spectral, "
            "loudness, segments, vocal-activity estimates) and outro-to-intro compatibility."
        ),
    },
    {
        "name": "DJ Transitions",
        "description": "Plan, validate, and render real audio transitions (WAV/FLAC output).",
    },
    {
        "name": "DJ Feedback",
        "description": "Store and retrieve real user ratings for rendered transitions in SQLite.",
    },
    {
        "name": "DJ ML Training",
        "description": "Inspect feedback dataset stats/export, model status, and train versioned models.",
    },
    {
        "name": "Playlists",
        "description": "Create and manage playlists and their song memberships.",
    },
    {
        "name": "DJ Set",
        "description": (
            "Bulk upload of many audio files at once (including a ZIP archive or a "
            "single long recorded mix). Files are streamed to disk, each becomes a "
            "playable song in the catalog, and they can then be analyzed and mixed in "
            "the DJ Mix tab. Audio is stored under ``user_data/audio/`` and never leaves "
            "your machine."
        ),
    },
]

SWAGGER_FAVICON = (
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E"
    "%3Crect width='64' height='64' rx='12' fill='%231e293b'/%3E"
    "%3Cpath d='M14 44V20l12 16 12-16v24' fill='none' stroke='%2338bdf8' stroke-width='6' "
    "stroke-linecap='round' stroke-linejoin='round'/%3E%3C/svg%3E"
)


def _analysis_summary(analysis: AudioAnalysis | None) -> AudioAnalysisSummaryOut | None:
    if analysis is None:
        return None
    intro = analysis.segments.get("intro")
    outro = analysis.segments.get("outro")
    return AudioAnalysisSummaryOut(
        status="real_audio_analysis",
        available=analysis.is_available,
        sample_rate=analysis.sample_rate,
        channels=analysis.channels,
        duration_sec=analysis.duration_sec,
        bpm=analysis.bpm,
        beat_confidence=analysis.beat_confidence,
        tempo_stability=analysis.tempo_stability,
        key_camelot=analysis.key_camelot,
        key_confidence=analysis.key_confidence,
        loudness_lufs=analysis.loudness_lufs,
        peak_dbfs=analysis.peak_dbfs,
        spectral_centroid_hz=analysis.spectral_centroid_hz,
        spectral_bandwidth_hz=analysis.spectral_bandwidth_hz,
        spectral_contrast=analysis.spectral_contrast,
        zero_crossing_rate=analysis.zero_crossing_rate,
        segment_boundaries_sec=analysis.segment_boundaries_sec,
        intro_rms_dbfs=intro.rms_dbfs if intro else None,
        outro_rms_dbfs=outro.rms_dbfs if outro else None,
        intro_vocal_likelihood=intro.vocal_activity_likelihood if intro else None,
        outro_vocal_likelihood=outro.vocal_activity_likelihood if outro else None,
        warnings=list(analysis.warnings),
    )


def _compatibility_out(compat: CompatibilityAnalysis | None) -> CompatibilityOut | None:
    if compat is None:
        return None
    return CompatibilityOut(**compat.to_dict())


def create_app(settings: Settings = SETTINGS) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            library = MusicLibrary(settings)
        except (DataValidationError, OSError, ValueError) as exc:
            raise RuntimeError(f"Dataset validation failed: {exc}") from exc
        app.state.library = library
        yield

    app = FastAPI(
        title="Music Discovery Graph — API & AI DJ Engine",
        version=VERSION,
        description=API_DESCRIPTION,
        openapi_tags=TAGS_METADATA,
        docs_url=None,
        redoc_url=None,
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Self-hosted Swagger UI assets: /docs always represents the backend API,
    # works offline and inside the frozen run.exe (no CDN dependency).
    swagger_dir = settings.web_dir / "swagger"
    if swagger_dir.exists():
        app.mount("/swagger-assets", StaticFiles(directory=str(swagger_dir)), name="swagger")

        @app.get("/docs", include_in_schema=False, response_class=HTMLResponse)
        def swagger_ui() -> HTMLResponse:
            return get_swagger_ui_html(
                openapi_url=app.openapi_url,
                title=f"{app.title} — Swagger UI",
                swagger_js_url="/swagger-assets/swagger-ui-bundle.js",
                swagger_css_url="/swagger-assets/swagger-ui.css",
                swagger_favicon_url=SWAGGER_FAVICON,
                swagger_ui_parameters={
                    "deepLinking": True,
                    "displayRequestDuration": True,
                    "defaultModelsExpandDepth": 1,
                    "defaultModelExpandDepth": 2,
                    "docExpansion": "list",
                    "filter": True,
                    "showExtensions": True,
                    "tryItOutEnabled": True,
                },
            )

    web_dir = settings.web_dir
    if settings.serve_web and web_dir.exists():
        app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")

        @app.get("/", include_in_schema=False)
        def index() -> FileResponse:
            return FileResponse(web_dir / "index.html")

    @app.get(
        "/api/v1",
        tags=["System"],
        summary="API endpoint inventory",
        description=(
            "Quick map of every endpoint group. For the full interactive schema with "
            "request/response models and a live Try-it-out console, open `/docs`."
        ),
    )
    def api_info() -> dict[str, object]:
        return {
            "name": "Music Discovery Graph",
            "version": VERSION,
            "docs": "/docs",
            "openapi_schema": "/openapi.json",
            "endpoints": {
                "health": "/health",
                "songs": "/api/v1/songs",
                "upload_song": "POST /api/v1/songs",
                "song_detail": "/api/v1/songs/{song_id}",
                "song_audio": "PUT/GET/DELETE /api/v1/songs/{song_id}/audio",
                "delete_song": "DELETE /api/v1/songs/{song_id}",
                "recommendations": "/api/v1/recommendations",
                "playlists": "/api/v1/playlists",
                "playlist_detail": "GET /api/v1/playlists/{playlist_id}",
                "playlist_songs": "POST /api/v1/playlists/{playlist_id}/songs",
                "transition": "POST /api/v1/transitions",
                "transition_audio_by_songs": "GET /api/v1/transitions/audio",
                "transition_audio_by_id": "GET /api/v1/transitions/{transition_id}/audio",
                "analyze_audio": "POST /api/v1/audio/analyze",
                "get_audio_analysis": "GET /api/v1/audio/analyze/{song_id}",
                "audio_compatibility": "GET /api/v1/audio/analyze/{song_id}/compatibility/{other_song_id}",
                "transition_feedback": "POST /api/v1/transitions/{transition_id}/feedback",
                "get_transition_feedback": "GET /api/v1/transitions/{transition_id}/feedback",
                "mix_model_status": "GET /api/v1/mix-model/status",
                "train_mix_model": "POST /api/v1/mix-model/train",
                "mix_dataset_stats": "GET /api/v1/mix-model/dataset",
                "export_mix_dataset": "GET /api/v1/mix-model/dataset/export",
            },
            "data_source": DATA_SOURCE,
            "audio_analysis": AUDIO_ANALYSIS,
        }

    @app.get(
        "/health",
        tags=["System"],
        summary="Service health and catalog statistics",
        description="Returns service status, song counts, graph size, and data/analysis provenance.",
        response_model=HealthOut,
    )
    def health(request: Request) -> HealthOut:
        library: MusicLibrary = request.app.state.library
        stats = library.graph.stats
        return HealthOut(
            status="ok",
            songs=library.catalog.song_count,
            user_songs=library.user_song_count,
            graph_nodes=stats["nodes"],
            graph_edges=stats["edges"],
            data_source=DATA_SOURCE,
            audio_analysis=AUDIO_ANALYSIS,
        )

    @app.get(
        "/api/v1/songs",
        tags=["Songs"],
        summary="List catalog and uploaded songs",
        description="Returns all 200 original/public-domain catalog songs plus user-uploaded songs, with audio availability flags.",
        response_model=list[SongSummaryOut],
    )
    def list_songs(request: Request) -> list[SongSummaryOut]:
        library: MusicLibrary = request.app.state.library
        audio_ids = library.audio_song_ids
        return [
            song_summary(
                library.catalog,
                library.catalog.songs[song_id],
                audio_ids,
            )
            for song_id in sorted(library.catalog.songs)
        ]

    @app.get(
        "/api/v1/songs/{song_id}",
        tags=["Songs"],
        summary="Get song details",
        description="Returns full metadata, segments, and measured or user-provided feature values for one song.",
        response_model=SongDetailOut,
    )
    def get_song(song_id: str, request: Request) -> SongDetailOut:
        library: MusicLibrary = request.app.state.library
        if song_id not in library.catalog.songs:
            raise HTTPException(status_code=404, detail=f"Unknown song {song_id!r}")
        return song_detail(
            library.catalog,
            library.catalog.songs[song_id],
            library.audio_song_ids,
        )

    @app.post(
        "/api/v1/songs",
        tags=["Songs"],
        summary="Create a user song",
        description="Adds a song with user-supplied metadata to the library and graph; optionally attaches it to a playlist.",
        response_model=SongDetailOut,
        status_code=201,
    )
    def create_song(
        payload: SongCreateRequest,
        request: Request,
    ) -> SongDetailOut:
        library: MusicLibrary = request.app.state.library
        if payload.playlist_id and not library.has_playlist(payload.playlist_id):
            raise HTTPException(
                status_code=404,
                detail=f"Unknown playlist {payload.playlist_id!r}",
            )
        try:
            song = library.add_song(payload)
        except LibraryError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if payload.playlist_id:
            library.add_song_to_playlist(payload.playlist_id, song.song_id)
        return song_detail(
            library.catalog,
            song,
            library.audio_song_ids,
        )

    @app.put(
        "/api/v1/songs/{song_id}/audio",
        tags=["Song Audio"],
        summary="Upload an audio file for a song",
        description=(
            "Upload an MP3, WAV, FLAC, M4A, OGG, Opus, or WebM audio file using a "
            "multipart file picker. Stored locally; analyzed on demand by the DJ "
            "engine. Use the optional `filename` query parameter to override the "
            "stored file name."
        ),
        response_model=SongDetailOut,
    )
    async def upload_song_audio(
        request: Request,
        song_id: str,
        file: UploadFile = File(
            ...,
            description="Audio file to upload (MP3, WAV, FLAC, M4A, OGG, Opus, WebM).",
        ),
        filename: str = Query(
            default="",
            description="Original file name, used only for its extension.",
        ),
    ) -> SongDetailOut:
        library: MusicLibrary = request.app.state.library
        if song_id not in library.catalog.songs:
            raise HTTPException(status_code=404, detail=f"Unknown song {song_id!r}")

        limit = settings.max_audio_bytes

        # Read in chunks so large files never accumulate in memory.
        chunks = bytearray()
        while True:
            chunk = await file.read(65536)
            if not chunk:
                break
            chunks.extend(chunk)
            if len(chunks) > limit:
                raise HTTPException(
                    status_code=413,
                    detail=f"Audio file is larger than {limit // (1024 * 1024)} MB.",
                )

        data = bytes(chunks)
        if not data:
            raise HTTPException(status_code=400, detail="No audio data received.")

        # Prefer the explicit filename query parameter, then the uploaded file
        # name, then guess the extension from the content type.
        name = filename.strip() or file.filename or ""
        if not name:
            guessed = mimetypes.guess_extension(
                (file.content_type or "").split(";")[0].strip()
            )
            name = f"{song_id}{guessed or '.mp3'}"

        try:
            library.save_audio(song_id, name, data)
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except LibraryError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return song_detail(
            library.catalog,
            library.catalog.songs[song_id],
            library.audio_song_ids,
        )

    @app.get(
        "/api/v1/songs/{song_id}/audio",
        tags=["Song Audio"],
        summary="Stream an uploaded song's audio",
        description="Returns the stored audio file with its media type; supports browser Range requests.",
    )
    def get_song_audio(song_id: str, request: Request) -> FileResponse:
        library: MusicLibrary = request.app.state.library
        if song_id not in library.catalog.songs:
            raise HTTPException(status_code=404, detail=f"Unknown song {song_id!r}")
        path = library.audio_file(song_id)
        if path is None:
            raise HTTPException(
                status_code=404,
                detail=f"No audio uploaded for song {song_id!r}.",
            )
        media_type = (
            AUDIO_MEDIA_TYPES.get(path.suffix.lower())
            or mimetypes.guess_type(path.name)[0]
            or "application/octet-stream"
        )
        return FileResponse(path, media_type=media_type)

    @app.delete(
        "/api/v1/songs/{song_id}/audio",
        tags=["Song Audio"],
        summary="Delete a song's uploaded audio",
        description="Removes the stored audio file and its cached real-audio analysis.",
        response_model=SongDetailOut,
    )
    def delete_song_audio(song_id: str, request: Request) -> SongDetailOut:
        library: MusicLibrary = request.app.state.library
        if song_id not in library.catalog.songs:
            raise HTTPException(status_code=404, detail=f"Unknown song {song_id!r}")
        try:
            library.delete_audio(song_id)
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return song_detail(
            library.catalog,
            library.catalog.songs[song_id],
            library.audio_song_ids,
        )

    @app.delete(
        "/api/v1/songs/{song_id}",
        tags=["Songs"],
        summary="Delete a song and all of its associated data",
        description=(
            "Removes the song from the catalog, the recommendation graph, all "
            "playlists, its locally stored audio file, its cached audio analysis, "
            "and any transition feedback that references it. Returns a confirmation "
            "object with the deleted song's id and title."
        ),
        response_model=dict[str, object],
    )
    def delete_song(song_id: str, request: Request) -> dict[str, object]:
        library: MusicLibrary = request.app.state.library
        try:
            return library.delete_song(song_id)
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # ------------------------------------------------------------------
    # DJ Set bulk upload
    # ------------------------------------------------------------------

    async def _stream_request_body(request: Request, limit: int) -> tuple[Path, int]:
        """Stream the request body to a temp file, enforcing ``limit`` bytes.

        Returns ``(path, size_bytes)``. The caller removes/moves the temp file.
        No multipart parsing is used, so ``python-multipart`` is not required.
        """

        temp_fd, tmp_name = tempfile.mkstemp(prefix="djset_", suffix=".part")
        os.close(temp_fd)
        temp_path = Path(tmp_name)
        total = 0
        try:
            with temp_path.open("wb") as out:
                async for chunk in request.stream():
                    total += len(chunk)
                    if total > limit:
                        raise HTTPException(
                            status_code=413,
                            detail=(
                                f"Audio file is larger than "
                                f"{limit // (1024 * 1024)} MB."
                            ),
                        )
                    out.write(chunk)
        except HTTPException:
            temp_path.unlink(missing_ok=True)
            raise
        except Exception:
            temp_path.unlink(missing_ok=True)
            raise
        return temp_path, total

    def _analysis_out(analysis) -> dict | None:
        if analysis is None:
            return None
        return {
            "bpm": analysis.bpm,
            "key_camelot": analysis.key_camelot,
            "key_confidence": analysis.key_confidence,
            "loudness_lufs": analysis.loudness_lufs,
            "duration_sec": analysis.duration_sec,
        }

    async def _store_one_dj_set_track(library, temp_path: Path, filename: str, analyze: bool) -> dict:
        name = filename or "untitled"
        title = Path(name).stem or "Untitled track"
        try:
            song = library.add_song(
                SongCreateRequest(
                    title=title,
                    singer=DJ_SET_SINGER,
                    genres=[DJ_SET_GENRE],
                    duration_sec=210,
                )
            )
            saved = library.save_audio_streamed(song.song_id, name, temp_path)
            analysis = None
            if analyze:
                analysis = library.dj.analyze(song.song_id, saved, force=True)
            return {
                "filename": name,
                "song_id": song.song_id,
                "title": song.title,
                "size_bytes": saved.stat().st_size,
                "audio_url": f"/api/v1/songs/{song.song_id}/audio",
                "analysis": _analysis_out(analysis),
                "status": "ok",
            }
        finally:
            temp_path.unlink(missing_ok=True)

    async def _store_dj_set_zip(library, temp_path: Path, filename: str, analyze: bool) -> dict:
        tracks: list[dict] = []
        try:
            with zipfile.ZipFile(temp_path) as archive:
                for member in archive.infolist():
                    if member.is_dir():
                        continue
                    suffix = Path(member.filename).suffix.lower()
                    if suffix not in AUDIO_EXTENSIONS_LOWER:
                        continue
                    member_name = Path(member.filename).name
                    fd, tmp_name = tempfile.mkstemp(
                        prefix="djset_zip_", suffix=suffix
                    )
                    member_path = Path(tmp_name)
                    with os.fdopen(fd, "wb") as out:
                        with archive.open(member) as src:
                            shutil.copyfileobj(src, out)
                    try:
                        song = library.add_song(
                            SongCreateRequest(
                                title=member_name,
                                singer=DJ_SET_SINGER,
                                genres=[DJ_SET_GENRE],
                                duration_sec=210,
                            )
                        )
                        saved = library.save_audio_streamed(
                            song.song_id, member_name, member_path
                        )
                        analysis = None
                        if analyze:
                            analysis = library.dj.analyze(song.song_id, saved, force=True)
                        tracks.append(
                            {
                                "filename": member_name,
                                "song_id": song.song_id,
                                "title": song.title,
                                "size_bytes": saved.stat().st_size,
                                "audio_url": f"/api/v1/songs/{song.song_id}/audio",
                                "analysis": _analysis_out(analysis),
                                "status": "ok",
                            }
                        )
                    finally:
                        member_path.unlink(missing_ok=True)
        finally:
            temp_path.unlink(missing_ok=True)
        return {
            "filename": filename,
            "status": "ok",
            "tracks": tracks,
        }

    @app.post(
        "/api/v1/dj-set/upload",
        tags=["DJ Set"],
        summary="Stream one audio file or a ZIP archive for a DJ set",
        description=(
            "Stream one audio file or a ZIP archive as the raw request body (named "
            "with the ``filename`` query parameter). Each track becomes a playable "
            "song in the catalog and can be analyzed and mixed in the DJ Mix tab. "
            "Set ``analyze=true`` to measure BPM, key and energy on each track. "
            "Upload many files by sending several requests, or pack them into one .zip."
        ),
    )
    async def dj_set_upload(
        request: Request,
        filename: str = Query(
            default="upload",
            description="Original file name, used for its extension and track title.",
        ),
        analyze: bool = Query(
            False, description="Measure BPM, key and energy on each track after storing."
        ),
    ) -> dict:
        library: MusicLibrary = request.app.state.library
        temp_path, size = await _stream_request_body(request, DJ_SET_MAX_BYTES)
        try:
            suffix = Path(filename).suffix.lower()
            if suffix == ".zip":
                outcome = await _store_dj_set_zip(library, temp_path, filename, analyze=analyze)
                results = outcome.get("tracks", [])
                uploaded = len(results)
            else:
                outcome = await _store_one_dj_set_track(library, temp_path, filename, analyze=analyze)
                results = [outcome] if outcome.get("status") == "ok" else [outcome]
                uploaded = 1 if outcome.get("status") == "ok" else 0
            return {
                "uploaded": uploaded,
                "total": len(results),
                "results": results,
                "size_bytes": size,
                "audio_dir": str(library.settings.audio_dir),
            }
        finally:
            temp_path.unlink(missing_ok=True)

    @app.post(
        "/api/v1/recommendations",
        tags=["Recommendations"],
        summary="Score recommendations from a seed song",
        description=(
            "Runs the NetworkX recommendation graph with optional preferences, intent profile, "
            "and weight overrides. Uses catalog features measured from synthesized audio (or user-provided metadata for uploads)."
        ),
        response_model=RecommendationResponse,
    )
    def recommend(
        payload: RecommendationRequest,
        request: Request,
    ) -> RecommendationResponse:
        library: MusicLibrary = request.app.state.library
        catalog = library.catalog
        if payload.song_id not in catalog.songs:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown song {payload.song_id!r}",
            )

        # Resolve playlist if specified.
        playlist_song_ids: set[str] | None = None
        if payload.playlist_id is not None:
            if not library.has_playlist(payload.playlist_id):
                raise HTTPException(
                    status_code=404,
                    detail=f"Unknown playlist {payload.playlist_id!r}",
                )
            playlist_record = library.get_playlist(payload.playlist_id)
            playlist_song_ids = set(playlist_record.song_ids)

        result = library.engine.recommend(
            seed_id=payload.song_id,
            preferences=payload.preferences,
            limit=payload.limit,
            weights_override=payload.weights,
            playlist_song_ids=playlist_song_ids,
        )

        embeddings = (
            "available"
            if any(song.features.embedding for song in catalog.songs.values())
            else "not_used"
        )
        return RecommendationResponse(
            seed=song_summary(catalog, result.seed, library.audio_song_ids),
            preferences=payload.preferences,
            weights_used=result.weights,
            recommendations=[
                recommendation_out(
                    catalog,
                    recommendation,
                    library.audio_song_ids,
                )
                for recommendation in result.recommendations
            ],
            meta=MetaOut(
                data_source=DATA_SOURCE,
                audio_analysis=AUDIO_ANALYSIS,
                embeddings=embeddings,
                candidate_count=result.candidate_count,
                intent_profile=result.intent_profile,
                scoring_version=VERSION,
            ),
        )


    @app.post(
        "/api/v1/transitions",
        tags=["DJ Transitions"],
        summary="Plan and optionally render a DJ transition",
        description=(
            "Measures uploaded audio when available, validates a candidate transition plan, "
            "and renders a real WAV/FLAC file with equal-power crossfade and phase-vocoder "
            "tempo alignment. `decision_source` is `ml_model` or `rule_based_fallback`."
        ),
        response_model=TransitionPlanOut,
    )
    def create_transition(payload: TransitionRequest, request: Request) -> TransitionPlanOut:
        library: MusicLibrary = request.app.state.library
        try:
            if payload.render:
                plan, output = library.render_transition(payload.from_song_id, payload.to_song_id)
                transition_id = output.stem
                audio_url = library.transition_audio_url(transition_id)
                rendered = True
            else:
                plan = library.plan_transition(payload.from_song_id, payload.to_song_id)
                transition_id = library._transition_key(payload.from_song_id, payload.to_song_id, plan)
                existing = library.transition_file(transition_id)
                audio_url = library.transition_audio_url(transition_id) if existing else None
                rendered = existing is not None
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except LibraryError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Transition render failed: {exc}") from exc

        return TransitionPlanOut(
            **plan.to_dict(),
            rendered=rendered,
            audio_url=audio_url,
            transition_id=transition_id,
            from_analysis=_analysis_summary(library.get_analysis(payload.from_song_id)),
            to_analysis=_analysis_summary(library.get_analysis(payload.to_song_id)),
            compatibility_analysis=_compatibility_out(
                library.compatibility(payload.from_song_id, payload.to_song_id)
            ),
        )

    @app.post(
        "/api/v1/audio/analyze",
        tags=["DJ Audio Analysis"],
        summary="Measure uploaded audio with Librosa",
        description=(
            "Decodes the stored audio file and measures BPM, beat grid/confidence, Camelot key, "
            "chroma, MFCC, spectral and RMS descriptors, loudness, intro/middle/outro segments, "
            "and band-energy vocal-activity estimates. Unreliable fields are `null` with warnings."
        ),
        response_model=AudioAnalysisSummaryOut,
    )
    def analyze_audio(payload: AudioAnalysisRequest, request: Request) -> AudioAnalysisSummaryOut:
        library: MusicLibrary = request.app.state.library
        try:
            analysis = library.analyze_song(payload.song_id, force=payload.force)
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except LibraryError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if analysis is None:
            raise HTTPException(
                status_code=400,
                detail=f"No readable uploaded audio stored for song {payload.song_id!r}.",
            )
        summary = _analysis_summary(analysis)
        assert summary is not None
        return summary

    @app.get(
        "/api/v1/audio/analyze/{song_id}",
        tags=["DJ Audio Analysis"],
        summary="Get cached audio analysis for a song",
        description="Returns the cached real-audio measurement produced by `POST /api/v1/audio/analyze`.",
        response_model=AudioAnalysisSummaryOut,
    )
    def get_audio_analysis(song_id: str, request: Request) -> AudioAnalysisSummaryOut:
        library: MusicLibrary = request.app.state.library
        if song_id not in library.catalog.songs:
            raise HTTPException(status_code=404, detail=f"Unknown song {song_id!r}")
        summary = _analysis_summary(library.get_analysis(song_id))
        if summary is None:
            raise HTTPException(
                status_code=404,
                detail=f"No audio analysis cached for song {song_id!r}; run POST /api/v1/audio/analyze.",
            )
        return summary

    @app.get(
        "/api/v1/audio/analyze/{song_id}/compatibility/{other_song_id}",
        tags=["DJ Audio Analysis"],
        summary="Measure outro-to-intro compatibility between two songs",
        description=(
            "Compares measured outro and intro segments (tempo, key, chroma, energy, vocal "
            "likelihood, spectral profile). Requires real audio analysis for both songs."
        ),
        response_model=CompatibilityOut,
    )
    def get_compatibility(song_id: str, other_song_id: str, request: Request) -> CompatibilityOut:
        library: MusicLibrary = request.app.state.library
        try:
            compat = library.compatibility(song_id, other_song_id)
        except (NotFoundError, LibraryError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if compat is None:
            raise HTTPException(
                status_code=400,
                detail="Real audio compatibility requires readable uploaded audio for both songs.",
            )
        return CompatibilityOut(**compat.to_dict())

    @app.post(
        "/api/v1/transitions/{transition_id}/feedback",
        tags=["DJ Feedback"],
        summary="Submit real user feedback for a transition",
        description=(
            "Stores overall quality, smoothness, beat alignment, energy progression, vocal clash, "
            "and would-use ratings in SQLite. Only real-audio transitions are valid ML training labels."
        ),
        response_model=FeedbackOut,
        status_code=201,
    )
    def submit_transition_feedback(
        transition_id: str, payload: FeedbackIn, request: Request
    ) -> FeedbackOut:
        library: MusicLibrary = request.app.state.library
        try:
            record = library.dj.add_feedback(transition_id, payload.model_dump())
        except MixModelError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return FeedbackOut(**record)

    @app.get(
        "/api/v1/transitions/{transition_id}/feedback",
        tags=["DJ Feedback"],
        summary="Get stored feedback for a transition",
        description="Retrieves the feedback record previously submitted for `transition_id`.",
        response_model=FeedbackOut,
    )
    def get_transition_feedback(transition_id: str, request: Request) -> FeedbackOut:
        library: MusicLibrary = request.app.state.library
        record = library.dj.feedback_store.get_feedback(transition_id)
        if record is None:
            raise HTTPException(
                status_code=404,
                detail=f"No feedback recorded for transition {transition_id!r}",
            )
        return FeedbackOut(**record)

    @app.get(
        "/api/v1/mix-model/status",
        tags=["DJ ML Training"],
        summary="Get ML model and fallback status",
        description=(
            "Reports the active decision source (`ml_model` or `rule_based_fallback`), "
            "feedback dataset counts, feature count, and latest training/validation metrics."
        ),
        response_model=ModelStatusOut,
    )
    def mix_model_status(request: Request) -> ModelStatusOut:
        library: MusicLibrary = request.app.state.library
        return ModelStatusOut(**library.dj.status())

    @app.post(
        "/api/v1/mix-model/train",
        tags=["DJ ML Training"],
        summary="Train a versioned ML mixing model",
        description=(
            "Trains a Scikit-learn model on validated real-audio user feedback using a "
            "train/validation split; returns MAE/RMSE/R2/accuracy/balanced accuracy/F1. "
            "Requires at least 12 valid examples; rule-based fallback stays active until metrics pass."
        ),
        response_model=TrainingResultOut,
    )
    def train_mix_model(request: Request) -> TrainingResultOut:
        library: MusicLibrary = request.app.state.library
        try:
            result = library.dj.train()
        except MixModelError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return TrainingResultOut(**result)

    @app.get(
        "/api/v1/mix-model/dataset",
        tags=["DJ ML Training"],
        summary="Get feedback dataset statistics",
        description="Reports total, valid, and rejected feedback rows and their real-audio provenance.",
        response_model=DatasetStatsOut,
    )
    def mix_dataset_stats(request: Request) -> DatasetStatsOut:
        library: MusicLibrary = request.app.state.library
        return DatasetStatsOut(**library.dj.dataset_stats())

    @app.get(
        "/api/v1/mix-model/dataset/export",
        tags=["DJ ML Training"],
        summary="Export the feedback training dataset as CSV",
        description="Downloads validated user-labeled feedback with its 104-dimensional measured feature row.",
    )
    def export_mix_dataset(request: Request) -> Response:
        library: MusicLibrary = request.app.state.library
        csv_text = library.dj.export_csv()
        return Response(
            content=csv_text,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="mix_training_dataset.csv"'},
        )

    @app.get(
        "/api/v1/transitions/audio",
        tags=["DJ Transitions"],
        summary="Stream a transition by song pair",
        description="Finds or renders the transition between `from_song_id` and `to_song_id` and streams its WAV/FLAC file.",
    )
    def get_transition_audio(
        request: Request,
        from_song_id: str = Query(..., min_length=1),
        to_song_id: str = Query(..., min_length=1),
    ) -> FileResponse:
        library: MusicLibrary = request.app.state.library
        try:
            plan = library.plan_transition(from_song_id, to_song_id)
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        transition_id = library._transition_key(from_song_id, to_song_id, plan)
        path = library.transition_file(transition_id)
        if path is None:
            try:
                _, path = library.render_transition(from_song_id, to_song_id)
            except NotFoundError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except LibraryError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"Transition render failed: {exc}") from exc
        media_type = AUDIO_MEDIA_TYPES.get(path.suffix.lower(), "application/octet-stream")
        return FileResponse(path, media_type=media_type, filename=path.name)

    @app.get(
        "/api/v1/transitions/{transition_id}/audio",
        tags=["DJ Transitions"],
        summary="Stream a rendered transition by ID",
        description="Streams the previously rendered WAV/FLAC transition identified by `transition_id`.",
    )
    def get_transition_audio_by_id(transition_id: str, request: Request) -> FileResponse:
        library: MusicLibrary = request.app.state.library
        path = library.transition_file(transition_id)
        if path is None:
            raise HTTPException(status_code=404, detail=f"Unknown transition {transition_id!r}")
        media_type = AUDIO_MEDIA_TYPES.get(path.suffix.lower(), "application/octet-stream")
        return FileResponse(path, media_type=media_type, filename=path.name)

    @app.get(
        "/api/v1/playlists",
        tags=["Playlists"],
        summary="List playlists",
        description="Returns all playlists with their song references and audio availability.",
        response_model=list[PlaylistOut],
    )
    def list_playlists(request: Request) -> list[PlaylistOut]:
        library: MusicLibrary = request.app.state.library
        return [
            playlist_out(library.catalog, record, library.audio_song_ids)
            for record in library.list_playlists()
        ]

    @app.post(
        "/api/v1/playlists",
        tags=["Playlists"],
        summary="Create a playlist",
        description="Creates a new empty playlist and returns its record.",
        response_model=PlaylistOut,
        status_code=201,
    )
    def create_playlist(
        payload: PlaylistCreateRequest,
        request: Request,
    ) -> PlaylistOut:
        library: MusicLibrary = request.app.state.library
        try:
            record = library.create_playlist(payload.name)
        except LibraryError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return playlist_out(library.catalog, record, library.audio_song_ids)

    @app.get(
        "/api/v1/playlists/{playlist_id}",
        tags=["Playlists"],
        summary="Get a playlist",
        description="Returns one playlist and its song list.",
        response_model=PlaylistOut,
    )
    def get_playlist(playlist_id: str, request: Request) -> PlaylistOut:
        library: MusicLibrary = request.app.state.library
        try:
            record = library.get_playlist(playlist_id)
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return playlist_out(library.catalog, record, library.audio_song_ids)

    @app.post(
        "/api/v1/playlists/{playlist_id}/songs",
        tags=["Playlists"],
        summary="Add a song to a playlist",
        description="Appends an existing catalog or uploaded song to the specified playlist.",
        response_model=PlaylistOut,
    )
    def add_song_to_playlist(
        playlist_id: str,
        payload: PlaylistAddSongRequest,
        request: Request,
    ) -> PlaylistOut:
        library: MusicLibrary = request.app.state.library
        try:
            record = library.add_song_to_playlist(playlist_id, payload.song_id)
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return playlist_out(library.catalog, record, library.audio_song_ids)

    return app


app = create_app()
