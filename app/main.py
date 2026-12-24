"""FastAPI application for the Music Discovery Graph prototype."""

from __future__ import annotations

import mimetypes
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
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
        title="Music Discovery Graph",
        version=VERSION,
        description=(
            "Graph-based music recommendation prototype combining "
            "NetworkX relationships with segment-level audio compatibility. "
            "All sample metadata and audio features are synthetic; uploaded "
            "songs store user-provided metadata and are never audio-analyzed."
        ),
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    web_dir = settings.web_dir
    if settings.serve_web and web_dir.exists():
        app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")

        @app.get("/", include_in_schema=False)
        def index() -> FileResponse:
            return FileResponse(web_dir / "index.html")

    @app.get("/api/v1", include_in_schema=False)
    def api_info() -> dict[str, object]:
        return {
            "name": "Music Discovery Graph",
            "version": VERSION,
            "docs": "/docs",
            "endpoints": {
                "health": "/health",
                "songs": "/api/v1/songs",
                "upload_song": "POST /api/v1/songs",
                "song_detail": "/api/v1/songs/{song_id}",
                "song_audio": "PUT/GET/DELETE /api/v1/songs/{song_id}/audio",
                "recommendations": "/api/v1/recommendations",
                "playlists": "/api/v1/playlists",
                "transition": "POST/GET /api/v1/transitions",
                "analyze_audio": "POST /api/v1/audio/analyze",
                "transition_feedback": "POST /api/v1/transitions/{transition_id}/feedback",
                "mix_model_status": "GET /api/v1/mix-model/status",
                "train_mix_model": "POST /api/v1/mix-model/train",
            },
            "data_source": DATA_SOURCE,
            "audio_analysis": AUDIO_ANALYSIS,
        }

    @app.get("/health", response_model=HealthOut)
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

    @app.get("/api/v1/songs", response_model=list[SongSummaryOut])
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

    @app.get("/api/v1/songs/{song_id}", response_model=SongDetailOut)
    def get_song(song_id: str, request: Request) -> SongDetailOut:
        library: MusicLibrary = request.app.state.library
        if song_id not in library.catalog.songs:
            raise HTTPException(status_code=404, detail=f"Unknown song {song_id!r}")
        return song_detail(
            library.catalog,
            library.catalog.songs[song_id],
            library.audio_song_ids,
        )

    @app.post("/api/v1/songs", response_model=SongDetailOut, status_code=201)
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

    @app.put("/api/v1/songs/{song_id}/audio", response_model=SongDetailOut)
    async def upload_song_audio(
        song_id: str,
        request: Request,
        filename: str = Query(
            default="",
            description="Original file name, used only for its extension.",
        ),
    ) -> SongDetailOut:
        library: MusicLibrary = request.app.state.library
        if song_id not in library.catalog.songs:
            raise HTTPException(status_code=404, detail=f"Unknown song {song_id!r}")

        limit = settings.max_audio_bytes
        declared = request.headers.get("content-length")
        if declared:
            try:
                declared_bytes = int(declared)
            except ValueError as exc:
                raise HTTPException(
                    status_code=400, detail="Invalid Content-Length header"
                ) from exc
            if declared_bytes > limit:
                raise HTTPException(
                    status_code=413,
                    detail=f"Audio file is larger than {limit // (1024 * 1024)} MB.",
                )

        chunks = bytearray()
        async for chunk in request.stream():
            chunks.extend(chunk)
            if len(chunks) > limit:
                raise HTTPException(
                    status_code=413,
                    detail=f"Audio file is larger than {limit // (1024 * 1024)} MB.",
                )

        if not chunks:
            raise HTTPException(status_code=400, detail="No audio data received.")

        name = filename.strip()
        if not name:
            guessed = mimetypes.guess_extension(
                (request.headers.get("content-type") or "").split(";")[0].strip()
            )
            name = f"{song_id}{guessed or '.mp3'}"

        try:
            library.save_audio(song_id, name, bytes(chunks))
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except LibraryError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return song_detail(
            library.catalog,
            library.catalog.songs[song_id],
            library.audio_song_ids,
        )

    @app.get("/api/v1/songs/{song_id}/audio")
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

    @app.delete("/api/v1/songs/{song_id}/audio", response_model=SongDetailOut)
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

    @app.post(
        "/api/v1/recommendations",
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

        result = library.engine.recommend(
            seed_id=payload.song_id,
            preferences=payload.preferences,
            limit=payload.limit,
            weights_override=payload.weights,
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


    @app.post("/api/v1/transitions", response_model=TransitionPlanOut)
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

    @app.post("/api/v1/audio/analyze", response_model=AudioAnalysisSummaryOut)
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

    @app.get("/api/v1/audio/analyze/{song_id}", response_model=AudioAnalysisSummaryOut)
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

    @app.get("/api/v1/transitions/{transition_id}/feedback", response_model=FeedbackOut)
    def get_transition_feedback(transition_id: str, request: Request) -> FeedbackOut:
        library: MusicLibrary = request.app.state.library
        record = library.dj.feedback_store.get_feedback(transition_id)
        if record is None:
            raise HTTPException(
                status_code=404,
                detail=f"No feedback recorded for transition {transition_id!r}",
            )
        return FeedbackOut(**record)

    @app.get("/api/v1/mix-model/status", response_model=ModelStatusOut)
    def mix_model_status(request: Request) -> ModelStatusOut:
        library: MusicLibrary = request.app.state.library
        return ModelStatusOut(**library.dj.status())

    @app.post("/api/v1/mix-model/train", response_model=TrainingResultOut)
    def train_mix_model(request: Request) -> TrainingResultOut:
        library: MusicLibrary = request.app.state.library
        try:
            result = library.dj.train()
        except MixModelError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return TrainingResultOut(**result)

    @app.get("/api/v1/mix-model/dataset", response_model=DatasetStatsOut)
    def mix_dataset_stats(request: Request) -> DatasetStatsOut:
        library: MusicLibrary = request.app.state.library
        return DatasetStatsOut(**library.dj.dataset_stats())

    @app.get("/api/v1/mix-model/dataset/export")
    def export_mix_dataset(request: Request) -> Response:
        library: MusicLibrary = request.app.state.library
        csv_text = library.dj.export_csv()
        return Response(
            content=csv_text,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="mix_training_dataset.csv"'},
        )

    @app.get("/api/v1/transitions/audio")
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

    @app.get("/api/v1/transitions/{transition_id}/audio")
    def get_transition_audio_by_id(transition_id: str, request: Request) -> FileResponse:
        library: MusicLibrary = request.app.state.library
        path = library.transition_file(transition_id)
        if path is None:
            raise HTTPException(status_code=404, detail=f"Unknown transition {transition_id!r}")
        media_type = AUDIO_MEDIA_TYPES.get(path.suffix.lower(), "application/octet-stream")
        return FileResponse(path, media_type=media_type, filename=path.name)
    @app.get("/api/v1/playlists", response_model=list[PlaylistOut])
    def list_playlists(request: Request) -> list[PlaylistOut]:
        library: MusicLibrary = request.app.state.library
        return [
            playlist_out(library.catalog, record, library.audio_song_ids)
            for record in library.list_playlists()
        ]

    @app.post("/api/v1/playlists", response_model=PlaylistOut, status_code=201)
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

    @app.get("/api/v1/playlists/{playlist_id}", response_model=PlaylistOut)
    def get_playlist(playlist_id: str, request: Request) -> PlaylistOut:
        library: MusicLibrary = request.app.state.library
        try:
            record = library.get_playlist(playlist_id)
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return playlist_out(library.catalog, record, library.audio_song_ids)

    @app.post(
        "/api/v1/playlists/{playlist_id}/songs",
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
