"""Map domain objects onto API response schemas."""

from __future__ import annotations

from app.models import MusicCatalog, Song
from app.recommendation_engine import Recommendation
from app.schemas import (
    ExplanationFactorOut,
    ExplanationOut,
    KeyOut,
    PlaylistOut,
    RecommendationOut,
    SegmentOut,
    SegmentsOut,
    SongDetailOut,
    SongSummaryOut,
)


def key_out(key) -> KeyOut | None:
    if key is None:
        return None
    return KeyOut(tonic=key.tonic, mode=key.mode, camelot=key.camelot)


def segment_out(segment) -> SegmentOut:
    return SegmentOut(
        bpm=segment.bpm,
        energy=segment.energy,
        danceability=segment.danceability,
        valence=segment.valence,
        acousticness=segment.acousticness,
        instrumentalness=segment.instrumentalness,
        key=key_out(segment.key),
        instruments=segment.instruments,
        embedding_available=segment.embedding is not None,
    )


def _audio_fields(song_id: str, audio_ids: frozenset[str] | set[str]) -> dict[str, object]:
    if song_id in audio_ids:
        return {"has_audio": True, "audio_url": f"/api/v1/songs/{song_id}/audio"}
    return {"has_audio": False, "audio_url": None}


def song_summary(
    catalog: MusicCatalog,
    song: Song,
    audio_ids: frozenset[str] | set[str] = frozenset(),
) -> SongSummaryOut:
    return SongSummaryOut(
        song_id=song.song_id,
        title=song.title,
        artist=catalog.artist_name(song.artist_id),
        album=catalog.album_title(song.album_id),
        genres=catalog.genre_names(song.genre_ids),
        bpm=song.features.bpm,
        energy=song.features.energy,
        key=key_out(song.features.key),
        source=song.source,
        **_audio_fields(song.song_id, audio_ids),
    )


def song_detail(
    catalog: MusicCatalog,
    song: Song,
    audio_ids: frozenset[str] | set[str] = frozenset(),
) -> SongDetailOut:
    return SongDetailOut(
        **song_summary(catalog, song, audio_ids).model_dump(),
        artist_id=song.artist_id,
        album_id=song.album_id,
        label=catalog.label_name(song.label_id),
        producers=catalog.producer_names(song.producer_ids),
        duration_sec=song.duration_sec,
        danceability=song.features.danceability,
        valence=song.features.valence,
        acousticness=song.features.acousticness,
        instrumentalness=song.features.instrumentalness,
        instruments=song.features.instruments,
        segments=SegmentsOut(
            intro=segment_out(song.segments.intro),
            middle=segment_out(song.segments.middle),
            outro=segment_out(song.segments.outro),
        ),
    )


def explanation_out(recommendation: Recommendation) -> ExplanationOut:
    explanation = recommendation.explanation
    return ExplanationOut(
        summary=explanation.summary,
        factors=[
            ExplanationFactorOut(
                name=factor.name,
                score=round(factor.score, 4),
                detail=factor.detail,
            )
            for factor in explanation.factors
        ],
        caveats=explanation.caveats,
    )


def recommendation_out(
    catalog: MusicCatalog,
    recommendation: Recommendation,
    audio_ids: frozenset[str] | set[str] = frozenset(),
) -> RecommendationOut:
    song = recommendation.song
    return RecommendationOut(
        rank=recommendation.rank,
        song_id=song.song_id,
        title=song.title,
        artist=catalog.artist_name(song.artist_id),
        album=catalog.album_title(song.album_id),
        final_score=recommendation.final_score,
        graph_score=recommendation.graph_score,
        transition_score=recommendation.transition_score,
        musical_similarity_score=recommendation.musical_similarity_score,
        instrument_score=recommendation.instrument_score,
        novelty_score=recommendation.novelty_score,
        preference_score=recommendation.preference_score,
        explanation=explanation_out(recommendation),
        **_audio_fields(song.song_id, audio_ids),
    )


def playlist_out(
    catalog: MusicCatalog,
    record,
    audio_ids: frozenset[str] | set[str] = frozenset(),
) -> PlaylistOut:
    songs = [
        song_summary(catalog, catalog.songs[song_id], audio_ids)
        for song_id in record.song_ids
        if song_id in catalog.songs
    ]
    return PlaylistOut(
        playlist_id=record.playlist_id,
        name=record.name,
        song_ids=list(record.song_ids),
        songs=songs,
        created_at=record.created_at,
    )
