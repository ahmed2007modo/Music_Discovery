"""Tests for uploaded audio files: storage, playback and limits.

The file is stored verbatim for playback. Nothing here asserts that any audio
feature is measured - the engine still scores the typed-in metadata only.
"""

from __future__ import annotations

from dataclasses import replace

from fastapi.testclient import TestClient

from app.config import SETTINGS
from app.main import create_app


def upload_song(client, **overrides):
    payload = {
        "title": "Stored Signal",
        "singer": "Audio Test",
        "genres": ["synthpop"],
    }
    payload.update(overrides)
    response = client.post("/api/v1/songs", json=payload)
    assert response.status_code == 201
    return response.json()


def put_audio(client, song_id, data=b"ID3-fake-mp3-bytes", filename="track.mp3"):
    return client.put(
        f"/api/v1/songs/{song_id}/audio",
        params={"filename": filename},
        files={"file": (filename, data, "audio/mpeg")},
    )


def test_upload_song_with_audio_then_stream_it(client, app_settings):
    song = upload_song(client)
    assert song["has_audio"] is False
    assert song["audio_url"] is None

    payload = b"ID3\x03\x00\x00\x00fake-mp3-body"
    response = put_audio(client, song["song_id"], payload)
    assert response.status_code == 200
    stored = response.json()
    assert stored["has_audio"] is True
    assert stored["audio_url"] == f"/api/v1/songs/{song['song_id']}/audio"

    path = app_settings.audio_dir / f"{song['song_id']}.mp3"
    assert path.exists()
    assert path.read_bytes() == payload

    streamed = client.get(stored["audio_url"])
    assert streamed.status_code == 200
    assert streamed.content == payload
    assert streamed.headers["content-type"].startswith("audio/mpeg")

    # Listing and detail both advertise the audio.
    listing = client.get("/api/v1/songs").json()
    entry = next(item for item in listing if item["song_id"] == song["song_id"])
    assert entry["has_audio"] is True
    assert entry["audio_url"] == stored["audio_url"]

    detail = client.get(f"/api/v1/songs/{song['song_id']}").json()
    assert detail["has_audio"] is True

    # Synthetic songs have no uploaded audio.
    sample = next(item for item in listing if item["song_id"] == "s003")
    assert sample["has_audio"] is False
    assert client.get("/api/v1/songs/s003/audio").status_code == 404


def test_replacing_audio_removes_the_previous_file(client, app_settings):
    song = upload_song(client)
    song_id = song["song_id"]

    assert put_audio(client, song_id, b"first", "first.mp3").status_code == 200
    first = app_settings.audio_dir / f"{song_id}.mp3"
    assert first.exists()

    assert put_audio(client, song_id, b"second", "second.wav").status_code == 200
    second = app_settings.audio_dir / f"{song_id}.wav"
    assert second.exists()
    assert not first.exists()

    response = client.get(f"/api/v1/songs/{song_id}/audio")
    assert response.content == b"second"
    assert response.headers["content-type"].startswith("audio/") or \
        response.headers["content-type"].startswith("audio/x-wav")


def test_audio_filename_can_be_inferred_from_content_type(client, app_settings):
    song = upload_song(client)
    response = client.put(
        f"/api/v1/songs/{song['song_id']}/audio",
        files={"file": ("track.wav", b"wav-bytes", "audio/wav")},
    )
    assert response.status_code == 200
    assert (app_settings.audio_dir / f"{song['song_id']}.wav").exists()


def test_audio_upload_validation(client, app_settings):
    song = upload_song(client)
    song_id = song["song_id"]

    assert put_audio(client, "s999", b"x").status_code == 404
    assert put_audio(client, song_id, b"x", "cover.txt").status_code == 400
    assert put_audio(client, song_id, b"x", "noextension").status_code == 400
    assert put_audio(client, song_id, b"").status_code == 400
    assert client.get("/api/v1/songs/s999/audio").status_code == 404
    assert client.delete("/api/v1/songs/s999/audio").status_code == 404

    # Nothing was written by the rejected attempts.
    assert not app_settings.audio_dir.exists() or not any(
        app_settings.audio_dir.iterdir()
    )


def test_audio_size_limit(tmp_path):
    settings = replace(SETTINGS, user_data_dir=tmp_path, max_audio_bytes=16)
    with TestClient(create_app(settings)) as client:
        song = upload_song(client)
        too_big = put_audio(client, song["song_id"], b"x" * 17)
        assert too_big.status_code == 413
        assert "larger than" in too_big.json()["detail"]

        exact = put_audio(client, song["song_id"], b"x" * 16)
        assert exact.status_code == 200


def test_audio_survives_restart(app_settings):
    with TestClient(create_app(app_settings)) as first:
        song = upload_song(first)
        assert put_audio(first, song["song_id"], b"persisted").status_code == 200

    with TestClient(create_app(app_settings)) as second:
        listing = second.get("/api/v1/songs").json()
        entry = next(item for item in listing if item["song_id"] == "u001")
        assert entry["has_audio"] is True
        assert second.get("/api/v1/songs/u001/audio").content == b"persisted"


def test_delete_audio(client, app_settings):
    song = upload_song(client)
    song_id = song["song_id"]
    assert put_audio(client, song_id, b"bye").status_code == 200

    deleted = client.delete(f"/api/v1/songs/{song_id}/audio")
    assert deleted.status_code == 200
    assert deleted.json()["has_audio"] is False
    assert client.get(f"/api/v1/songs/{song_id}/audio").status_code == 404
    assert client.delete(f"/api/v1/songs/{song_id}/audio").status_code == 404
    assert not (app_settings.audio_dir / f"{song_id}.mp3").exists()


def test_audio_scan_ignores_orphans_and_unknown_types(app_settings):
    song_data_dir = app_settings.audio_dir
    song_data_dir.mkdir(parents=True, exist_ok=True)
    (song_data_dir / "u999.mp3").write_bytes(b"orphan without a song")
    (song_data_dir / "s001.txt").write_bytes(b"not audio")

    with TestClient(create_app(app_settings)) as client:
        listing = client.get("/api/v1/songs").json()
        assert all(item["has_audio"] is False for item in listing)
        assert client.get("/api/v1/songs/u999/audio").status_code == 404


def test_uploaded_audio_surfaces_in_recommendations(client):
    song = upload_song(client, singer="Solo Audio", title="Echo One")
    assert put_audio(client, song["song_id"], b"audio").status_code == 200

    result = client.post(
        "/api/v1/recommendations",
        json={"song_id": song["song_id"], "limit": 3},
    ).json()

    assert result["seed"]["has_audio"] is True
    keys = {"has_audio", "audio_url"}
    assert keys <= set(result["recommendations"][0])
    # The sample catalog has no uploaded files, so its entries stay audio-free.
    assert all(item["has_audio"] is False for item in result["recommendations"])


def test_web_ui_offers_an_audio_file_picker(client):
    index = client.get("/").text
    assert 'name="audio"' in index
    assert 'type="file"' in index
    assert "dj mix" in index.lower()
    assert "user-provided metadata" in index

    script = client.get("/static/app.js").text
    assert "/audio?" in script
    assert "mini-player" in script


def delete_song(client, song_id):
    return client.delete(f"/api/v1/songs/{song_id}")


def test_delete_song_without_audio(client, app_settings):
    """Deleting a song that has no uploaded audio file."""
    song = upload_song(client)
    song_id = song["song_id"]

    response = delete_song(client, song_id)
    assert response.status_code == 200
    body = response.json()
    assert body["deleted"] is True
    assert body["song_id"] == song_id
    assert body["title"] == song["title"]

    # Song should no longer appear in listings.
    listing = client.get("/api/v1/songs").json()
    assert all(item["song_id"] != song_id for item in listing)

    # Detail endpoint should 404.
    assert client.get(f"/api/v1/songs/{song_id}").status_code == 404

    # Audio endpoint should 404.
    assert client.get(f"/api/v1/songs/{song_id}/audio").status_code == 404


def test_delete_song_with_audio(client, app_settings):
    """Deleting a song that has an uploaded audio file."""
    song = upload_song(client)
    song_id = song["song_id"]

    put_response = client.put(
        f"/api/v1/songs/{song_id}/audio",
        params={"filename": "track.mp3"},
        files={"file": ("track.mp3", b"ID3-fake-mp3-bytes", "audio/mpeg")},
    )
    assert put_response.status_code == 200

    # Confirm the audio file exists on disk.
    audio_path = app_settings.audio_dir / f"{song_id}.mp3"
    assert audio_path.exists()

    response = delete_song(client, song_id)
    assert response.status_code == 200
    body = response.json()
    assert body["deleted"] is True
    assert body["song_id"] == song_id

    # Audio file should be gone from disk.
    assert not audio_path.exists()

    # Song should no longer appear in listings.
    listing = client.get("/api/v1/songs").json()
    assert all(item["song_id"] != song_id for item in listing)


def test_delete_song_removes_from_playlists(client, app_settings):
    """Deleting a song removes it from any playlists it belongs to."""
    song = upload_song(client)
    song_id = song["song_id"]

    # Create a playlist and add the song to it.
    playlist = client.post("/api/v1/playlists", json={"name": "Test Playlist"})
    assert playlist.status_code == 201
    playlist_id = playlist.json()["playlist_id"]

    add_response = client.post(
        f"/api/v1/playlists/{playlist_id}/songs",
        json={"song_id": song_id},
    )
    assert add_response.status_code == 200

    # Confirm the song is in the playlist.
    playlist_detail = client.get(f"/api/v1/playlists/{playlist_id}").json()
    assert song_id in playlist_detail["song_ids"]

    # Delete the song.
    response = delete_song(client, song_id)
    assert response.status_code == 200

    # The song should no longer be in the playlist.
    playlist_detail = client.get(f"/api/v1/playlists/{playlist_id}").json()
    assert song_id not in playlist_detail["song_ids"]


def test_delete_nonexistent_song_returns_404(client):
    response = delete_song(client, "s999")
    assert response.status_code == 404
    assert "Unknown song" in response.json()["detail"]
