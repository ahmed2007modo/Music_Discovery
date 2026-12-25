"""Tests for the web UI, song uploads and playlists."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import create_app


def upload(client, **overrides):
    payload = {
        "title": "Night Signal",
        "singer": "Nova Test",
        "genres": ["synthwave"],
    }
    payload.update(overrides)
    return client.post("/api/v1/songs", json=payload)


def test_web_ui_is_served(client):
    index = client.get("/")
    assert index.status_code == 200
    assert "text/html" in index.headers["content-type"]
    body = index.text
    assert "Music Discovery Graph" in body
    assert "/static/app.js" in body
    assert "/static/styles.css" in body

    script = client.get("/static/app.js")
    assert script.status_code == 200
    assert "use strict" in script.text

    styles = client.get("/static/styles.css")
    assert styles.status_code == 200
    assert ".result-card" in styles.text


def test_api_info_lists_upload_endpoints(client):
    response = client.get("/api/v1")
    assert response.status_code == 200
    payload = response.json()
    assert payload["endpoints"]["upload_song"] == "POST /api/v1/songs"
    assert payload["endpoints"]["playlists"] == "/api/v1/playlists"
    assert payload["audio_analysis"] == "measured_synthesized_audio"


def test_upload_creates_song_and_graph_entities(client):
    response = upload(
        client,
        title="  Night Signal  ",
        genres=["synthwave", "Dream Pop", "synthwave"],
        bpm=112,
        energy=0.72,
        danceability=0.6,
        valence=0.44,
        acousticness=0.15,
        instrumentalness=0.02,
        key="11a",
        instruments=["synth pad", "drum machine"],
    )
    assert response.status_code == 201
    song = response.json()

    assert song["song_id"] == "u001"
    assert song["title"] == "Night Signal"
    assert song["artist"] == "Nova Test"
    assert song["source"] == "user"
    assert song["label"] == "User Uploads"
    assert song["producers"] == ["Self-produced"]
    assert song["album"].endswith("Single")
    assert song["genres"] == ["synthwave", "dream pop"]
    assert song["bpm"] == 112
    assert song["energy"] == 0.72
    assert song["key"]["camelot"] == "11A"
    assert song["key"]["tonic"] == "F#"
    assert song["key"]["mode"] == "minor"
    assert song["instruments"] == ["synth pad", "drum machine"]

    segments = song["segments"]
    assert segments["middle"]["bpm"] == 112
    assert segments["middle"]["embedding_available"] is False
    assert segments["intro"]["bpm"] < segments["middle"]["bpm"]
    assert segments["outro"]["bpm"] > segments["middle"]["bpm"]

    health = client.get("/health").json()
    assert health["songs"] == 25
    assert health["user_songs"] == 1

    listing = client.get("/api/v1/songs").json()
    entry = next(item for item in listing if item["song_id"] == "u001")
    assert entry["source"] == "user"
    assert entry["title"] == "Night Signal"


def test_upload_links_to_existing_artist_and_producer(client):
    response = upload(
        client,
        title="Neon Afterglow",
        singer="Mira Vale",
        genres=["synthpop"],
        collaborations=["Orion Grey"],
        production_team=["Kai Sato"],
        bpm=113,
        energy=0.78,
        key="11A",
    )
    assert response.status_code == 201
    song = response.json()
    assert song["artist"] == "Mira Vale"
    assert song["producers"] == ["Kai Sato"]
    assert song["label"] != "User Uploads"

    result = client.post(
        "/api/v1/recommendations",
        json={"song_id": song["song_id"], "limit": 5},
    )
    assert result.status_code == 200
    payload = result.json()
    ids = [item["song_id"] for item in payload["recommendations"]]
    assert "s003" in ids
    assert all(song_id != "u001" for song_id in ids)

    caveats = payload["recommendations"][0]["explanation"]["caveats"]
    assert any("Uploaded song" in caveat for caveat in caveats)
    assert any("synthesized" in caveat.lower() for caveat in caveats)


def test_uploaded_songs_recommend_each_other(client):
    first = upload(client, title="Night Signal", singer="Nova Test").json()
    second = upload(
        client,
        title="Night Signal II",
        singer="Nova Test",
        production_team=["Test Producer"],
    ).json()
    third = upload(
        client,
        title="Night Signal III",
        singer="Other Test",
        production_team=["Test Producer"],
    ).json()

    result = client.post(
        "/api/v1/recommendations",
        json={"song_id": first["song_id"], "limit": 5},
    )
    assert result.status_code == 200
    payload = result.json()
    ids = [item["song_id"] for item in payload["recommendations"]]
    assert ids == [second["song_id"], third["song_id"]]
    assert payload["meta"]["candidate_count"] == 2

    top = payload["recommendations"][0]
    assert top["graph_score"] > payload["recommendations"][1]["graph_score"]
    assert top["explanation"]["summary"]


def test_uploaded_song_is_discoverable_from_synthetic_seed(client):
    song = upload(
        client,
        title="Fresh Signal",
        singer="Fresh Artist",
        genres=["synthpop"],
    ).json()

    response = client.post(
        "/api/v1/recommendations",
        json={"song_id": "s003", "limit": 20},
    )
    assert response.status_code == 200
    ids = [item["song_id"] for item in response.json()["recommendations"]]
    assert song["song_id"] in ids


def test_upload_rejects_missing_required_fields(client):
    assert upload(client, singer="").status_code == 422
    assert upload(client, genres=[]).status_code == 422
    assert upload(client, genres=["   "]).status_code == 422
    assert upload(client, title="  ").status_code == 422
    assert upload(client, key="13A").status_code == 422
    assert upload(client, unknown_field=1).status_code == 422


def test_upload_to_unknown_playlist_returns_404(client):
    response = upload(client, playlist_id="pl999")
    assert response.status_code == 404
    assert client.get("/api/v1/songs/u001").status_code == 404


def test_playlists_create_upload_and_add(client):
    created = client.post("/api/v1/playlists", json={"name": "Late night"})
    assert created.status_code == 201
    playlist = created.json()
    assert playlist["playlist_id"] == "pl001"
    assert playlist["name"] == "Late night"
    assert playlist["songs"] == []

    song = upload(client, playlist_id="pl001").json()
    assert song["song_id"] == "u001"

    playlist = client.get("/api/v1/playlists/pl001").json()
    assert playlist["song_ids"] == ["u001"]
    assert playlist["songs"][0]["title"] == "Night Signal"

    added = client.post(
        "/api/v1/playlists/pl001/songs", json={"song_id": "s001"}
    )
    assert added.status_code == 200
    assert added.json()["song_ids"] == ["u001", "s001"]

    duplicate = client.post(
        "/api/v1/playlists/pl001/songs", json={"song_id": "s001"}
    )
    assert duplicate.json()["song_ids"] == ["u001", "s001"]

    listing = client.get("/api/v1/playlists").json()
    assert [item["playlist_id"] for item in listing] == ["pl001"]

    assert client.get("/api/v1/playlists/nope").status_code == 404
    assert (
        client.post(
            "/api/v1/playlists/pl001/songs", json={"song_id": "nope"}
        ).status_code
        == 404
    )
    assert client.post("/api/v1/playlists", json={"name": " "}).status_code == 422


def test_user_data_persists_across_restarts(app_settings):
    with TestClient(create_app(app_settings)) as first:
        created = first.post("/api/v1/playlists", json={"name": "Persisted"})
        assert created.status_code == 201
        song = upload(first, playlist_id="pl001").json()
        assert song["song_id"] == "u001"

    assert (app_settings.user_library_path).exists()

    with TestClient(create_app(app_settings)) as second:
        health = second.get("/health").json()
        assert health["songs"] == 25
        assert health["user_songs"] == 1

        listing = second.get("/api/v1/songs").json()
        restored = next(item for item in listing if item["song_id"] == "u001")
        assert restored["title"] == "Night Signal"
        assert restored["source"] == "user"

        playlist = second.get("/api/v1/playlists/pl001").json()
        assert playlist["name"] == "Persisted"
        assert playlist["song_ids"] == ["u001"]

        # The next upload continues the ID sequence.
        next_song = upload(second, title="Second Upload").json()
        assert next_song["song_id"] == "u002"
