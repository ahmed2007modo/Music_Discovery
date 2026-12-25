"""End-to-end API tests."""

from __future__ import annotations


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["songs"] == 24
    assert payload["data_source"] == "public_domain_and_generated"
    assert payload["audio_analysis"] == "measured_synthesized_audio"


def test_list_and_detail_songs(client):
    listing = client.get("/api/v1/songs")
    assert listing.status_code == 200
    songs = listing.json()
    assert len(songs) == 24
    assert songs[0]["song_id"] == "s001"

    detail = client.get("/api/v1/songs/s003")
    assert detail.status_code == 200
    song = detail.json()
    assert song["title"] == "Neon Rainfall"
    assert song["artist"] == "Mira Vale"
    assert song["segments"]["outro"]["energy"] > song["segments"]["intro"]["energy"]
    assert song["segments"]["middle"]["embedding_available"] is False


def test_unknown_song_returns_404(client):
    assert client.get("/api/v1/songs/nope").status_code == 404
    response = client.post(
        "/api/v1/recommendations",
        json={"song_id": "nope"},
    )
    assert response.status_code == 404


def test_recommendation_contract(client):
    response = client.post(
        "/api/v1/recommendations",
        json={
            "song_id": "s003",
            "limit": 3,
            "preferences": {
                "tempo": "similar",
                "energy": "more",
                "vibe": "similar",
                "transition": "smooth",
                "discovery": "new",
            },
        },
    )
    assert response.status_code == 200
    payload = response.json()

    assert payload["seed"]["song_id"] == "s003"
    assert len(payload["recommendations"]) == 3
    assert payload["meta"]["candidate_count"] > 0
    assert payload["meta"]["data_source"] == "public_domain_and_generated"
    assert payload["meta"]["audio_analysis"] == "measured_synthesized_audio"
    assert payload["meta"]["embeddings"] == "not_used"

    ranks = [item["rank"] for item in payload["recommendations"]]
    assert ranks == [1, 2, 3]
    scores = [
        item["final_score"] for item in payload["recommendations"]
    ]
    assert scores == sorted(scores, reverse=True)

    first = payload["recommendations"][0]
    for field in (
        "graph_score",
        "transition_score",
        "musical_similarity_score",
        "instrument_score",
        "novelty_score",
    ):
        assert 0.0 <= first[field] <= 1.0
    assert first["explanation"]["summary"]
    assert first["explanation"]["factors"]
    assert any(
        "synthesized" in caveat.lower()
        for caveat in first["explanation"]["caveats"]
    )


def test_invalid_payload_returns_422(client):
    bad_limit = client.post(
        "/api/v1/recommendations",
        json={"song_id": "s003", "limit": 0},
    )
    assert bad_limit.status_code == 422

    bad_preference = client.post(
        "/api/v1/recommendations",
        json={"song_id": "s003", "preferences": {"tempo": "sideways"}},
    )
    assert bad_preference.status_code == 422


def test_custom_weights_are_returned_normalized(client):
    response = client.post(
        "/api/v1/recommendations",
        json={
            "song_id": "s003",
            "limit": 2,
            "weights": {"transition": 3.0, "instrument": 1.0},
        },
    )
    assert response.status_code == 200
    weights = response.json()["weights_used"]
    assert sum(weights.values()) == 1.0
    assert weights["transition"] == 0.75
    assert weights["instrument"] == 0.25
    assert weights["graph"] == 0.0


def test_unknown_weight_name_returns_422(client):
    response = client.post(
        "/api/v1/recommendations",
        json={"song_id": "s003", "weights": {"bass": 1.0}},
    )
    assert response.status_code == 422
