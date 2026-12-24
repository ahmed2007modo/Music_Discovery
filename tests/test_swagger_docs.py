"""Swagger UI / OpenAPI documentation tests."""

from __future__ import annotations

from dataclasses import replace

from fastapi.testclient import TestClient

from app.config import SETTINGS
from app.main import create_app


EXPECTED_OPERATIONS = {
    ("get", "/health"),
    ("get", "/api/v1"),
    ("get", "/api/v1/songs"),
    ("get", "/api/v1/songs/{song_id}"),
    ("post", "/api/v1/songs"),
    ("put", "/api/v1/songs/{song_id}/audio"),
    ("get", "/api/v1/songs/{song_id}/audio"),
    ("delete", "/api/v1/songs/{song_id}/audio"),
    ("post", "/api/v1/recommendations"),
    ("post", "/api/v1/transitions"),
    ("post", "/api/v1/audio/analyze"),
    ("get", "/api/v1/audio/analyze/{song_id}"),
    ("get", "/api/v1/audio/analyze/{song_id}/compatibility/{other_song_id}"),
    ("post", "/api/v1/transitions/{transition_id}/feedback"),
    ("get", "/api/v1/transitions/{transition_id}/feedback"),
    ("get", "/api/v1/mix-model/status"),
    ("post", "/api/v1/mix-model/train"),
    ("get", "/api/v1/mix-model/dataset"),
    ("get", "/api/v1/mix-model/dataset/export"),
    ("get", "/api/v1/transitions/audio"),
    ("get", "/api/v1/transitions/{transition_id}/audio"),
    ("get", "/api/v1/playlists"),
    ("post", "/api/v1/playlists"),
    ("get", "/api/v1/playlists/{playlist_id}"),
    ("post", "/api/v1/playlists/{playlist_id}/songs"),
}


def test_swagger_ui_is_self_hosted_and_offline_capable(client):
    response = client.get("/docs")
    assert response.status_code == 200
    html = response.text
    assert "SwaggerUIBundle" in html
    assert "/swagger-assets/swagger-ui-bundle.js" in html
    assert "/swagger-assets/swagger-ui.css" in html
    assert "/openapi.json" in html
    assert "cdn.jsdelivr.net" not in html
    assert "fastapi.tiangolo.com/img/favicon.png" not in html

    for asset in (
        "/swagger-assets/swagger-ui-bundle.js",
        "/swagger-assets/swagger-ui.css",
        "/swagger-assets/LICENSE",
    ):
        asset_response = client.get(asset)
        assert asset_response.status_code == 200
        assert asset_response.content


def test_openapi_documents_all_endpoints_with_tags_and_summaries(client):
    schema = client.get("/openapi.json").json()
    assert "AI DJ" in schema["info"]["title"]
    assert "Librosa" in schema["info"]["description"]
    assert "rule_based_fallback" in schema["info"]["description"]
    assert "never audio-analyzed" not in schema["info"]["description"]

    tag_names = {tag["name"] for tag in schema["tags"]}
    assert {
        "System",
        "Songs",
        "Song Audio",
        "Recommendations",
        "DJ Audio Analysis",
        "DJ Transitions",
        "DJ Feedback",
        "DJ ML Training",
        "Playlists",
    } <= tag_names

    operations = {
        (method.lower(), path)
        for path, methods in schema["paths"].items()
        for method in methods
        if method.lower() in {"get", "post", "put", "delete", "patch"}
    }
    assert EXPECTED_OPERATIONS <= operations

    for path, methods in schema["paths"].items():
        for method, operation in methods.items():
            if method.lower() not in {"get", "post", "put", "delete", "patch"}:
                continue
            assert operation.get("tags"), f"{method.upper()} {path} missing tags"
            assert set(operation["tags"]) <= tag_names
            assert operation.get("summary"), f"{method.upper()} {path} missing summary"


def test_api_inventory_matches_openapi_and_ui_links_to_docs(client):
    inventory = client.get("/api/v1").json()
    assert inventory["docs"] == "/docs"
    assert inventory["openapi_schema"] == "/openapi.json"

    schema = client.get("/openapi.json").json()
    operations = {
        (method.lower(), path)
        for path, methods in schema["paths"].items()
        for method in methods
        if method.lower() in {"get", "post", "put", "delete", "patch"}
    }
    for entry in inventory["endpoints"].values():
        method, _, path = entry.partition(" ")
        if not path:
            path, method = method, ""
        matching = [verb for verb, op_path in operations if op_path == path]
        assert matching, entry
        if method:
            for verb in method.split("/"):
                assert (verb.lower(), path) in operations, entry

    index = client.get("/").text
    assert 'href="/docs"' in index
    assert "API Docs" in index


def test_backend_only_mode_still_serves_swagger_ui(tmp_path):
    settings = replace(SETTINGS, user_data_dir=tmp_path, serve_web=False)
    with TestClient(create_app(settings)) as client:
        assert client.get("/docs").status_code == 200
        assert client.get("/swagger-assets/swagger-ui-bundle.js").status_code == 200
        assert client.get("/openapi.json").status_code == 200
