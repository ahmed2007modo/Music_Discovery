"""Tests for the split frontend/backend executables."""

from __future__ import annotations

import json
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib import error, request

import pytest
from fastapi.testclient import TestClient

from app.config import SETTINGS
from app.main import create_app
from frontend import WEB_DIR, FrontendHandler, FrontendServer


class StubBackend(BaseHTTPRequestHandler):
    """Minimal API used to test the frontend proxy without uvicorn."""

    protocol_version = "HTTP/1.1"
    AUDIO = b"0123456789abcdef"
    UPLOADED: bytearray = bytearray()

    def _send(self, status: int, payload: object) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_audio(self) -> None:
        """Serve bytes with Range support, like Starlette's FileResponse."""

        data = bytes(self.UPLOADED) or self.AUDIO
        start, end = 0, len(data) - 1
        status = 200
        requested = self.headers.get("Range")
        if requested and requested.startswith("bytes="):
            first, _, last = requested[len("bytes="):].partition("-")
            if first:
                start = int(first)
            if last:
                end = min(int(last), len(data) - 1)
            if start > end or start >= len(data):
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{len(data)}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            status = 206

        body = data[start:end + 1]
        self.send_response(status)
        self.send_header("Content-Type", "audio/mpeg")
        self.send_header("Accept-Ranges", "bytes")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._send(200, {"status": "ok"})
        elif self.path == "/docs":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            body = b"<html><body>SwaggerUIBundle</body></html>"
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/swagger-assets/swagger-ui-bundle.js":
            self.send_response(200)
            self.send_header("Content-Type", "application/javascript")
            body = b"x" * 100_001
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/v1/ping":
            self._send(200, {"pong": True, "path": self.path})
        elif self.path == "/api/v1/songs/s003/audio":
            self._send_audio()
        else:
            self._send(404, {"detail": "backend missing"})

    def do_PUT(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        type(self).UPLOADED = bytearray(raw)
        self._send(
            200,
            {
                "path": self.path,
                "content_type": self.headers.get("Content-Type"),
                "bytes": len(raw),
            },
        )

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        self._send(
            201,
            {
                "echo": json.loads(raw or b"{}"),
                "path": self.path,
                "content_type": self.headers.get("Content-Type"),
            },
        )

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        pass


def start_server(server: ThreadingHTTPServer) -> threading.Thread:
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return thread


@pytest.fixture()
def split_servers():
    backend = ThreadingHTTPServer(("127.0.0.1", 0), StubBackend)
    backend.daemon_threads = True
    StubBackend.UPLOADED = bytearray()
    frontend = FrontendServer(("127.0.0.1", 0), FrontendHandler)
    frontend.backend = f"http://127.0.0.1:{backend.server_port}"
    frontend.web_dir = WEB_DIR

    start_server(backend)
    start_server(frontend)
    try:
        yield f"http://127.0.0.1:{frontend.server_port}"
    finally:
        for server in (frontend, backend):
            server.shutdown()
            server.server_close()


def fetch(url: str, data: bytes | None = None, content_type: str | None = None):
    headers = {"Content-Type": content_type} if content_type else {}
    req = request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with request.urlopen(req, timeout=5) as response:
            return response.status, response.headers.get("Content-Type"), response.read()
    except error.HTTPError as exc:
        return exc.code, exc.headers.get("Content-Type"), exc.read()


def fetch_full(url: str, method: str = "GET", data: bytes | None = None, headers=None):
    req = request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with request.urlopen(req, timeout=5) as response:
            return response.status, response.headers, response.read()
    except error.HTTPError as exc:
        return exc.code, exc.headers, exc.read()


def test_backend_only_app_has_no_ui(tmp_path):
    settings = replace(SETTINGS, user_data_dir=tmp_path, serve_web=False)
    with TestClient(create_app(settings)) as client:
        assert client.get("/").status_code == 404
        assert client.get("/docs").status_code == 200
        assert client.get("/health").status_code == 200
        songs = client.get("/api/v1/songs").json()
        assert isinstance(songs, list) and len(songs) > 0


def test_frontend_serves_ui_and_static(split_servers):
    status, content_type, body = fetch(split_servers + "/")
    assert status == 200
    assert "text/html" in content_type
    assert b"Music Discovery Graph" in body

    status, _, script = fetch(split_servers + "/static/app.js")
    assert status == 200
    assert b"use strict" in script

    status, _, styles = fetch(split_servers + "/static/styles.css")
    assert status == 200
    assert b".result-card" in styles

    status, _, docs = fetch(split_servers + "/docs")
    assert status == 200
    assert b"SwaggerUIBundle" in docs

    status, _, swagger_js = fetch(split_servers + "/swagger-assets/swagger-ui-bundle.js")
    assert status == 200
    assert len(swagger_js) > 100_000

    status, content_type, body = fetch(split_servers + "/missing")
    assert status == 404
    assert "application/json" in content_type
    assert json.loads(body)["detail"] == "Not found"


def test_frontend_blocks_path_traversal(split_servers):
    status, _, body = fetch(split_servers + "/static/../data/songs.json")
    assert status == 404
    assert json.loads(body)["detail"] == "Not found"


def test_frontend_proxies_get_and_post(split_servers):
    status, _, body = fetch(split_servers + "/health")
    assert status == 200
    assert json.loads(body) == {"status": "ok"}

    status, _, body = fetch(split_servers + "/api/v1/ping")
    assert status == 200
    assert json.loads(body)["pong"] is True

    payload = json.dumps({"song_id": "s003"}).encode()
    status, content_type, body = fetch(
        split_servers + "/api/v1/recommendations",
        data=payload,
        content_type="application/json",
    )
    assert status == 201
    assert "application/json" in content_type
    echoed = json.loads(body)
    assert echoed["echo"] == {"song_id": "s003"}
    assert echoed["path"] == "/api/v1/recommendations"
    assert echoed["content_type"] == "application/json"

    status, _, body = fetch(split_servers + "/api/v1/nope")
    assert status == 404
    assert json.loads(body)["detail"] == "backend missing"


def test_frontend_proxies_audio_uploads_and_range_requests(split_servers):
    """``PUT`` with raw bytes and byte-range ``GET`` must survive the proxy."""

    audio = b"ID3-fake-track-bytes-for-proxy"
    status, headers, body = fetch_full(
        split_servers + "/api/v1/songs/u001/audio?filename=x.mp3",
        method="PUT",
        data=audio,
        headers={"Content-Type": "audio/mpeg"},
    )
    assert status == 200
    uploaded = json.loads(body)
    assert uploaded["bytes"] == len(audio)
    assert uploaded["content_type"] == "audio/mpeg"
    assert uploaded["path"].startswith("/api/v1/songs/u001/audio")

    status, headers, body = fetch_full(split_servers + "/api/v1/songs/s003/audio")
    assert status == 200
    assert headers.get("Content-Type") == "audio/mpeg"
    assert headers.get("Accept-Ranges") == "bytes"
    assert body == audio

    status, headers, body = fetch_full(
        split_servers + "/api/v1/songs/s003/audio",
        headers={"Range": "bytes=4-8"},
    )
    assert status == 206
    assert headers.get("Content-Range") == f"bytes 4-8/{len(audio)}"
    assert headers.get("Accept-Ranges") == "bytes"
    assert body == audio[4:9]


def test_frontend_reports_backend_down(monkeypatch):
    import frontend as frontend_module

    # Ignore any real runtime.json left by a backend running on this machine.
    monkeypatch.setattr(frontend_module, "read_runtime_url", lambda: None)

    frontend = FrontendServer(("127.0.0.1", 0), FrontendHandler)
    frontend.backend = "http://127.0.0.1:1"
    frontend.web_dir = WEB_DIR
    start_server(frontend)
    try:
        status, content_type, body = fetch(
            f"http://127.0.0.1:{frontend.server_port}/health"
        )
        assert status == 502
        assert "application/json" in content_type
        payload = json.loads(body)
        assert "Backend not reachable" in payload["detail"]
        assert "backend.exe" in payload["hint"]
    finally:
        frontend.shutdown()
        frontend.server_close()


def test_frontend_adopts_restarted_backend(monkeypatch):
    """A frontend started before the backend retries the advertised URL."""

    backend = ThreadingHTTPServer(("127.0.0.1", 0), StubBackend)
    backend.daemon_threads = True
    start_server(backend)
    live_url = f"http://127.0.0.1:{backend.server_port}"

    frontend = FrontendServer(("127.0.0.1", 0), FrontendHandler)
    frontend.backend = "http://127.0.0.1:1"  # dead at first
    frontend.web_dir = WEB_DIR
    start_server(frontend)

    import frontend as frontend_module

    monkeypatch.setattr(frontend_module, "read_runtime_url", lambda: live_url)
    monkeypatch.setattr(frontend_module, "probe_health", lambda url, timeout=0.5: True)

    try:
        status, _, body = fetch(f"http://127.0.0.1:{frontend.server_port}/health")
        assert status == 200
        assert json.loads(body) == {"status": "ok"}
        assert frontend.backend == live_url
    finally:
        for server in (frontend, backend):
            server.shutdown()
            server.server_close()
