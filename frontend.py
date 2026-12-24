"""Standard-library UI server and API proxy for the split ``frontend.exe``.

Serves ``web/`` and proxies ``/api``, ``/health``, ``/docs`` and ``/openapi.json``
to the FastAPI backend. Uses only the Python standard library so the frontend
executable stays small and does not bundle FastAPI.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib import error, request

import launcher_utils
from launcher_utils import (
    DEFAULT_API_URL,
    DEFAULT_BACKEND_PORT,
    DEFAULT_FRONTEND_PORT,
    PortUnavailable,
    describe_bind_error,
    pause_on_error,
    pick_port,
    probe_health,
    read_runtime_url,
)

PROJECT_ROOT = Path(__file__).resolve().parent
WEB_DIR = PROJECT_ROOT / "web"
DEFAULT_BACKEND_URL = f"http://127.0.0.1:{DEFAULT_BACKEND_PORT}"

HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "content-length",
    "host",
}
FORWARD_HEADERS = {
    "accept",
    "accept-encoding",
    "accept-language",
    "content-type",
    "range",
    "if-none-match",
    "if-modified-since",
}

MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
}


def resolve_backend(api_override: str | None, environ: dict[str, str]) -> tuple[str, str]:
    """Decide which backend URL to use, reporting the source of the decision."""
    if api_override:
        return api_override.rstrip("/"), "--api"
    env_url = environ.get("MDG_API_URL", "").strip()
    if env_url:
        return env_url.rstrip("/"), "MDG_API_URL"
    advertised = read_runtime_url()
    if advertised and probe_health(advertised):
        return advertised.rstrip("/"), "backend.exe"
    return DEFAULT_BACKEND_URL, "default"


class FrontendServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.backend: str = DEFAULT_BACKEND_URL
        self.web_dir: Path = WEB_DIR


class FrontendHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _static(self, path: str) -> None:
        root = Path(self.server.web_dir).resolve()
        relative = "index.html" if path == "/" else path.removeprefix("/static/")
        target = (root / relative).resolve()
        # Resolve first, then verify containment to block traversal.
        if root not in target.parents and target != root:
            self._json(404, {"detail": "Not found"})
            return
        if not target.is_file():
            self._json(404, {"detail": "Not found"})
            return
        body = target.read_bytes()
        content_type = MIME_TYPES.get(target.suffix.lower(), "application/octet-stream")
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _adopt_restarted_backend(self) -> bool:
        """Retry the URL published by a backend that started after the frontend."""
        advertised = read_runtime_url()
        if advertised and advertised.rstrip("/") != self.server.backend and probe_health(advertised):
            self.server.backend = advertised.rstrip("/")
            print(f"frontend: adopted backend at {self.server.backend}", flush=True)
            return True
        return False

    def _proxy(self, method: str) -> None:
        if self._adopt_restarted_backend():
            pass
        target = self.server.backend.rstrip("/") + self.path
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length > 0 else None
        headers = {
            key: value
            for key, value in self.headers.items()
            if key.lower() in FORWARD_HEADERS
        }
        req = request.Request(target, data=body, headers=headers, method=method)
        try:
            with request.urlopen(req, timeout=30) as response:
                status = getattr(response, "status", 200)
                payload = response.read()
                response_headers = response.headers.items()
        except error.HTTPError as exc:
            status = exc.code
            payload = exc.read()
            response_headers = exc.headers.items()
        except (error.URLError, TimeoutError, OSError, ValueError) as exc:
            self._json(
                502,
                {
                    "detail": f"Backend not reachable at {self.server.backend} ({exc}).",
                    "hint": "Start backend.exe (or run.py) and retry; the frontend re-discovers it automatically.",
                },
            )
            return

        self.send_response(status)
        sent_content_length = False
        for key, value in response_headers:
            lower = key.lower()
            if lower in HOP_HEADERS:
                continue
            self.send_header(key, value)
            if lower == "content-length":
                sent_content_length = True
        if not sent_content_length:
            self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        if method != "HEAD":
            self.wfile.write(payload)

    def _handle(self, method: str) -> None:
        if self.path == "/" or self.path.startswith("/static/"):
            if method == "GET":
                self._static(self.path)
            else:
                self._json(405, {"detail": "Method not allowed"})
            return
        if self.path.startswith(("/api/", "/swagger-assets/")) or self.path in {
            "/health", "/docs", "/openapi.json", "/redoc"
        } or self.path.startswith("/docs/"):
            self._proxy(method)
            return
        self._json(404, {"detail": "Not found"})

    def do_GET(self) -> None:  # noqa: N802
        self._handle("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._handle("POST")

    def do_PUT(self) -> None:  # noqa: N802
        self._handle("PUT")

    def do_DELETE(self) -> None:  # noqa: N802
        self._handle("DELETE")

    def do_PATCH(self) -> None:  # noqa: N802
        self._handle("PATCH")

    def do_HEAD(self) -> None:  # noqa: N802
        self._handle("HEAD")

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        pass


def _create_server(host: str, port: int, no_fallback: bool = False) -> FrontendServer | None:
    if no_fallback:
        try:
            return FrontendServer((host, port), FrontendHandler)
        except OSError as exc:
            print(
                f"frontend: error: could not bind {host}:{port} "
                f"({describe_bind_error(exc, host, port)})"
            )
            return None
    try:
        chosen = pick_port(host, port)
    except PortUnavailable as exc:
        print(f"frontend: error: {exc}")
        print("frontend: hint: try --port 8085")
        return None
    try:
        return FrontendServer((host, chosen), FrontendHandler)
    except OSError as exc:
        print(f"frontend: error: could not bind {host}:{chosen} ({exc})")
        return None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve the Music Discovery Graph UI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_FRONTEND_PORT)
    parser.add_argument("--api", default=None, help="Backend URL (e.g. http://127.0.0.1:8000)")
    parser.add_argument("--no-fallback", action="store_true", dest="no_fallback")
    parser.add_argument("--open", action="store_true", dest="open_browser")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    server = _create_server(args.host, args.port, no_fallback=args.no_fallback)
    if server is None:
        pause_on_error()
        return 1
    backend_url, source = resolve_backend(args.api, os.environ)
    server.backend = backend_url
    display_host = "127.0.0.1" if args.host == "0.0.0.0" else args.host
    ui_url = f"http://{display_host}:{server.server_address[1]}"
    print("Music Discovery Graph — frontend")
    print(f"  web UI       : {ui_url}/")
    print(f"  backend      : {backend_url} (from {source})")
    print(f"  docs         : {backend_url}/docs")
    print()
    if args.open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(ui_url + "/")).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
