"""Small launcher helpers shared by ``run.py``, ``backend.py`` and ``frontend.py``.

These exist for one reason: a Windows console program that cannot bind its
port closes instantly, so double-clicking the executable looks like "nothing
happens". The helpers here:

* pick the next free port when the preferred one is busy or blocked
  (ports such as 8080 and 8000 are frequently taken by other software),
* publish the backend URL to ``user_data/runtime.json`` so ``frontend.exe``
  can find a backend that had to move to another port,
* print a readable error and wait for Enter instead of vanishing.

Standard library only: ``frontend.exe`` deliberately does not bundle FastAPI.
"""

from __future__ import annotations

import json
import os
import socket
import sys
import time
from pathlib import Path
from urllib import error, request

DEFAULT_BACKEND_PORT = 8000
DEFAULT_FRONTEND_PORT = 8080
DEFAULT_API_URL = "http://127.0.0.1:8000"
RUNTIME_FILENAME = "runtime.json"


class PortUnavailable(RuntimeError):
    """Raised when no usable port could be found near the preferred one."""


# ---------------------------------------------------------------------------
# Port selection
# ---------------------------------------------------------------------------
def _bind_attempt(host: str, port: int) -> tuple[bool, OSError | None]:
    """Return ``(free, error)`` for binding ``host:port``.

    The test binds without ``SO_REUSEADDR`` so a port already owned by another
    process is reported as busy on Windows (where ``SO_REUSEADDR`` would
    otherwise allow the duplicate bind).
    """

    try:
        infos = socket.getaddrinfo(
            host,
            port,
            type=socket.SOCK_STREAM,
            flags=socket.AI_PASSIVE,
        )
    except socket.gaierror:
        infos = [
            (
                socket.AF_INET6 if ":" in host else socket.AF_INET,
                socket.SOCK_STREAM,
                0,
                "",
                (host, port, 0, 0) if ":" in host else (host, port),
            )
        ]

    family, socktype, proto, _, sockaddr = infos[0]
    try:
        with socket.socket(family, socktype, proto) as sock:
            sock.bind(sockaddr)
    except OSError as exc:
        return False, exc
    return True, None


def describe_bind_error(exc: OSError | None, host: str, port: int) -> str:
    """Turn a bind error into a sentence a non-technical user can act on."""

    code = getattr(exc, "winerror", None) or getattr(exc, "errno", None)
    if code in (10048, 98, 48):
        detail = "is already in use by another program"
    elif code in (10013, 10113):
        detail = (
            "is blocked by Windows or another application (Steam uses 8080; "
            "Hyper-V/WSL sometimes reserves whole port ranges)"
        )
    elif code in (13, 1):
        detail = "needs administrator rights (privileged port)"
    else:
        message = getattr(exc, "strerror", None) or str(exc or "unknown error")
        detail = message.lower()
    return f"port {port} on {host} {detail}"


def pick_port(host: str, preferred: int, attempts: int = 20) -> int:
    """Return the first free port at or after ``preferred``.

    Raises :class:`PortUnavailable` if ``attempts`` consecutive ports fail.
    """

    last_error: OSError | None = None
    for port in range(preferred, min(preferred + attempts, 65536)):
        free, exc = _bind_attempt(host, port)
        if free:
            return port
        last_error = exc

    raise PortUnavailable(
        f"could not find a free port between {preferred} and "
        f"{preferred + attempts - 1}: "
        f"{describe_bind_error(last_error, host, preferred)}"
    )


# ---------------------------------------------------------------------------
# Backend discovery file
# ---------------------------------------------------------------------------
def runtime_dir() -> Path:
    """Directory where the running backend advertises its URL."""

    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent / "user_data"
    return Path(__file__).resolve().parent / "user_data"


def write_runtime_url(url: str) -> None:
    """Atomically record the API URL a freshly started backend is serving."""

    try:
        directory = runtime_dir()
        directory.mkdir(parents=True, exist_ok=True)
        payload = {"api_url": url, "pid": os.getpid(), "started": time.time()}
        temp = directory / (RUNTIME_FILENAME + ".tmp")
        temp.write_text(json.dumps(payload), encoding="utf-8")
        temp.replace(directory / RUNTIME_FILENAME)
    except OSError:
        # Discovery is a convenience; never stop the server over it.
        pass


def read_runtime_url() -> str | None:
    """Return the advertised backend URL, or ``None`` if absent/invalid."""

    try:
        raw = (runtime_dir() / RUNTIME_FILENAME).read_text(encoding="utf-8")
        data = json.loads(raw)
    except (OSError, ValueError):
        return None
    url = data.get("api_url") if isinstance(data, dict) else None
    if isinstance(url, str) and url.startswith(("http://", "https://")):
        return url
    return None


def clear_runtime_url(url: str | None = None) -> None:
    """Remove the discovery file, unless it now belongs to another backend."""

    path = runtime_dir() / RUNTIME_FILENAME
    if url is not None:
        current = read_runtime_url()
        if current is not None and current != url:
            return
    try:
        path.unlink()
    except OSError:
        pass


def probe_health(url: str, timeout: float = 0.75) -> bool:
    """Best-effort check that ``url`` serves this project's ``/health``."""

    try:
        with request.urlopen(
            url.rstrip("/") + "/health", timeout=timeout
        ) as response:
            return getattr(response, "status", 0) == 200
    except (error.URLError, error.HTTPError, TimeoutError, OSError, ValueError):
        return False


# ---------------------------------------------------------------------------
# Console ergonomics
# ---------------------------------------------------------------------------
def pause_on_error() -> None:
    """Keep a double-clicked console window open so the error can be read.

    Only pauses on a real console. Automated runs (redirected stdin) and
    ``MDG_NO_PAUSE=1`` continue immediately.
    """

    if os.environ.get("MDG_NO_PAUSE"):
        return
    try:
        interactive = sys.stdin is not None and sys.stdin.isatty()
    except Exception:  # pragma: no cover - exotic consoles
        interactive = False
    if not interactive:
        return
    try:
        input("\nPress Enter to close this window . . . ")
    except Exception:  # pragma: no cover - Ctrl+C while waiting
        pass
