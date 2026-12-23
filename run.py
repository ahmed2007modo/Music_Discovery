"""Convenience launcher for the Music Discovery Graph API.

Examples:
    python run.py                       # http://127.0.0.1:8000
    python run.py --reload              # auto-reload for development
    python run.py --host 0.0.0.0 --port 8080
    python run.py --open                # open the web UI in a browser

This only starts the existing FastAPI app in ``app.main``. It does not
analyze audio and does not change any of the synthetic-data behaviour.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
import webbrowser
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import uvicorn  # noqa: E402

from app.config import AUDIO_ANALYSIS, DATA_SOURCE, VERSION  # noqa: E402
from app.main import create_app  # noqa: E402
from launcher_utils import (  # noqa: E402
    DEFAULT_BACKEND_PORT,
    PortUnavailable,
    describe_bind_error,
    pause_on_error,
    pick_port,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="run.py",
        description="Start the Music Discovery Graph FastAPI prototype.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Interface to bind (default: 127.0.0.1). Use 0.0.0.0 to expose "
        "on your network.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_BACKEND_PORT,
        help=(
            "Port to listen on (default: 8000). If it is busy, the next free "
            "port is used automatically."
        ),
    )
    parser.add_argument(
        "--no-fallback",
        dest="no_fallback",
        action="store_true",
        help="Fail instead of choosing another port when --port is busy.",
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Restart the server when source files change.",
    )
    parser.add_argument(
        "--open",
        dest="open_browser",
        action="store_true",
        help="Open the web UI in your default browser once the server is up.",
    )
    parser.add_argument(
        "--log-level",
        default="info",
        choices=["critical", "error", "warning", "info", "debug", "trace"],
        help="Uvicorn log level (default: info).",
    )
    return parser.parse_args(argv)


def _open_browser_later(url: str, delay: float = 1.5) -> None:
    def _open() -> None:
        time.sleep(delay)
        try:
            webbrowser.open(url)
        except Exception:  # pragma: no cover - best-effort convenience
            pass

    threading.Thread(target=_open, daemon=True).start()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.no_fallback:
        port = args.port
    else:
        try:
            port = pick_port(args.host, args.port)
        except PortUnavailable as exc:
            print("Music Discovery Graph")
            print(f"  error        : {exc}")
            print("  hint         : try --port 8010")
            pause_on_error()
            return 1

    display_host = "127.0.0.1" if args.host == "0.0.0.0" else args.host
    base_url = f"http://{display_host}:{port}"

    print("Music Discovery Graph")
    print(f"  version      : {VERSION}")
    print(f"  data source  : {DATA_SOURCE}")
    print(f"  audio        : {AUDIO_ANALYSIS} (not real audio analysis)")
    if port != args.port:
        print(f"  port         : {args.port} was busy, using {port} instead")
    print(f"  web UI       : {base_url}/")
    print(f"  docs         : {base_url}/docs")
    print(f"  health       : {base_url}/health")
    print()

    if args.open_browser:
        _open_browser_later(f"{base_url}/")

    try:
        if args.reload:
            # Reload requires an import string so the worker can re-import.
            uvicorn.run(
                "app.main:app",
                host=args.host,
                port=port,
                reload=True,
                log_level=args.log_level,
                app_dir=str(PROJECT_ROOT),
            )
        else:
            # Pass the app object directly so frozen (PyInstaller) builds do
            # not depend on dynamic string imports.
            uvicorn.run(
                create_app(),
                host=args.host,
                port=port,
                reload=False,
                log_level=args.log_level,
            )
    except KeyboardInterrupt:  # pragma: no cover - interactive only
        print("\nShutting down.")
    except SystemExit as exc:
        # Uvicorn exits (rather than raising) when the bind itself fails.
        if exc.code not in (0, None):
            print(f"\nCould not start the server on {base_url}.")
            print(describe_bind_error(None, args.host, port))
            print("Try --port 8010, or close the program already using that port.")
            pause_on_error()
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
