"""Tests for launcher port selection, backend discovery and error messages."""

from __future__ import annotations

import socket
from types import SimpleNamespace

import pytest

import frontend
import launcher_utils


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_pick_port_uses_preferred_when_free():
    port = _free_port()
    assert launcher_utils.pick_port("127.0.0.1", port) == port


def test_pick_port_moves_past_a_busy_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen(1)
        taken = busy.getsockname()[1]

        chosen = launcher_utils.pick_port("127.0.0.1", taken, attempts=10)

    assert chosen != taken
    assert chosen > taken
    # The chosen port must still be bindable.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as check:
        check.bind(("127.0.0.1", chosen))


def test_pick_port_reports_unavailable_range():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen(1)
        taken = busy.getsockname()[1]
        with pytest.raises(launcher_utils.PortUnavailable) as info:
            launcher_utils.pick_port("127.0.0.1", taken, attempts=1)

    assert str(taken) in str(info.value)


def test_describe_bind_error_mentions_common_causes():
    in_use = launcher_utils.describe_bind_error(
        SimpleNamespace(winerror=10048), "127.0.0.1", 8000
    )
    blocked = launcher_utils.describe_bind_error(
        SimpleNamespace(winerror=10013), "127.0.0.1", 8080
    )

    assert "8000" in in_use and "already in use" in in_use
    assert "8080" in blocked and "blocked" in blocked


def test_runtime_url_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher_utils, "runtime_dir", lambda: tmp_path)

    assert launcher_utils.read_runtime_url() is None

    launcher_utils.write_runtime_url("http://127.0.0.1:8003")
    assert launcher_utils.read_runtime_url() == "http://127.0.0.1:8003"

    launcher_utils.clear_runtime_url()
    assert launcher_utils.read_runtime_url() is None


def test_runtime_file_from_another_backend_is_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher_utils, "runtime_dir", lambda: tmp_path)
    launcher_utils.write_runtime_url("http://127.0.0.1:8004")

    launcher_utils.clear_runtime_url("http://127.0.0.1:8005")

    assert launcher_utils.read_runtime_url() == "http://127.0.0.1:8004"


def test_runtime_file_rejects_garbage(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher_utils, "runtime_dir", lambda: tmp_path)
    (tmp_path / launcher_utils.RUNTIME_FILENAME).write_text("not json", encoding="utf-8")

    assert launcher_utils.read_runtime_url() is None


def test_probe_health_is_false_for_closed_port():
    assert launcher_utils.probe_health("http://127.0.0.1:1", timeout=0.2) is False


def test_resolve_backend_precedence(monkeypatch):
    monkeypatch.setattr(frontend, "probe_health", lambda url: True)
    monkeypatch.setattr(
        frontend, "read_runtime_url", lambda: "http://127.0.0.1:8007"
    )

    # Explicit --api wins over everything.
    assert frontend.resolve_backend("http://127.0.0.1:9000", {}) == (
        "http://127.0.0.1:9000",
        "--api",
    )
    # Environment wins over the advertised URL.
    assert frontend.resolve_backend(
        None, {"MDG_API_URL": "http://127.0.0.1:9001/"}
    ) == ("http://127.0.0.1:9001", "MDG_API_URL")
    # Then the running backend's advertised URL.
    assert frontend.resolve_backend(None, {}) == (
        "http://127.0.0.1:8007",
        "backend.exe",
    )


def test_resolve_backend_ignores_stale_advertised_url(monkeypatch):
    monkeypatch.setattr(frontend, "probe_health", lambda url: False)
    monkeypatch.setattr(
        frontend, "read_runtime_url", lambda: "http://127.0.0.1:8007"
    )

    assert frontend.resolve_backend(None, {}) == (
        "http://127.0.0.1:8000",
        "default",
    )


def test_frontend_server_moves_off_busy_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen(1)
        taken = busy.getsockname()[1]

        server = frontend._create_server("127.0.0.1", taken, no_fallback=False)
        try:
            assert server is not None
            assert server.server_address[1] != taken
        finally:
            if server is not None:
                server.server_close()


def test_frontend_server_strict_mode_fails_cleanly(capsys):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen(1)
        taken = busy.getsockname()[1]

        server = frontend._create_server("127.0.0.1", taken, no_fallback=True)

    assert server is None
    output = capsys.readouterr().out
    assert "error" in output and str(taken) in output
