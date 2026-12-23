"""Shared pytest fixtures."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from app.audio_analyzer import AudioAnalyzer  # noqa: E402
from app.config import SETTINGS  # noqa: E402
from app.data_loader import load_catalog  # noqa: E402
from app.graph_engine import GraphEngine  # noqa: E402
from app.main import create_app  # noqa: E402
from app.recommendation_engine import RecommendationEngine  # noqa: E402
from app.transition_analyzer import TransitionAnalyzer  # noqa: E402


@pytest.fixture(scope="session")
def settings():
    return SETTINGS


@pytest.fixture(scope="session")
def catalog():
    return load_catalog(SETTINGS)


@pytest.fixture(scope="session")
def graph(catalog, settings):
    return GraphEngine(catalog, settings)


@pytest.fixture(scope="session")
def engine(catalog, graph, settings):
    return RecommendationEngine(
        catalog=catalog,
        graph=graph,
        audio=AudioAnalyzer(settings),
        transition=TransitionAnalyzer(settings),
        settings=settings,
    )


@pytest.fixture()
def app_settings(tmp_path):
    """Settings with an isolated, disposable user library.

    Uploads must never touch the synthetic dataset or leak between tests.
    """
    return replace(SETTINGS, user_data_dir=tmp_path)


@pytest.fixture()
def client(app_settings):
    with TestClient(create_app(app_settings)) as test_client:
        yield test_client


@pytest.fixture(autouse=True)
def isolated_runtime_file(tmp_path, monkeypatch):
    """Keep backend discovery files out of the real project ``user_data/``.

    Without this, a backend left running by a previous manual session could
    change which server the frontend proxy tests talk to.
    """

    import launcher_utils

    runtime = tmp_path / "runtime"
    runtime.mkdir(exist_ok=True)
    monkeypatch.setattr(launcher_utils, "runtime_dir", lambda: runtime)
    yield
