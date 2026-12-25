"""Shared pytest fixtures.

All tests load the bundled 24-song synthetic catalog from ``tests/fixtures/``
(copied from the original ``data/``). This keeps the test suite independent of
``data/``, which is replaced by the real FMA dataset for the running app. The
synthetic songs live in ``tests/fixtures/`` only and are never shipped as part
of the app catalog.
"""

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
from app.config import SETTINGS, Settings  # noqa: E402
from app.data_loader import load_catalog  # noqa: E402
from app.graph_engine import GraphEngine  # noqa: E402
from app.main import create_app  # noqa: E402
from app.recommendation_engine import RecommendationEngine  # noqa: E402
from app.transition_analyzer import TransitionAnalyzer  # noqa: E402

FIXTURES_DIR = PROJECT_ROOT / "tests" / "fixtures"


@pytest.fixture(scope="session")
def settings():
    return replace(SETTINGS, data_dir=FIXTURES_DIR)


@pytest.fixture(scope="session")
def fixture_settings():
    """Settings pointed at the 24-song synthetic catalog in tests/fixtures/."""
    return replace(SETTINGS, data_dir=FIXTURES_DIR)


@pytest.fixture(scope="session")
def catalog(fixture_settings):
    return load_catalog(fixture_settings)


@pytest.fixture(scope="session")
def graph(catalog, fixture_settings):
    return GraphEngine(catalog, fixture_settings)


@pytest.fixture(scope="session")
def engine(catalog, graph, fixture_settings):
    return RecommendationEngine(
        catalog=catalog,
        graph=graph,
        audio=AudioAnalyzer(fixture_settings),
        transition=TransitionAnalyzer(fixture_settings),
        settings=fixture_settings,
    )


@pytest.fixture()
def app_settings(tmp_path, fixture_settings):
    """Settings with an isolated, disposable user library.

    The catalog is the 24-song synthetic fixture; uploads go to a temporary
    user_data dir so they never leak between tests or touch the fixtures.
    """
    return replace(fixture_settings, user_data_dir=tmp_path)


@pytest.fixture()
def client(app_settings):
    with TestClient(create_app(app_settings)) as test_client:
        yield test_client


@pytest.fixture(autouse=True)
def isolated_runtime_file(tmp_path, monkeypatch):
    """Keep backend discovery files out of the real project ``user_data/``."""

    import launcher_utils

    runtime = tmp_path / "runtime"
    runtime.mkdir(exist_ok=True)
    monkeypatch.setattr(launcher_utils, "runtime_dir", lambda: runtime)
    yield
