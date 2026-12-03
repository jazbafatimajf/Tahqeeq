"""Tests for Vercel entrypoint, app.state initialization, Deep cap, and Firebase JSON env."""

import json
import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT_DIR / "backend"
for p in (str(ROOT_DIR), str(BACKEND_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from api.index import app as vercel_app
from app.agents.checker_agent import CheckerAgent
from app.config import Settings
from app.schemas.models import CandidatePaper
from app.services.firestore_service import FirestoreService


def test_vercel_entrypoint_exports_initialized_app():
    assert vercel_app is not None
    assert hasattr(vercel_app.state, "gemini_service")
    assert hasattr(vercel_app.state, "paper_source_service")
    assert hasattr(vercel_app.state, "firestore_service")
    assert hasattr(vercel_app.state, "search_agent")
    assert hasattr(vercel_app.state, "checker_agent")


def test_firebase_service_account_json_setting_is_parsed(monkeypatch):
    fake_sa = {
        "type": "service_account",
        "project_id": "demo-project",
        "private_key_id": "key123",
        "private_key": "-----BEGIN PRIVATE KEY-----\\nabc\\n-----END PRIVATE KEY-----\\n",
        "client_email": "firebase@demo-project.iam.gserviceaccount.com",
        "client_id": "12345",
        "auth_uri": "https://accounts.google.com/o/oauth2/auth",
        "token_uri": "https://oauth2.googleapis.com/token",
    }
    captured = {}

    class FakeCred:
        pass

    monkeypatch.setattr("firebase_admin._apps", [])
    monkeypatch.setattr(
        "firebase_admin.credentials.Certificate",
        lambda d: captured.setdefault("cert", d) or FakeCred(),
    )
    monkeypatch.setattr("firebase_admin.initialize_app", lambda cred, options=None: None)
    monkeypatch.setattr("firebase_admin.firestore.client", lambda: object())

    settings = Settings(
        firebase_service_account_json=json.dumps(fake_sa),
        allow_local_cache_fallback=False,
    )
    fs = FirestoreService(settings)
    assert fs.storage_mode == "firestore"
    assert "\n" in captured["cert"]["private_key"]
    assert "\\n" not in captured["cert"]["private_key"]


@pytest.mark.asyncio
async def test_deep_mode_caps_papers_at_max_papers_deep():
    settings = Settings(gemini_api_key="test", max_papers_deep=5, max_papers_analyzed=10)

    class StubSources:
        async def fetch_full_text(self, paper):
            return None, None

    class StubGemini:
        async def score_paper_relevance(self, **kwargs):
            return {"relevance": "Directly relevant", "relevance_reason": "Relevant."}

        async def extract_paper_evidence(self, **kwargs):
            return {
                "main_claim": "Claim.",
                "study_type": None,
                "sample_size": None,
                "stance": "Support",
                "one_line_reason": "Supports.",
                "quotes": ["Sample abstract text for verification testing."],
            }

    candidates = [
        CandidatePaper(
            paper_id=f"p{i}",
            title=f"Paper {i}",
            year=2024,
            url=f"https://example.org/{i}",
            source="openalex",
            abstract="Sample abstract text for verification testing.",
        )
        for i in range(10)
    ]

    checker = CheckerAgent(settings, StubSources(), StubGemini())  # type: ignore[arg-type]
    kept = await checker.analyze_candidates(
        query="test", mode="research", depth="deep", candidates=candidates
    )
    assert len(kept) == 5


def test_cors_origins_include_vercel_and_strip_trailing_slashes():
    default_settings = Settings(_env_file=None)
    assert "https://tahqeeq-9tse.vercel.app" in default_settings.cors_origin_list
    assert "http://localhost:5173" in default_settings.cors_origin_list
    assert "http://127.0.0.1:5173" in default_settings.cors_origin_list

    trailing = Settings(
        _env_file=None,
        cors_origins="https://tahqeeq-9tse.vercel.app/ , http://localhost:5173/",
    )
    assert trailing.cors_origin_list == [
        "https://tahqeeq-9tse.vercel.app",
        "http://localhost:5173",
    ]


def test_blank_firebase_env_falls_back_cleanly_on_vercel(monkeypatch):
    monkeypatch.setattr("firebase_admin._apps", [])
    monkeypatch.setenv("VERCEL", "1")
    settings = Settings(
        _env_file=None,
        firebase_service_account_json="",
        firebase_credentials_json="",
        firebase_credentials_path="",
        firestore_project_id="",
        allow_local_cache_fallback=True,
    )
    fs = FirestoreService(settings)
    assert fs.storage_mode == "local_fallback"
    assert str(fs._local_cache_path).replace("\\", "/").endswith("/tmp/.local_firestore_cache.json")
