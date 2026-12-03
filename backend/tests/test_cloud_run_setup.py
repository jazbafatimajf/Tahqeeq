"""Tests for container (HF Spaces / Cloud Run) SPA serving, cache/ADC fallback, and unbuffered SSE."""

import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings
from app.main import mount_frontend
from app.routes.api import router as api_router
from app.services.firestore_service import FirestoreService


def test_fastapi_serves_spa_static_files_and_404s_unknown_api(tmp_path):
    dist_dir = tmp_path / "frontend_dist"
    assets_dir = dist_dir / "assets"
    assets_dir.mkdir(parents=True)
    (dist_dir / "index.html").write_text("<html><body>Tahqeeq SPA</body></html>", encoding="utf-8")
    (assets_dir / "app.js").write_text("console.log('ok');", encoding="utf-8")

    test_app = FastAPI()
    test_app.include_router(api_router)
    mount_frontend(test_app, dist_dir)

    client = TestClient(test_app)

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "Tahqeeq SPA" in r_root.text

    r_asset = client.get("/assets/app.js")
    assert r_asset.status_code == 200
    assert "console.log('ok')" in r_asset.text

    r_spa = client.get("/claims/some-unknown-route")
    assert r_spa.status_code == 200
    assert "Tahqeeq SPA" in r_spa.text

    r_api_missing = client.get("/api/nonexistent-endpoint")
    assert r_api_missing.status_code == 404
    assert r_api_missing.json()["detail"] == "API endpoint not found."


def test_firestore_falls_back_to_application_default_credentials(monkeypatch):
    adc_called = []

    class FakeCred:
        pass

    monkeypatch.setattr("firebase_admin._apps", [])
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    monkeypatch.setattr(
        "firebase_admin.credentials.ApplicationDefault",
        lambda: adc_called.append(True) or FakeCred(),
    )
    monkeypatch.setattr("firebase_admin.initialize_app", lambda cred, options=None: object())
    monkeypatch.setattr("firebase_admin.firestore.client", lambda: object())

    settings = Settings(
        _env_file=None,
        firebase_service_account_json="",
        firebase_credentials_json="",
        firebase_credentials_path="",
        allow_local_cache_fallback=False,
    )
    fs = FirestoreService(settings)
    assert adc_called == [True]
    assert fs.storage_mode == "firestore"


def test_sse_stream_sets_unbuffered_headers(tmp_path):
    from app.config import get_settings
    from app.main import app
    from app.routes.api import get_firestore

    settings = Settings(_env_file=None, gemini_api_key="stub", allow_local_cache_fallback=True)
    fs = FirestoreService(settings)
    fs._db = None
    fs._local_cache_path = tmp_path / "cache.json"

    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_firestore] = lambda: fs
    try:
        client = TestClient(app)
        with client.stream(
            "POST",
            "/api/research/stream",
            json={"query": "empty cache stream test", "depth": "quick"},
        ) as resp:
            assert resp.headers.get("x-accel-buffering") == "no"
            assert "no-cache" in resp.headers.get("cache-control", "")
    finally:
        app.dependency_overrides.clear()


def test_hf_space_local_cache_fallback_without_cloud_creds(monkeypatch):
    def raise_no_adc():
        raise RuntimeError("No default cloud credentials")

    monkeypatch.setattr("firebase_admin._apps", [])
    monkeypatch.setenv("SPACE_ID", "user/tahqeeq")
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    monkeypatch.setattr("firebase_admin.credentials.ApplicationDefault", raise_no_adc)

    settings = Settings(
        _env_file=None,
        firebase_service_account_json="",
        firebase_credentials_json="",
        firebase_credentials_path="",
    )
    assert settings.allow_local_cache_fallback is True

    fs = FirestoreService(settings)
    assert fs.storage_mode == "local_fallback"
    assert str(fs._local_cache_path).replace("\\", "/").endswith("/tmp/.local_firestore_cache.json")


def test_dockerfile_supports_hf_spaces_port_7860_and_non_root():
    repo_root = Path(__file__).resolve().parents[2]
    dockerfile_text = (repo_root / "Dockerfile").read_text(encoding="utf-8")

    assert "PORT=7860" in dockerfile_text
    assert "EXPOSE 7860" in dockerfile_text
    assert "${PORT:-7860}" in dockerfile_text
    assert "USER appuser" in dockerfile_text
    assert "TMPDIR=/tmp" in dockerfile_text
