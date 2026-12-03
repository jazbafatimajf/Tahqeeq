"""FastAPI application entry point serving both /api and the built Vite SPA."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.agents.checker_agent import CheckerAgent
from app.agents.search_agent import SearchAgent
from app.config import get_settings
from app.routes.api import router as api_router
from app.services.firestore_service import FirestoreService
from app.services.gemini_service import GeminiService
from app.services.paper_sources import PaperSourceService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

settings = get_settings()

app = FastAPI(
    title="Bilingual Research & Claim Verifier API",
    description=(
        "Academic research and claim verification in Urdu and English backed by "
        "OpenAlex, arXiv, Europe PMC, Gemini, and Firestore."
    ),
    version="1.0.0",
)

# Initialize shared services and bounded agents once on app.state
gemini_service = GeminiService(settings)
paper_source_service = PaperSourceService(settings)
firestore_service = FirestoreService(settings)
search_agent = SearchAgent(settings, paper_source_service, gemini_service)
checker_agent = CheckerAgent(settings, paper_source_service, gemini_service)

app.state.settings = settings
app.state.gemini_service = gemini_service
app.state.paper_source_service = paper_source_service
app.state.firestore_service = firestore_service
app.state.search_agent = search_agent
app.state.checker_agent = checker_service = checker_agent

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_origin_regex=r"https://.*\.(vercel\.app|run\.app|hf\.space)",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router)


def resolve_frontend_dist() -> Optional[Path]:
    """Locate the built Vite dist directory (Docker /app/frontend_dist or local frontend/dist)."""
    env_dir = os.environ.get("FRONTEND_DIST_DIR", "").strip()
    candidates = [
        Path(env_dir) if env_dir else None,
        Path(__file__).resolve().parents[1] / "frontend_dist",
        Path(__file__).resolve().parents[2] / "frontend" / "dist",
    ]
    for candidate in candidates:
        if candidate and (candidate / "index.html").is_file():
            return candidate.resolve()
    return None


def mount_frontend(target_app: FastAPI, dist_dir: Optional[Path]) -> None:
    """Mount built frontend static assets at / and SPA fallback for unknown non-API routes."""
    if dist_dir is None:
        @target_app.get("/")
        async def root_info() -> dict:
            return {
                "service": "Bilingual Research & Claim Verifier",
                "docs": "/docs",
                "health": "/api/health",
            }
        return

    assets_dir = dist_dir / "assets"
    if assets_dir.is_dir():
        target_app.mount(
            "/assets",
            StaticFiles(directory=str(assets_dir)),
            name="frontend-assets",
        )

    index_file = dist_dir / "index.html"

    @target_app.get("/", include_in_schema=False)
    async def serve_spa_root() -> FileResponse:
        return FileResponse(index_file, headers={"Cache-Control": "no-cache"})

    @target_app.get("/{full_path:path}", include_in_schema=False)
    async def serve_spa_fallback(full_path: str) -> FileResponse:
        if full_path == "api" or full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found.")
        candidate = (dist_dir / full_path).resolve()
        if candidate.is_relative_to(dist_dir) and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(index_file, headers={"Cache-Control": "no-cache"})


mount_frontend(app, resolve_frontend_dist())
