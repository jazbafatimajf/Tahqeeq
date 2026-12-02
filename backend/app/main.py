"""FastAPI application entry point."""

from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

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

# Initialize shared services and bounded agents once on app.state for serverless & local reuse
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
app.state.checker_agent = checker_agent

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router)


@app.get("/")
async def root() -> dict:
    """Root info endpoint."""
    return {
        "service": "Bilingual Research & Claim Verifier",
        "docs": "/docs",
        "health": "/api/health",
    }
