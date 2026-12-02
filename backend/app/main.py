"""FastAPI application entry point."""

from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.routes.api import router as api_router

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

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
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
