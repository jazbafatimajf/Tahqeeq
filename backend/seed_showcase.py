"""Seed script that pre-runs 4 curated showcase queries and persists them to Firestore.

Includes an Urdu claim query and Pakistan-relevant topics (wheat heat stress, dengue)
so demos load instantaneously even if external APIs are slow.

Usage:
    cd backend
    python seed_showcase.py
"""

from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path
from typing import Dict, List

from dotenv import load_dotenv

# Ensure backend/ is on sys.path when executed directly
BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

load_dotenv(BACKEND_DIR / ".env")

from app.config import get_settings
from app.routes.api import execute_pipeline
from app.schemas.models import SearchRequest
from app.services.firestore_service import FirestoreService
from app.services.gemini_service import GeminiService
from app.services.paper_sources import PaperSourceClient

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("seed_showcase")

SHOWCASE_DEFINITIONS: List[Dict] = [
    {
        "label": "وٹامن ڈی اور ذیابیطس (Urdu Claim)",
        "tag": "Urdu · Check Claim",
        "mode": "verify_claim",
        "depth": "deep",
        "original_query": "کیا وٹامن ڈی سپلیمنٹس ٹائپ 2 ذیابیطس کا خطرہ کم کرتے ہیں؟",
        "english_query": "Vitamin D supplementation reduces risk of type 2 diabetes",
        "detected_language": "ur",
    },
    {
        "label": "Heat Stress & Wheat Yield (Pakistan)",
        "tag": "Pakistan · Research",
        "mode": "research",
        "depth": "deep",
        "original_query": "Heat stress impact on wheat yield in Pakistan and South Asia",
        "english_query": "Heat stress impact on wheat yield in Pakistan and South Asia",
        "detected_language": "en",
    },
    {
        "label": "Dengue Control & Wolbachia",
        "tag": "Public Health · Check Claim",
        "mode": "verify_claim",
        "depth": "quick",
        "original_query": "Wolbachia mosquito releases significantly reduce human dengue incidence",
        "english_query": "Wolbachia mosquito releases significantly reduce human dengue incidence",
        "detected_language": "en",
    },
    {
        "label": "LLMs in Clinical Diagnosis",
        "tag": "AI & Medicine · Research",
        "mode": "research",
        "depth": "quick",
        "original_query": "Large language models diagnostic accuracy in clinical medicine",
        "english_query": "Large language models diagnostic accuracy in clinical medicine",
        "detected_language": "en",
    },
]


async def seed_all() -> int:
    """Pre-run all showcase queries, generate Urdu translations, and save to Firestore."""
    settings = get_settings()
    firestore_svc = FirestoreService(settings)
    gemini_svc = GeminiService(settings)
    paper_sources = PaperSourceClient(settings)

    if not gemini_svc.is_configured:
        logger.error(
            "GEMINI_API_KEY is missing in backend/.env. Set GEMINI_API_KEY before running seed_showcase.py."
        )
        return 1

    logger.info("Storage backend: %s", firestore_svc.storage_mode)
    failures = 0

    for item in SHOWCASE_DEFINITIONS:
        logger.info("Seeding showcase: %s (%s / %s)", item["label"], item["mode"], item["depth"])
        try:
            req = SearchRequest(
                query=item["english_query"],
                original_query=item["original_query"],
                detected_language=item["detected_language"],
                depth=item["depth"],
                bypass_cache=True,
            )
            result = await execute_pipeline(
                mode=item["mode"],
                payload=req,
                settings=settings,
                firestore_svc=firestore_svc,
                gemini_svc=gemini_svc,
                paper_sources=paper_sources,
            )
            result.is_showcase = True
            result.showcase_label = item["label"]
            result.showcase_tag = item["tag"]

            # Pre-compute Urdu translation so Urdu toggle is also instant
            urdu_bundle = await gemini_svc.translate_result_to_urdu(result)
            result.urdu_translation = urdu_bundle

            await firestore_svc.save_search_result(result)
            logger.info(
                "Saved showcase '%s': %s | %s",
                item["label"],
                result.verdict_summary_text,
                result.full_text_coverage_text,
            )
        except Exception as exc:
            failures += 1
            logger.exception("Failed seeding showcase '%s': %s", item["label"], exc)

    if failures:
        logger.warning("Completed with %d failure(s).", failures)
        return 1
    logger.info("Successfully seeded all %d showcase queries.", len(SHOWCASE_DEFINITIONS))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(seed_all()))
