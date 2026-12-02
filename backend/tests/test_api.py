"""Integration tests for FastAPI routes with mocked Gemini & temporary local cache."""

import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings, get_settings
from app.main import app
from app.routes.api import get_firestore, get_gemini, get_paper_sources
from app.schemas.models import (
    CandidatePaper,
    PaperUrduTranslation,
    SearchResult,
    TranscribeResponse,
    UrduTranslationBundle,
)
from app.services.firestore_service import FirestoreService


class StubGemini:
    is_configured = True

    async def transcribe_and_translate(self, **kwargs):
        return TranscribeResponse(
            transcript="کیا وٹامن ڈی مفید ہے؟",
            english_query="Is vitamin D supplementation effective for type 2 diabetes?",
            detected_language="ur",
            input_type="text",
        )

    async def evaluate_search_candidates_and_refine(self, **kwargs):
        return {
            "sufficient": True,
            "relevant_estimate": 4,
            "reason": "Sufficient candidates.",
            "refined_query": "",
        }

    async def score_paper_relevance(self, **kwargs):
        return {"relevance": "Directly relevant", "relevance_reason": "Direct RCT evidence."}

    async def extract_paper_evidence(self, **kwargs):
        return {
            "main_claim": "Vitamin D modestly reduced progression to diabetes.",
            "study_type": "Randomized controlled trial",
            "sample_size": "2,423 participants",
            "stance": "Support",
            "one_line_reason": "Trial showed risk reduction in prediabetes.",
            "quotes": ["Vitamin D3 supplementation at 4000 IU daily lowered diabetes risk by 12%."],
        }

    async def synthesize_and_compare(self, **kwargs):
        return {"summary": "Trial evidence shows modest benefit for prediabetic adults."}

    async def translate_result_to_urdu(self, result: SearchResult) -> UrduTranslationBundle:
        papers_map = {
            p.paper_id: PaperUrduTranslation(
                stance_ur="تائید",
                one_line_reason_ur="تحقیق نے خطرہ کم ہونے کی نشاندہی کی۔",
                main_claim_ur="وٹامن ڈی نے ذیابیطس کی طرف منتقلی میں معمولی کمی کی۔",
                relevance_reason_ur="براہِ راست کلینیکل ٹرائل۔",
            )
            for p in result.papers
        }
        return UrduTranslationBundle(
            summary_ur="تحقیقی شواہد معمولی فائدے کی نشاندہی کرتے ہیں۔",
            verdict_summary_ur="1 تائید، 0 اختلاف، 0 غیر متعلق",
            full_text_coverage_ur="0 از 1 مکمل متن سے تجزیہ شدہ",
            papers=papers_map,
        )


class StubPaperSources:
    async def search_sources(self, query: str, **kwargs):
        return (
            [
                CandidatePaper(
                    paper_id="paper_vitd_1",
                    title="Vitamin D and Prevention of Type 2 Diabetes",
                    authors=["Pittas AG", "Dawson-Hughes B"],
                    year=2023,
                    doi="10.1056/example",
                    url="https://doi.org/10.1056/example",
                    source="europe_pmc",
                    abstract="Vitamin D3 supplementation at 4000 IU daily lowered diabetes risk by 12% in adults with prediabetes.",
                )
            ],
            ["openalex", "europe_pmc"],
        )

    async def fetch_full_text(self, paper):
        return None, None


def test_full_api_flow_and_urdu_preserves_english_quotes(tmp_path):
    settings = Settings(gemini_api_key="stub-key", allow_local_cache_fallback=True)
    fs = FirestoreService(settings)
    fs._db = None
    fs._local_cache_path = tmp_path / "cache.json"

    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_firestore] = lambda: fs
    app.dependency_overrides[get_gemini] = lambda: StubGemini()
    app.dependency_overrides[get_paper_sources] = lambda: StubPaperSources()

    try:
        client = TestClient(app)

        # 1. Health
        h = client.get("/api/health")
        assert h.status_code == 200
        assert h.json()["gemini_configured"] is True

        # 2. Transcribe Urdu text
        tr = client.post("/api/transcribe", data={"text": "کیا وٹامن ڈی مفید ہے؟"})
        assert tr.status_code == 200
        assert tr.json()["detected_language"] == "ur"
        assert "vitamin D" in tr.json()["english_query"]

        # 3. Verify claim
        vc = client.post(
            "/api/verify-claim",
            json={
                "query": "Vitamin D supplementation reduces type 2 diabetes risk",
                "original_query": "کیا وٹامن ڈی مفید ہے؟",
                "detected_language": "ur",
                "depth": "quick",
            },
        )
        assert vc.status_code == 200
        body = vc.json()
        assert body["verdict_summary_text"] == "1 support, 0 conflict, 0 unrelated"
        assert body["papers"][0]["quotes"][0]["verified"] is True
        original_quote = body["papers"][0]["quotes"][0]["text"]

        # 4. Translate to Urdu — English quote must remain untouched!
        tu = client.post("/api/translate-urdu", json={"cache_key": body["cache_key"]})
        assert tu.status_code == 200
        tu_data = tu.json()
        assert "تائید" in tu_data["urdu_translation"]["verdict_summary_ur"]
        assert "Only English quotes are verified" in tu_data["urdu_translation"]["quote_verification_note_en"]

        # Verify cached search now contains Urdu translation and unaltered English quote
        cached = client.get(f"/api/searches/{body['cache_key']}")
        assert cached.status_code == 200
        assert cached.json()["papers"][0]["quotes"][0]["text"] == original_quote
        assert cached.json()["urdu_translation"] is not None
    finally:
        app.dependency_overrides.clear()
