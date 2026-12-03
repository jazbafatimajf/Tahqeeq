"""Tests for Check a Claim mode in Quick and Deep depths, including list/results JSON shapes."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings
from app.routes.api import execute_pipeline
from app.schemas.models import CandidatePaper, SearchRequest
from app.services.firestore_service import FirestoreService
from app.services.gemini_service import GeminiService


@pytest.mark.asyncio
@pytest.mark.parametrize("depth", ["quick", "deep"])
async def test_check_a_claim_quick_and_deep_handles_list_and_results_json(
    depth, tmp_path, monkeypatch
):
    settings = Settings(
        _env_file=None,
        gemini_api_key="test-key",
        gemini_model="gemini-3.5-flash-lite",
        gemini_min_interval_seconds=0.0,
        allow_local_cache_fallback=True,
        max_papers_analyzed=5,
        max_papers_deep=5,
    )
    fs = FirestoreService(settings)
    fs._db = None
    fs._local_cache_path = tmp_path / f"cache_{depth}.json"
    gemini = GeminiService(settings)

    candidates = [
        CandidatePaper(
            paper_id="acne_vitd_1",
            title="Vitamin D supplementation in acne vulgaris: a randomized trial",
            year=2024,
            url="https://example.org/acne-1",
            source="europe_pmc",
            abstract="Oral vitamin D3 capsules improved inflammatory acne lesion counts compared with placebo.",
        ),
        CandidatePaper(
            paper_id="acne_vitd_2",
            title="Serum 25-hydroxyvitamin D levels in acne patients",
            year=2023,
            url="https://example.org/acne-2",
            source="openalex",
            abstract="Vitamin D deficiency was more common among patients with severe acne.",
        ),
    ]

    full_text_body = (
        "Introduction: Acne vulgaris is a common inflammatory skin disorder. "
        "Results: Oral vitamin D3 capsules significantly reduced inflammatory acne lesions over 12 weeks in this randomized trial. "
        + ("Additional clinical follow-up details. " * 20)
    )

    class StubSources:
        async def search_sources(self, query: str, **kwargs):
            return candidates, ["openalex", "europe_pmc"]

        async def fetch_full_text(self, paper):
            if depth == "deep" and paper.paper_id == "acne_vitd_1":
                return full_text_body, "https://example.org/acne-1/fulltext.xml"
            return None, None

    async def fake_generate_json(contents, *, temperature=0.1, max_retries=3):
        prompt = str(contents)
        if "Split this empirical claim" in prompt:
            return {
                "subject": "acne patients",
                "intervention_or_factor": "oral vitamin D capsules",
                "outcome": "acne severity",
                "search_query": "vitamin D supplementation acne",
            }
        if "Search Agent evaluating" in prompt:
            return [
                {
                    "relevant_estimate": 2,
                    "sufficient": True,
                    "reason": "Direct acne vitamin D studies found.",
                    "refined_query": "",
                }
            ]
        if "Classify the relevance of EVERY academic paper" in prompt:
            # Top-level JSON list (exact shape that triggered AttributeError before fix)
            return [
                {
                    "paper_id": "acne_vitd_1",
                    "relevance": "Directly relevant",
                    "relevance_reason": "RCT testing oral vitamin D capsules for acne.",
                },
                {
                    "paper_id": "acne_vitd_2",
                    "relevance": "Partly relevant",
                    "relevance_reason": "Observational link between vitamin D status and acne.",
                },
            ]
        if "Analyze EVERY academic paper below" in prompt:
            quote_1 = (
                "Oral vitamin D3 capsules significantly reduced inflammatory acne lesions over 12 weeks in this randomized trial."
                if depth == "deep"
                else "Oral vitamin D3 capsules improved inflammatory acne lesion counts compared with placebo."
            )
            # Wrapped inside {"results": [...]} list
            return {
                "results": [
                    {
                        "paper_id": "acne_vitd_1",
                        "main_claim": "Oral vitamin D3 capsules reduced inflammatory acne lesions.",
                        "study_type": "Randomized controlled trial",
                        "sample_size": None,
                        "stance": "Support",
                        "one_line_reason": "Supplementation lowered inflammatory lesion counts.",
                        "quotes": [quote_1],
                    },
                    {
                        "paper_id": "acne_vitd_2",
                        "main_claim": "Low serum vitamin D correlates with severe acne.",
                        "study_type": "Observational study",
                        "sample_size": None,
                        "stance": "Support",
                        "one_line_reason": "Deficiency is linked to worse acne severity.",
                        "quotes": [
                            "Vitamin D deficiency was more common among patients with severe acne."
                        ],
                    },
                ]
            }
        # Top-level list for synthesis
        return [
            {
                "summary": "Available trial and observational evidence supports a benefit of vitamin D for acne."
            }
        ]

    monkeypatch.setattr(gemini, "_generate_json", fake_generate_json)

    res = await execute_pipeline(
        mode="verify_claim",
        payload=SearchRequest(
            query="Drinking Vitamin D capsules is good for acne",
            depth=depth,
        ),
        settings=settings,
        firestore_svc=fs,
        gemini_svc=gemini,
        paper_sources=StubSources(),  # type: ignore[arg-type]
    )

    assert res.mode == "verify_claim"
    assert res.depth == depth
    assert res.analyzed_count == 2
    assert res.verdict_counts.support == 2
    assert all(p.quotes[0].verified for p in res.papers)
    if depth == "deep":
        assert res.full_text_count == 1
        assert any(p.text_source == "full_text" for p in res.papers)
    else:
        assert res.full_text_count == 0
        assert all(p.text_source == "abstract_only" for p in res.papers)
