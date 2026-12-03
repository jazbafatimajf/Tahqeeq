"""Mocked tests for 5 cross-domain claims, trace rows, claim decomposition, and malformed fallbacks."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings
from app.routes.api import execute_pipeline
from app.schemas.models import CandidatePaper, SearchRequest
from app.services.firestore_service import FirestoreService
from app.services.gemini_service import GeminiService

FIVE_FIELD_CLAIMS = [
    (
        "health",
        "quick",
        "en",
        "Regular aerobic exercise reduces resting systolic blood pressure in hypertensive adults",
        "hypertensive adults",
        "aerobic exercise",
        "systolic blood pressure",
        "aerobic exercise systolic blood pressure",
        "openalex",
        "Aerobic training lowered resting systolic blood pressure by 6 mmHg across adults.",
    ),
    (
        "nutrition",
        "deep",
        "en",
        "Dietary omega-3 fatty acids lower serum triglyceride concentrations",
        "adults",
        "dietary omega-3 fatty acids",
        "serum triglycerides",
        "omega-3 fatty acids serum triglycerides",
        "europe_pmc",
        "Marine omega-3 intake reduced fasting serum triglycerides by 18% over 12 weeks.",
    ),
    (
        "computer_science",
        "quick",
        "en",
        "Quantization to 4-bit weights degrades reasoning accuracy on large language model benchmarks",
        "large language models",
        "4-bit weight quantization",
        "reasoning benchmark accuracy",
        "4-bit quantization large language model reasoning",
        "arxiv",
        "4-bit post-training quantization caused minimal loss on reasoning benchmarks in 70B models.",
    ),
    (
        "agriculture",
        "deep",
        "en",
        "Drip irrigation improves water use efficiency in semi-arid maize cultivation",
        "semi-arid maize",
        "drip irrigation",
        "water use efficiency",
        "drip irrigation maize water use efficiency",
        "openalex",
        "Subsurface drip irrigation increased maize water use efficiency by 24% in field trials.",
    ),
    (
        "urdu_translated",
        "quick",
        "ur",
        "Green tea catechin intake modestly reduces LDL cholesterol levels",
        "adults",
        "green tea catechins",
        "LDL cholesterol",
        "green tea catechins LDL cholesterol",
        "europe_pmc",
        "Daily green tea catechin supplementation reduced LDL cholesterol by 5.2 mg/dL.",
    ),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field,depth,lang,claim,subj,factor,outcome,decomposed_q,src,abstract_text",
    FIVE_FIELD_CLAIMS,
)
async def test_five_diverse_claims_mocked_pipeline_and_cached_trace(
    field,
    depth,
    lang,
    claim,
    subj,
    factor,
    outcome,
    decomposed_q,
    src,
    abstract_text,
    tmp_path,
    monkeypatch,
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
    fs._local_cache_path = tmp_path / f"cache_{field}.json"
    gemini = GeminiService(settings)

    kept_cand = CandidatePaper(
        paper_id=f"{field}_p1",
        title=f"Primary {field} study",
        year=2024,
        doi=f"10.1000/{field}.1",
        url=f"https://example.org/{field}/1",
        source=src,
        abstract=abstract_text,
    )
    offtopic_cand = CandidatePaper(
        paper_id=f"{field}_p2",
        title=f"Unrelated historical note on {field}",
        year=2019,
        doi=None,
        url=f"https://example.org/{field}/2",
        source=src,
        abstract="Editorial commentary unrelated to empirical measurements.",
    )
    search_queries_received = []

    class StubSources:
        async def search_sources(self, query: str, **kwargs):
            search_queries_received.append(query)
            return [kept_cand, offtopic_cand], [src]

        async def fetch_full_text_with_reason(self, paper):
            if depth == "deep":
                return None, None, "no open-access link"
            return None, None, None

    async def fake_generate_json(contents, *, temperature=0.1, max_retries=3):
        prompt = str(contents)
        if "Split this empirical claim" in prompt:
            return {
                "subject": subj,
                "intervention_or_factor": factor,
                "outcome": outcome,
                "search_query": decomposed_q,
            }
        if "Search Agent evaluating" in prompt:
            return {
                "relevant_estimate": 1,
                "sufficient": True,
                "reason": "Relevant study retrieved.",
                "refined_query": "",
            }
        if "Classify the relevance of EVERY academic paper" in prompt:
            return {
                "scores": {
                    kept_cand.paper_id: {
                        "relevance": "Directly relevant",
                        "relevance_reason": "Directly evaluates the claim.",
                    },
                    offtopic_cand.paper_id: {
                        "relevance": "Off-topic",
                        "relevance_reason": "Editorial commentary only.",
                    },
                }
            }
        if "Analyze EVERY academic paper below" in prompt:
            return {
                "papers": {
                    kept_cand.paper_id: {
                        "main_claim": f"Study finding for {field}.",
                        "study_type": "Randomized trial",
                        "sample_size": "n = 120",
                        "stance": "Conflict" if field == "computer_science" else "Support",
                        "one_line_reason": "Direct empirical comparison.",
                        "quotes": [abstract_text],
                    }
                }
            }
        return {"summary": f"Synthesized evidence for {field}."}

    monkeypatch.setattr(gemini, "_generate_json", fake_generate_json)

    res = await execute_pipeline(
        mode="verify_claim",
        payload=SearchRequest(
            query=claim,
            original_query="سبز چائے ایل ڈی ایل کولیسٹرول کم کرتی ہے" if lang == "ur" else claim,
            detected_language=lang,
            depth=depth,
        ),
        settings=settings,
        firestore_svc=fs,
        gemini_svc=gemini,
        paper_sources=StubSources(),  # type: ignore[arg-type]
    )

    # Search used decomposed core parts instead of raw sentence
    assert search_queries_received[0] == decomposed_q
    assert res.claim_parts is not None
    assert res.claim_parts.intervention_or_factor == factor

    # Trace records BOTH kept and off-topic candidates with full-text failure reason
    assert len(res.trace) == 2
    row_kept = next(r for r in res.trace if r.paper_id == kept_cand.paper_id)
    row_off = next(r for r in res.trace if r.paper_id == offtopic_cand.paper_id)
    assert row_kept.quote_verification_result == "verified"
    assert row_kept.text_used == "abstract only"
    if depth == "deep":
        assert row_kept.full_text_failure_reason == "no open-access link"
    assert row_off.relevance_verdict == "Off-topic"
    assert row_off.quote_verification_result == "skipped"

    # Cached copy preserves the exact trace and claim_parts
    cached = await fs.get_cached_search(res.cache_key)
    assert cached is not None
    assert len(cached.trace) == 2
    assert cached.claim_parts == res.claim_parts


@pytest.mark.asyncio
async def test_malformed_response_retries_once_then_falls_back_to_unclear(tmp_path, monkeypatch):
    settings = Settings(
        _env_file=None,
        gemini_api_key="test-key",
        gemini_model="gemini-3.5-flash-lite",
        gemini_min_interval_seconds=0.0,
        allow_local_cache_fallback=True,
    )
    fs = FirestoreService(settings)
    fs._db = None
    fs._local_cache_path = tmp_path / "cache_malformed.json"
    gemini = GeminiService(settings)

    c_good = CandidatePaper(
        paper_id="good_1",
        title="Well-formed paper",
        year=2024,
        url="https://example.org/good",
        source="openalex",
        abstract="Dietary fiber supplementation reduced fasting glucose by 8 mg/dL in adults.",
    )
    c_bad = CandidatePaper(
        paper_id="bad_1",
        title="Paper with persistently malformed model output",
        year=2023,
        url="https://example.org/bad",
        source="arxiv",
        abstract="Fiber fermentation alters short-chain fatty acids in the colon.",
    )

    class StubSources:
        async def search_sources(self, query: str, **kwargs):
            return [c_good, c_bad], ["openalex", "arxiv"]

        async def fetch_full_text_with_reason(self, paper):
            return None, None, "download failed"

    extract_calls = 0

    async def fake_generate_json(contents, *, temperature=0.1, max_retries=3):
        nonlocal extract_calls
        prompt = str(contents)
        if "Split this empirical claim" in prompt:
            return {
                "subject": "adults",
                "intervention_or_factor": "dietary fiber",
                "outcome": "fasting glucose",
                "search_query": "dietary fiber fasting glucose",
            }
        if "Search Agent evaluating" in prompt:
            return {"relevant_estimate": 2, "sufficient": True, "reason": "OK", "refined_query": ""}
        if "Classify the relevance of EVERY academic paper" in prompt:
            return {
                "scores": {
                    "good_1": {"relevance": "Directly relevant", "relevance_reason": "Matches."},
                    "bad_1": {"relevance": "Partly relevant", "relevance_reason": "Related."},
                }
            }
        if "Analyze EVERY academic paper below" in prompt:
            extract_calls += 1
            if extract_calls == 1:
                # bad_1 has invalid string entry instead of dict -> triggers strict retry once
                return {
                    "papers": {
                        "good_1": {
                            "main_claim": "Fiber reduced fasting glucose.",
                            "study_type": None,
                            "sample_size": None,
                            "stance": "Support",
                            "one_line_reason": "Glucose fell by 8 mg/dL.",
                            "quotes": [
                                "Dietary fiber supplementation reduced fasting glucose by 8 mg/dL in adults."
                            ],
                        },
                        "bad_1": "MALFORMED_NOT_A_DICT",
                    }
                }
            # On the 1 strict retry for bad_1, still malformed -> must fall back to "unclear"
            return ["still", "malformed", "strings"]
        return {"summary": "One paper supported; one paper could not be parsed cleanly."}

    monkeypatch.setattr(gemini, "_generate_json", fake_generate_json)

    res = await execute_pipeline(
        mode="verify_claim",
        payload=SearchRequest(query="Dietary fiber lowers fasting blood glucose", depth="deep"),
        settings=settings,
        firestore_svc=fs,
        gemini_svc=gemini,
        paper_sources=StubSources(),  # type: ignore[arg-type]
    )

    assert extract_calls == 2  # initial batch + exactly 1 strict retry
    assert res.verdict_counts.support == 1
    assert res.verdict_counts.unclear == 1
    bad_row = next(r for r in res.trace if r.paper_id == "bad_1")
    assert bad_row.final_label == "unclear"
    assert bad_row.full_text_failure_reason == "download failed"
