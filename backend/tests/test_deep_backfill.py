"""Tests for Deep Mode target=6 backfill, full-text route extraction, and stale Deep cache handling."""

import io
import json
import sys
from pathlib import Path

import httpx
import pytest
from pypdf import PdfWriter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agents.checker_agent import CheckerAgent
from app.config import Settings
from app.routes.api import CURRENT_PIPELINE_VERSION, execute_pipeline
from app.schemas.models import (
    AnalyzedPaper,
    CandidatePaper,
    SearchRequest,
    SearchResult,
    VerdictCounts,
)
from app.services.firestore_service import FirestoreService, make_cache_key
from app.services.gemini_service import GeminiService
from app.services.paper_sources import PaperSourceClient


def _make_pdf_bytes(text_body: str = "Simulated open-access clinical trial manuscript.") -> bytes:
    """Create a minimal valid single-page PDF byte payload (no text extraction needed when mocked, or valid header)."""
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def test_default_max_papers_deep_is_six():
    settings = Settings(_env_file=None)
    assert settings.max_papers_deep == 6


@pytest.mark.asyncio
async def test_deep_mode_backfills_to_six_full_text_papers_on_failures(monkeypatch):
    settings = Settings(
        _env_file=None,
        gemini_api_key="test-key",
        gemini_model="gemini-3.5-flash-lite",
        gemini_min_interval_seconds=0.0,
    )
    assert settings.max_papers_deep == 6
    gemini = GeminiService(settings)

    # 12 relevant candidates: p_no_oa has no OA route (deprioritized), p0..p3 fail full text, p4..p9 succeed, p10 skipped.
    candidates = [
        CandidatePaper(
            paper_id=f"p{i}",
            title=f"Candidate Paper {i}",
            year=2025 - i,
            url=f"https://example.org/{i}",
            source="europe_pmc" if i % 2 == 0 else "openalex",
            abstract=f"Clinical trial {i} demonstrated significant metabolic benefit across treated subjects.",
            pmcid=f"PMC9000{i}",
            is_open_access=True,
        )
        for i in range(11)
    ] + [
        CandidatePaper(
            paper_id="p_no_oa",
            title="Closed Access Newer Paper",
            year=2026,
            url="https://example.org/closed",
            source="openalex",
            abstract="Closed access abstract.",
            pmcid=None,
            is_open_access=False,
        )
    ]

    failure_reasons = {
        "p0": "no open-access link",
        "p1": "download failed",
        "p2": "timeout",
        "p3": "parse failed",
    }
    attempted_ids = []

    class StubSources:
        async def fetch_full_text_with_reason(self, paper: CandidatePaper):
            attempted_ids.append(paper.paper_id)
            if paper.paper_id in failure_reasons:
                return None, None, failure_reasons[paper.paper_id]
            ft = (
                f"Full manuscript for {paper.paper_id}. "
                f"Clinical trial {paper.paper_id[1:]} demonstrated significant metabolic benefit across treated subjects in 24-week follow-up. "
                + ("Detailed methodology and outcome tables. " * 15)
            )
            return ft, f"https://europepmc.org/{paper.pmcid}/fullTextXML", None

    async def fake_generate_json(contents, *, temperature=0.1, max_retries=3):
        prompt = str(contents)
        if "Classify the relevance of EVERY academic paper" in prompt:
            return {
                "scores": {
                    c.paper_id: {
                        "relevance": "Directly relevant",
                        "relevance_reason": "Direct trial evidence.",
                    }
                    for c in candidates
                }
            }
        return {
            "papers": {
                f"p{i}": {
                    "main_claim": f"Study p{i} confirmed metabolic improvement.",
                    "study_type": "Randomized controlled trial",
                    "sample_size": "n = 100",
                    "stance": "Support",
                    "one_line_reason": "Significant positive endpoint.",
                    "quotes": [
                        f"Clinical trial {i} demonstrated significant metabolic benefit across treated subjects in 24-week follow-up."
                    ],
                }
                for i in range(4, 10)
            }
        }

    monkeypatch.setattr(gemini, "_generate_json", fake_generate_json)

    checker = CheckerAgent(settings, StubSources(), gemini)  # type: ignore[arg-type]
    analyzed, trace = await checker.analyze_candidates_with_trace(
        query="metabolic treatment",
        mode="verify_claim",
        depth="deep",
        candidates=candidates,
    )

    assert len(analyzed) == 6
    assert all(p.text_source == "full_text" for p in analyzed)
    assert [p.paper_id for p in analyzed] == [f"p{i}" for i in range(4, 10)]
    # Stopped backfilling once 6 full-text papers succeeded (did not needlessly fetch p10 or deprioritized p_no_oa)
    assert "p10" not in attempted_ids and "p_no_oa" not in attempted_ids

    # Verify failed candidates retain exact failure reasons in trace
    trace_map = {row.paper_id: row for row in trace}
    for pid, reason in failure_reasons.items():
        assert trace_map[pid].full_text_failure_reason == reason
        assert trace_map[pid].text_used == "abstract only"


@pytest.mark.asyncio
async def test_deep_mode_uses_abstract_backup_only_when_pool_runs_out(monkeypatch):
    settings = Settings(
        _env_file=None,
        gemini_api_key="test-key",
        gemini_model="gemini-3.5-flash-lite",
        gemini_min_interval_seconds=0.0,
    )
    gemini = GeminiService(settings)

    candidates = [
        CandidatePaper(
            paper_id=f"c{i}",
            title=f"Study {i}",
            year=2024 - i,
            url=f"https://example.org/{i}",
            source="openalex",
            abstract=f"Intervention {i} reduced symptom score by {10 + i}% versus control.",
            pmcid=f"PMC100{i}" if i in {1, 4, 7} else None,
            is_open_access=True,
        )
        for i in range(8)
    ]

    class StubSources:
        async def fetch_full_text_with_reason(self, paper: CandidatePaper):
            if paper.paper_id in {"c1", "c4", "c7"}:
                return (
                    f"Full text body: Intervention {paper.paper_id[1:]} reduced symptom score by {10 + int(paper.paper_id[1:])}% versus control. "
                    + ("Methods and results details. " * 20),
                    f"https://europepmc.org/{paper.pmcid}/fullTextXML",
                    None,
                )
            return None, None, "download failed"

    async def fake_generate_json(contents, *, temperature=0.1, max_retries=3):
        prompt = str(contents)
        if "Classify the relevance of EVERY academic paper" in prompt:
            return {
                "scores": {
                    c.paper_id: {"relevance": "Directly relevant", "relevance_reason": "Relevant."}
                    for c in candidates
                }
            }
        return {
            "papers": {
                f"c{i}": {
                    "main_claim": f"Claim {i}.",
                    "study_type": None,
                    "sample_size": None,
                    "stance": "Support",
                    "one_line_reason": "Supports.",
                    "quotes": [f"Intervention {i} reduced symptom score by {10 + i}% versus control."],
                }
                for i in range(8)
            }
        }

    monkeypatch.setattr(gemini, "_generate_json", fake_generate_json)

    checker = CheckerAgent(settings, StubSources(), gemini)  # type: ignore[arg-type]
    analyzed, _ = await checker.analyze_candidates_with_trace(
        query="symptom intervention",
        mode="verify_claim",
        depth="deep",
        candidates=candidates,
    )

    assert len(analyzed) == 6
    full_text_ids = {p.paper_id for p in analyzed if p.text_source == "full_text"}
    assert full_text_ids == {"c1", "c4", "c7"}
    assert sum(1 for p in analyzed if p.text_source == "abstract_only") == 3


@pytest.mark.asyncio
async def test_openalex_extracts_pmcid_and_fulltext_routes_try_xml_then_fallbacks(monkeypatch):
    oa_payload = {
        "results": [
            {
                "title": "Vitamin D supplementation and respiratory outcomes",
                "doi": "https://doi.org/10.1000/vitd.2024",
                "publication_year": 2024,
                "abstract_inverted_index": {"Vitamin": [0], "D": [1], "reduced": [2], "infections.": [3]},
                "ids": {"pmcid": "https://pmc.ncbi.nlm.nih.gov/articles/PMC7654321/"},
                "authorships": [{"author": {"display_name": "Ali A"}}],
                "best_oa_location": {
                    "landing_page_url": "https://publisher.example.com/article/1",
                    "pdf_url": "https://publisher.example.com/article/1.pdf",
                },
                "primary_location": {"landing_page_url": "https://publisher.example.com/article/1", "is_oa": True},
                "open_access": {"is_oa": True, "oa_url": "https://publisher.example.com/article/1"},
                "locations": [
                    {
                        "is_oa": True,
                        "pdf_url": "https://repo.example.edu/bitstream/1.pdf",
                        "landing_page_url": "https://repo.example.edu/handle/1",
                    }
                ],
            }
        ]
    }

    calls = []
    sample_xml = (
        "<?xml version='1.0'?><article><body>"
        "<title>Results</title>"
        + ("<p>Vitamin D supplementation significantly reduced acute respiratory infections across randomized clinical cohorts. </p>" * 10)
        + "</body></article>"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        calls.append((url, dict(request.headers)))
        if "api.openalex.org" in url:
            return httpx.Response(200, json=oa_payload)
        if "PMC7654321/fullTextXML" in url:
            return httpx.Response(200, text=sample_xml, headers={"content-type": "application/xml"})
        return httpx.Response(404)

    settings = Settings(_env_file=None, openalex_api_key="test-oa-secret", openalex_mailto="a@b.com")
    svc = PaperSourceClient(settings)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport, headers=svc.headers) as client:
        papers = await svc._search_openalex(client, "vitamin D", 10)

    assert len(papers) == 1
    assert papers[0].pmcid == "PMC7654321"
    assert "https://repo.example.edu/bitstream/1.pdf" in papers[0].extra_oa_urls
    assert calls[0][1].get("authorization") == "Bearer test-oa-secret"

    # Now verify fetch_full_text_with_reason tries Europe PMC fullTextXML and succeeds
    real_async_client = httpx.AsyncClient

    def patched_async_client(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_async_client(*args, **kwargs)

    monkeypatch.setattr("app.services.paper_sources.httpx.AsyncClient", patched_async_client)
    ft, ft_url, failure = await svc.fetch_full_text_with_reason(papers[0])
    assert failure is None
    assert ft is not None and "acute respiratory infections" in ft
    assert ft_url == "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC7654321/fullTextXML"


@pytest.mark.asyncio
async def test_fetch_full_text_follows_citation_pdf_and_no_403_retry(monkeypatch):
    attempts_by_url = {}
    fake_pdf = _make_pdf_bytes()

    def handler(request: httpx.Request) -> httpx.Response:
        u = str(request.url)
        attempts_by_url[u] = attempts_by_url.get(u, 0) + 1
        if "blocked.pdf" in u:
            return httpx.Response(403, text="Forbidden")
        if "landing.html" in u:
            html = (
                "<html><head>"
                '<meta name="citation_pdf_url" content="/download/discovered.pdf">'
                "</head><body><p>Abstract only landing snippet.</p></body></html>"
            )
            return httpx.Response(200, text=html, headers={"content-type": "text/html"})
        if "discovered.pdf" in u:
            return httpx.Response(200, content=fake_pdf, headers={"content-type": "application/pdf"})
        return httpx.Response(404)

    real_async_client = httpx.AsyncClient

    def patched_async_client(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_async_client(*args, **kwargs)

    monkeypatch.setattr("app.services.paper_sources.httpx.AsyncClient", patched_async_client)
    monkeypatch.setattr(
        "app.services.paper_sources.extract_text_from_pdf_bytes",
        lambda _b: "Discovered PDF full manuscript body with sufficient length. " * 20,
    )

    cand = CandidatePaper(
        paper_id="p_meta",
        title="Publisher OA Landing Page",
        year=2024,
        url="https://oa-journal.org/landing.html",
        source="openalex",
        abstract="Short abstract.",
        oa_pdf_url="https://oa-journal.org/blocked.pdf",
        oa_html_url="https://oa-journal.org/landing.html",
        is_open_access=True,
    )
    svc = PaperSourceClient(Settings(_env_file=None))
    text, used_url, reason = await svc.fetch_full_text_with_reason(cand)

    assert reason is None
    assert used_url == "https://oa-journal.org/download/discovered.pdf"
    assert text is not None and "Discovered PDF full manuscript" in text
    # 403 URL must fail immediately without redundant retry sleep
    assert attempts_by_url["https://oa-journal.org/blocked.pdf"] == 1


@pytest.mark.asyncio
async def test_stale_v1_deep_cache_is_refreshed_to_target_6(tmp_path, monkeypatch):
    settings = Settings(
        _env_file=None,
        gemini_api_key="test-key",
        gemini_model="gemini-3.5-flash-lite",
        gemini_min_interval_seconds=0.0,
        allow_local_cache_fallback=True,
    )
    fs = FirestoreService(settings)
    fs._db = None
    fs._local_cache_path = tmp_path / "cache_stale.json"

    query = "Vitamin D supplementation and respiratory health"
    key = make_cache_key("research", "deep", query)

    # Save an earlier v1 Deep result with only 2 full-text papers
    stale_result = SearchResult(
        cache_key=key,
        mode="research",
        depth="deep",
        original_query=query,
        english_query=query,
        summary="Stale early result",
        verdict_counts=VerdictCounts(support=2),
        verdict_summary_text="2 support, 0 conflict, 0 unrelated",
        full_text_count=2,
        analyzed_count=2,
        full_text_coverage_text="2 of 2 analyzed from full text",
        papers=[],
        pipeline_version=1,
    )
    await fs.save_search_result(stale_result)

    candidates = [
        CandidatePaper(
            paper_id=f"d{i}",
            title=f"Deep Trial {i}",
            year=2024,
            url=f"https://example.org/d{i}",
            source="europe_pmc",
            abstract=f"Trial {i} showed vitamin D lowered infection incidence by {10 + i}%.",
            pmcid=f"PMC500{i}",
            is_open_access=True,
        )
        for i in range(6)
    ]

    class StubSources:
        async def search_sources(self, q: str, **kwargs):
            return candidates, ["europe_pmc"]

        async def fetch_full_text_with_reason(self, paper):
            return (
                f"Full manuscript: Trial {paper.paper_id[1:]} showed vitamin D lowered infection incidence by {10 + int(paper.paper_id[1:])}%. "
                + ("Extended full text paragraph. " * 20),
                f"https://europepmc.org/{paper.pmcid}/fullTextXML",
                None,
            )

    gemini = GeminiService(settings)

    async def fake_generate_json(contents, *, temperature=0.1, max_retries=3):
        prompt = str(contents)
        if "Search Agent evaluating" in prompt:
            return {"relevant_estimate": 6, "sufficient": True, "reason": "OK", "refined_query": ""}
        if "Classify the relevance of EVERY academic paper" in prompt:
            return {
                "scores": {
                    c.paper_id: {"relevance": "Directly relevant", "relevance_reason": "Direct."}
                    for c in candidates
                }
            }
        if "Analyze EVERY academic paper below" in prompt:
            return {
                "papers": {
                    f"d{i}": {
                        "main_claim": f"Vitamin D reduced infections in trial {i}.",
                        "study_type": "RCT",
                        "sample_size": "n = 200",
                        "stance": "Support",
                        "one_line_reason": "Significant reduction.",
                        "quotes": [
                            f"Trial {i} showed vitamin D lowered infection incidence by {10 + i}%."
                        ],
                    }
                    for i in range(6)
                }
            }
        return {"summary": "Refreshed 6 full-text papers."}

    monkeypatch.setattr(gemini, "_generate_json", fake_generate_json)

    fresh = await execute_pipeline(
        mode="research",
        payload=SearchRequest(query=query, depth="deep"),
        settings=settings,
        firestore_svc=fs,
        gemini_svc=gemini,
        paper_sources=StubSources(),  # type: ignore[arg-type]
    )

    assert fresh.from_cache is False
    assert fresh.pipeline_version == CURRENT_PIPELINE_VERSION
    assert fresh.analyzed_count == 6
    assert fresh.full_text_count == 6

    # Subsequent call hits the refreshed v2 cache cleanly
    cached_hit = await execute_pipeline(
        mode="research",
        payload=SearchRequest(query=query, depth="deep"),
        settings=settings,
        firestore_svc=fs,
        gemini_svc=gemini,
        paper_sources=StubSources(),  # type: ignore[arg-type]
    )
    assert cached_hit.from_cache is True
    assert cached_hit.full_text_count == 6
