"""Tests for batched Gemini calls, 429 retryDelay handling, concurrency=1, and env-only model config."""

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings
from app.routes.api import execute_pipeline
from app.schemas.models import CandidatePaper, SearchRequest
from app.services.firestore_service import FirestoreService
from app.services.gemini_service import (
    GeminiService,
    _extract_retry_delay_seconds,
    _is_rate_limit_error,
)


def test_model_loaded_from_env_or_example_without_hardcoded_default(monkeypatch):
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    s_default = Settings(_env_file=None, gemini_api_key="test")
    assert s_default.gemini_model == "gemini-3.5-flash-lite"

    s_override = Settings(_env_file=None, gemini_api_key="test", gemini_model="gemini-2.5-pro")
    assert s_override.gemini_model == "gemini-2.5-pro"

    config_source = (Path(__file__).resolve().parents[1] / "app" / "config.py").read_text(
        encoding="utf-8"
    )
    assert "gemini-2.5" not in config_source
    assert "gemini-3" not in config_source


def test_extract_retry_delay_parses_429_or_defaults_to_30s():
    err_with_delay = RuntimeError("429 RESOURCE_EXHAUSTED: {'retryDelay': '18s'}")
    assert _is_rate_limit_error(err_with_delay) is True
    assert _extract_retry_delay_seconds(err_with_delay, default=30.0) == 18.0

    err_prose = RuntimeError("429 Too Many Requests. Please retry in 14.5s.")
    assert _extract_retry_delay_seconds(err_prose, default=30.0) == 14.5

    err_no_delay = RuntimeError("429 RESOURCE_EXHAUSTED")
    assert _extract_retry_delay_seconds(err_no_delay, default=30.0) == 30.0


@pytest.mark.asyncio
async def test_429_retries_up_to_3_times_waiting_for_retry_delay(monkeypatch):
    settings = Settings(
        _env_file=None,
        gemini_api_key="test-key",
        gemini_model="gemini-3.5-flash-lite",
        gemini_min_interval_seconds=0.0,
    )
    svc = GeminiService(settings)

    sleep_calls = []
    attempts = 0

    async def fake_sleep(seconds: float) -> None:
        sleep_calls.append(seconds)

    async def fake_generate_content(**kwargs):
        nonlocal attempts
        attempts += 1
        if attempts <= 3:
            raise RuntimeError("429 RESOURCE_EXHAUSTED: retryDelay: 12s")
        return SimpleNamespace(text=json.dumps({"ok": True}))

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(svc._client.aio.models, "generate_content", fake_generate_content)

    res = await svc._generate_json("hello")
    assert res == {"ok": True}
    assert attempts == 4  # 1 initial + 3 retries
    assert sleep_calls == [12.0, 12.0, 12.0]


@pytest.mark.asyncio
async def test_gemini_concurrency_is_limited_to_one(monkeypatch):
    settings = Settings(
        _env_file=None,
        gemini_api_key="test-key",
        gemini_model="gemini-3.5-flash-lite",
        gemini_min_interval_seconds=0.0,
    )
    svc = GeminiService(settings)

    in_flight = 0
    max_in_flight = 0

    async def fake_generate_content(**kwargs):
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        await asyncio.sleep(0.02)
        in_flight -= 1
        return SimpleNamespace(text=json.dumps({"ok": True}))

    monkeypatch.setattr(svc._client.aio.models, "generate_content", fake_generate_content)

    results = await asyncio.gather(*(svc._generate_json(f"prompt-{i}") for i in range(4)))
    assert len(results) == 4
    assert max_in_flight == 1


@pytest.mark.asyncio
async def test_single_search_batches_relevance_and_extraction_into_4_gemini_calls(
    tmp_path, monkeypatch
):
    settings = Settings(
        _env_file=None,
        gemini_api_key="test-key",
        gemini_model="gemini-3.5-flash-lite",
        gemini_min_interval_seconds=0.0,
        allow_local_cache_fallback=True,
        max_papers_analyzed=6,
    )
    fs = FirestoreService(settings)
    fs._db = None
    fs._local_cache_path = tmp_path / "cache.json"

    gemini = GeminiService(settings)
    candidates = [
        CandidatePaper(
            paper_id=f"p{i}",
            title=f"Intermittent fasting study {i}",
            year=2024,
            url=f"https://example.org/{i}",
            source="openalex",
            abstract=f"Intermittent fasting improved working memory scores by {10 + i}% in cohort {i}.",
        )
        for i in range(8)
    ]

    class StubSources:
        async def search_sources(self, query: str, **kwargs):
            return candidates, ["openalex"]

        async def fetch_full_text(self, paper):
            return None, None

    calls_log = []

    async def fake_generate_json(contents, *, temperature=0.1, max_retries=3):
        prompt = str(contents)
        calls_log.append(prompt[:60])
        if "Search Agent evaluating" in prompt:
            return {
                "relevant_estimate": 8,
                "sufficient": True,
                "reason": "Sufficient matches.",
                "refined_query": "",
            }
        if "Classify the relevance of EVERY academic paper" in prompt:
            return {
                "scores": {
                    c.paper_id: {
                        "relevance": "Directly relevant" if i < 6 else "Off-topic",
                        "relevance_reason": "Matches fasting & memory.",
                    }
                    for i, c in enumerate(candidates)
                }
            }
        if "Analyze EVERY academic paper below" in prompt:
            return {
                "papers": {
                    f"p{i}": {
                        "main_claim": f"Intermittent fasting improved memory in study {i}.",
                        "study_type": "Cohort study",
                        "sample_size": None,
                        "stance": "Support",
                        "one_line_reason": "Positive memory effect.",
                        "quotes": [
                            f"Intermittent fasting improved working memory scores by {10 + i}% in cohort {i}."
                        ],
                    }
                    for i in range(6)
                }
            }
        return {
            "summary": "All 6 kept papers support memory benefits of intermittent fasting.",
            "paper_updates": {},
        }

    monkeypatch.setattr(gemini, "_generate_json", fake_generate_json)

    res = await execute_pipeline(
        mode="research",
        payload=SearchRequest(query="intermittent fasting memory", depth="quick"),
        settings=settings,
        firestore_svc=fs,
        gemini_svc=gemini,
        paper_sources=StubSources(),  # type: ignore[arg-type]
    )

    assert len(calls_log) == 4  # 1 search eval + 1 batch relevance + 1 batch extraction + 1 synthesis
    assert res.analyzed_count == 6
    assert res.verdict_counts.support == 6
    assert all(p.quotes[0].verified for p in res.papers)
