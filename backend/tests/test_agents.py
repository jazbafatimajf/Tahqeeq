"""Unit tests for bounded Search Agent and Checker Agent loops."""

import sys
from pathlib import Path
from typing import List, Optional, Tuple

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agents.checker_agent import CheckerAgent
from app.agents.search_agent import SearchAgent
from app.config import Settings
from app.schemas.models import CandidatePaper, SourceType


class FakePaperSources:
    def __init__(self, batches: List[List[CandidatePaper]], full_text: Optional[str] = None):
        self.batches = batches
        self.calls = 0
        self.full_text = full_text

    async def search_sources(
        self, query: str, sources=None, per_source_limit: int = 8
    ) -> Tuple[List[CandidatePaper], List[SourceType]]:
        idx = min(self.calls, len(self.batches) - 1)
        self.calls += 1
        return list(self.batches[idx]), ["openalex", "europe_pmc"]

    async def fetch_full_text(self, paper: CandidatePaper):
        if self.full_text:
            return self.full_text, "https://example.org/fulltext.xml"
        return None, None


class FakeGeminiForSearch:
    def __init__(self, responses: List[dict]):
        self.responses = responses
        self.calls = 0

    async def evaluate_search_candidates_and_refine(self, **kwargs):
        idx = min(self.calls, len(self.responses) - 1)
        self.calls += 1
        return self.responses[idx]


class FakeGeminiForChecker:
    def __init__(self, relevance: str, extractions: List[dict]):
        self.relevance = relevance
        self.extractions = extractions
        self.extract_calls = 0

    async def score_paper_relevance(self, **kwargs):
        return {"relevance": self.relevance, "relevance_reason": "Matches target topic."}

    async def extract_paper_evidence(self, **kwargs):
        idx = min(self.extract_calls, len(self.extractions) - 1)
        self.extract_calls += 1
        return self.extractions[idx]


def _make_candidate(i: int) -> CandidatePaper:
    return CandidatePaper(
        paper_id=f"p{i}",
        title=f"Study {i} on wheat heat stress",
        year=2024,
        url=f"https://example.org/{i}",
        source="openalex",
        abstract=f"Wheat yield declined by {10 + i}% under elevated canopy temperatures in field trials.",
    )


@pytest.mark.asyncio
async def test_search_agent_refines_then_exits_and_never_exceeds_3_iterations():
    settings = Settings(gemini_api_key="test", max_search_retries=3, min_relevant_candidates=4)
    # Always report insufficient so we verify hard cap at 3 iterations
    sources = FakePaperSources([[_make_candidate(1)], [_make_candidate(2)], [_make_candidate(3)], [_make_candidate(4)]])
    gemini = FakeGeminiForSearch(
        [
            {"sufficient": False, "relevant_estimate": 1, "reason": "Too narrow", "refined_query": "wheat heat stress"},
            {"sufficient": False, "relevant_estimate": 2, "reason": "Still low", "refined_query": "Triticum aestivum heat"},
            {"sufficient": False, "relevant_estimate": 3, "reason": "Cap reached", "refined_query": "cereal heat"},
        ]
    )
    agent = SearchAgent(settings, sources, gemini)  # type: ignore[arg-type]
    candidates, logs = await agent.run("very narrow wheat heat stress query")

    assert len(logs) == 3
    assert logs[0].decision == "refine_query"
    assert logs[1].decision == "refine_query"
    assert logs[2].decision == "exit_max_retries"
    assert sources.calls == 3
    assert len(candidates) == 3


@pytest.mark.asyncio
async def test_search_agent_exits_early_when_sufficient():
    settings = Settings(gemini_api_key="test", max_search_retries=3, min_relevant_candidates=4)
    sources = FakePaperSources([[_make_candidate(i) for i in range(6)]])
    gemini = FakeGeminiForSearch(
        [{"sufficient": True, "relevant_estimate": 6, "reason": "Enough direct matches", "refined_query": ""}]
    )
    agent = SearchAgent(settings, sources, gemini)  # type: ignore[arg-type]
    candidates, logs = await agent.run("wheat heat stress")

    assert len(logs) == 1
    assert logs[0].decision == "exit_sufficient"
    assert len(candidates) == 6


@pytest.mark.asyncio
async def test_checker_agent_retries_quote_then_succeeds():
    settings = Settings(gemini_api_key="test", max_checker_retries=3)
    cand = _make_candidate(1)
    sources = FakePaperSources([[]])
    gemini = FakeGeminiForChecker(
        relevance="Directly relevant",
        extractions=[
            {
                "main_claim": "Heat reduces wheat yield.",
                "study_type": "Field experiment",
                "sample_size": "12 cultivars",
                "stance": "Support",
                "one_line_reason": "Reports 11% yield loss.",
                "quotes": ["Paraphrased quote not actually in text."],
            },
            {
                "main_claim": "Heat reduces wheat yield.",
                "study_type": "Field experiment",
                "sample_size": "12 cultivars",
                "stance": "Support",
                "one_line_reason": "Reports 11% yield loss.",
                "quotes": ["Wheat yield declined by 11% under elevated canopy temperatures in field trials."],
            },
        ],
    )
    checker = CheckerAgent(settings, sources, gemini)  # type: ignore[arg-type]
    kept = await checker.analyze_candidates(
        query="wheat heat stress", mode="research", depth="quick", candidates=[cand]
    )

    assert len(kept) == 1
    assert gemini.extract_calls == 2
    assert kept[0].checker_retries == 1
    assert kept[0].quotes[0].verified is True
    assert kept[0].quotes[0].status == "verified"


@pytest.mark.asyncio
async def test_checker_agent_marks_unverified_after_max_3_attempts():
    settings = Settings(gemini_api_key="test", max_checker_retries=3)
    cand = _make_candidate(1)
    sources = FakePaperSources([[]])
    gemini = FakeGeminiForChecker(
        relevance="Directly relevant",
        extractions=[
            {
                "main_claim": "Heat reduces wheat yield.",
                "study_type": None,
                "sample_size": None,
                "stance": "Support",
                "one_line_reason": "Reports yield loss.",
                "quotes": ["Completely fabricated sentence that does not exist."],
            }
        ],
    )
    checker = CheckerAgent(settings, sources, gemini)  # type: ignore[arg-type]
    kept = await checker.analyze_candidates(
        query="wheat heat stress", mode="research", depth="quick", candidates=[cand]
    )

    assert len(kept) == 1
    assert gemini.extract_calls == 3
    assert kept[0].quotes[0].verified is False
    assert kept[0].quotes[0].status == "unverified"
    assert kept[0].quotes[0].text == ""
