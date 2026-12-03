"""Bounded Search Agent loop (max 3 iterations) across OpenAlex, arXiv, and Europe PMC."""

from __future__ import annotations

import logging
import re
from typing import Awaitable, Callable, List, Optional, Tuple

from app.config import Settings
from app.schemas.models import CandidatePaper, DepthType, SearchIterationLog
from app.services.gemini_service import GeminiService
from app.services.paper_sources import PaperSourceClient, deduplicate_candidates, has_fulltext_route

logger = logging.getLogger(__name__)

ProgressCallback = Optional[Callable[[str, str, int, int], Awaitable[None]]]


def _fallback_broaden_query(query: str, iteration: int) -> str:
    """Deterministic fallback query broadening if Gemini returns an identical query."""
    words = re.findall(r"[A-Za-z0-9\-]+", query)
    stop = {"the", "a", "an", "in", "on", "of", "for", "and", "or", "with", "does", "do", "is", "are"}
    keywords = [w for w in words if w.lower() not in stop]
    if iteration == 1 and len(keywords) > 5:
        return " ".join(keywords[:5])
    if len(keywords) > 3:
        return " ".join(keywords[:3])
    return query


class SearchAgent:
    """Retrieves and refines academic candidate papers with a strict maximum of 3 iterations."""

    def __init__(
        self,
        settings: Settings,
        paper_sources: PaperSourceClient,
        gemini: GeminiService,
    ) -> None:
        self.settings = settings
        self.paper_sources = paper_sources
        self.gemini = gemini

    async def run(
        self,
        english_query: str,
        *,
        depth: DepthType = "quick",
        on_progress: ProgressCallback = None,
    ) -> Tuple[List[CandidatePaper], List[SearchIterationLog]]:
        """Execute bounded search loop (max 3 iterations / retries < 3)."""
        max_iterations = min(max(self.settings.max_search_retries, 1), 3)
        per_source_limit = 12 if depth == "deep" else 8
        current_query = english_query.strip()
        seen_queries = {current_query.lower()}
        all_candidates: List[CandidatePaper] = []
        logs: List[SearchIterationLog] = []

        retries = 0
        while retries < max_iterations:
            iteration = retries + 1
            if on_progress:
                stage = "searching" if iteration == 1 else "search_retry"
                await on_progress(
                    stage,
                    f"Searching OpenAlex, arXiv & Europe PMC (pass {iteration}/{max_iterations}): “{current_query}”",
                    iteration - 1,
                    max_iterations,
                )

            batch, sources_queried = await self.paper_sources.search_sources(
                current_query, per_source_limit=per_source_limit
            )
            all_candidates = deduplicate_candidates(all_candidates + batch)

            # Evaluate candidate sufficiency via Gemini (with safe fallback)
            sufficient = False
            reason = ""
            refined_query = ""
            try:
                eval_result = await self.gemini.evaluate_search_candidates_and_refine(
                    original_query=english_query,
                    current_query=current_query,
                    candidates=all_candidates,
                    iteration=iteration,
                )
                relevant_est = int(eval_result.get("relevant_estimate") or 0)
                sufficient = bool(eval_result.get("sufficient")) and len(all_candidates) >= 4
                if relevant_est >= self.settings.min_relevant_candidates and len(all_candidates) >= 5:
                    sufficient = True
                reason = str(eval_result.get("reason") or "").strip()
                refined_query = str(eval_result.get("refined_query") or "").strip()
            except Exception as exc:
                logger.warning("Search evaluation fallback at iteration %d: %s", iteration, exc)
                sufficient = len(all_candidates) >= self.settings.min_relevant_candidates
                reason = (
                    f"Retrieved {len(all_candidates)} unique candidates with abstracts."
                    if sufficient
                    else f"Only {len(all_candidates)} candidates retrieved; broadening query."
                )

            oa_routable_count = sum(1 for c in all_candidates if has_fulltext_route(c))
            if (
                sufficient
                and depth == "deep"
                and oa_routable_count < self.settings.max_papers_deep
                and retries + 1 < max_iterations
            ):
                sufficient = False
                reason = (
                    f"Only {oa_routable_count}/{self.settings.max_papers_deep} candidates have open-access full-text links; "
                    "running another pass for deep-mode backfill."
                )

            # Decision branch
            if sufficient:
                logs.append(
                    SearchIterationLog(
                        iteration=iteration,
                        query_used=current_query,
                        sources_queried=sources_queried,
                        candidates_found=len(batch),
                        total_unique_candidates=len(all_candidates),
                        decision="exit_sufficient",
                        reason=reason or "Sufficient relevant candidate papers retrieved.",
                    )
                )
                break

            if retries + 1 >= max_iterations:
                logs.append(
                    SearchIterationLog(
                        iteration=iteration,
                        query_used=current_query,
                        sources_queried=sources_queried,
                        candidates_found=len(batch),
                        total_unique_candidates=len(all_candidates),
                        decision="exit_max_retries",
                        reason=reason or "Reached maximum search iterations (3).",
                    )
                )
                break

            # Prepare next refined query
            next_query = refined_query
            if not next_query or next_query.lower() in seen_queries:
                next_query = _fallback_broaden_query(current_query, iteration)
            if next_query.lower() in seen_queries:
                logs.append(
                    SearchIterationLog(
                        iteration=iteration,
                        query_used=current_query,
                        sources_queried=sources_queried,
                        candidates_found=len(batch),
                        total_unique_candidates=len(all_candidates),
                        decision="exit_max_retries",
                        reason="No distinct query refinement left; proceeding with retrieved candidates.",
                    )
                )
                break

            logs.append(
                SearchIterationLog(
                    iteration=iteration,
                    query_used=current_query,
                    sources_queried=sources_queried,
                    candidates_found=len(batch),
                    total_unique_candidates=len(all_candidates),
                    decision="refine_query",
                    reason=reason or f"Too few strong candidates; refining to '{next_query}'.",
                )
            )
            seen_queries.add(next_query.lower())
            current_query = next_query
            retries += 1

        max_pool = (
            max(self.settings.max_papers_analyzed + 14, self.settings.max_papers_deep * 4, 24)
            if depth == "deep"
            else max(self.settings.max_papers_analyzed + 4, 12)
        )
        return all_candidates[:max_pool], logs
