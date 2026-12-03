"""FastAPI routes for transcription, research, claim verification, Urdu translation, and showcases."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import AsyncGenerator, Awaitable, Callable, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse

from app.agents.checker_agent import CheckerAgent
from app.agents.search_agent import SearchAgent
from app.config import Settings, get_settings
from app.schemas.models import (
    AnalyzedPaper,
    ClaimParts,
    ModeType,
    PaperTraceRow,
    ProgressEvent,
    SearchRequest,
    SearchResult,
    ShowcaseItem,
    TranscribeResponse,
    TranslateUrduRequest,
    TranslateUrduResponse,
    VerdictCounts,
)
from app.services.firestore_service import FirestoreService, make_cache_key
from app.services.gemini_service import GeminiService
from app.services.paper_sources import PaperSourceClient, PaperSourceService

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["research-verifier"])

CURRENT_PIPELINE_VERSION = 2

_firestore_singleton: Optional[FirestoreService] = None


def get_firestore(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> FirestoreService:
    """Provide initialized FirestoreService from app.state or singleton fallback."""
    svc = getattr(request.app.state, "firestore_service", None)
    if svc is not None:
        return svc
    global _firestore_singleton
    if _firestore_singleton is None:
        _firestore_singleton = FirestoreService(settings)
    return _firestore_singleton


def get_gemini(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> GeminiService:
    """Provide GeminiService from app.state or construct one."""
    svc = getattr(request.app.state, "gemini_service", None)
    return svc if svc is not None else GeminiService(settings)


def get_paper_sources(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> PaperSourceClient:
    """Provide PaperSourceService from app.state or construct one."""
    svc = getattr(request.app.state, "paper_source_service", None)
    return svc if svc is not None else PaperSourceService(settings)


def compute_counts(papers: List[AnalyzedPaper]) -> tuple[VerdictCounts, str, int, int, str]:
    """Compute aggregate Support/Conflict/Unrelated/unclear counts and full-text coverage text."""
    support = sum(1 for p in papers if p.stance == "Support")
    conflict = sum(1 for p in papers if p.stance == "Conflict")
    unrelated = sum(1 for p in papers if p.stance == "Unrelated")
    unclear = sum(1 for p in papers if p.stance == "unclear")
    counts = VerdictCounts(support=support, conflict=conflict, unrelated=unrelated, unclear=unclear)
    verdict_summary = f"{support} support, {conflict} conflict, {unrelated} unrelated"
    if unclear:
        verdict_summary += f", {unclear} unclear"

    analyzed_count = len(papers)
    full_text_count = sum(1 for p in papers if p.text_source == "full_text")
    coverage_text = f"{full_text_count} of {analyzed_count} analyzed from full text"
    return counts, verdict_summary, full_text_count, analyzed_count, coverage_text


async def execute_pipeline(
    *,
    mode: ModeType,
    payload: SearchRequest,
    settings: Settings,
    firestore_svc: FirestoreService,
    gemini_svc: GeminiService,
    paper_sources: PaperSourceClient,
    emit: Optional[Callable[[ProgressEvent], Awaitable[None]]] = None,
) -> SearchResult:
    """Run cache check -> SearchAgent -> CheckerAgent -> synthesis -> Firestore save."""
    cache_key = make_cache_key(mode, payload.depth, payload.query)

    if emit:
        await emit(
            ProgressEvent(stage="cache_check", message="Checking Firestore cache...", percent=5)
        )

    if not payload.bypass_cache:
        cached = await firestore_svc.get_cached_search(cache_key)
        if cached is not None:
            is_stale_deep = (
                payload.depth == "deep"
                and cached.pipeline_version < CURRENT_PIPELINE_VERSION
                and cached.full_text_count < settings.max_papers_deep
            )
            if is_stale_deep:
                logger.info(
                    "Ignoring stale v%d Deep cached result (%d/%d full text, storage=%s, key=%s); re-running.",
                    cached.pipeline_version,
                    cached.full_text_count,
                    settings.max_papers_deep,
                    firestore_svc.storage_mode,
                    cache_key,
                )
            else:
                abstract_only_count = max(0, cached.analyzed_count - cached.full_text_count)
                logger.info(
                    "Cache hit (storage=%s, key=%s, mode=%s, depth=%s): full_text=%d abstract_only=%d analyzed=%d",
                    firestore_svc.storage_mode,
                    cache_key,
                    mode,
                    payload.depth,
                    cached.full_text_count,
                    abstract_only_count,
                    cached.analyzed_count,
                )
                if emit:
                    await emit(
                        ProgressEvent(
                            stage="complete",
                            message="Loaded cached results from Firestore.",
                            completed=cached.analyzed_count,
                            total=cached.analyzed_count,
                            percent=100,
                            result=cached,
                        )
                    )
                return cached

    if not gemini_svc.is_configured:
        raise HTTPException(
            status_code=503,
            detail="GEMINI_API_KEY is not configured in backend/.env. Cannot analyze new queries.",
        )

    # 0. In Check a Claim mode, decompose claim into (subject, intervention/factor, outcome)
    claim_parts: Optional[ClaimParts] = None
    search_query = payload.query
    if mode == "verify_claim" and hasattr(gemini_svc, "decompose_claim"):
        claim_parts = await gemini_svc.decompose_claim(payload.query)
        if claim_parts.search_query.strip():
            search_query = claim_parts.search_query.strip()

    # 1. Bounded Search Agent Loop (max 3 iterations)
    search_agent = SearchAgent(settings, paper_sources, gemini_svc)

    async def on_search_progress(stage: str, msg: str, done: int, total: int) -> None:
        if emit:
            pct = 10 + int((done / max(total, 1)) * 20)
            await emit(
                ProgressEvent(
                    stage=stage,  # type: ignore[arg-type]
                    message=msg,
                    completed=done,
                    total=total,
                    percent=pct,
                )
            )

    candidates, search_logs = await search_agent.run(
        search_query, depth=payload.depth, on_progress=on_search_progress
    )

    # 2. Bounded Checker Agent Loop (max 3 retries per paper)
    checker_agent = CheckerAgent(settings, paper_sources, gemini_svc)
    total_candidates = len(candidates)

    if emit:
        mode_desc = "full text & quotes" if payload.depth == "deep" else "abstracts & quotes"
        await emit(
            ProgressEvent(
                stage="analyzing_paper",
                message=f"Screening {total_candidates} candidate papers ({mode_desc})...",
                completed=0,
                total=total_candidates,
                percent=32,
            )
        )

    async def on_paper_progress(done: int, total: int, msg: str) -> None:
        if emit:
            pct = 32 + int((done / max(total, 1)) * 55)
            await emit(
                ProgressEvent(
                    stage="analyzing_paper",
                    message=msg,
                    completed=done,
                    total=total,
                    percent=pct,
                )
            )

    analyzed_papers, trace_rows = await checker_agent.analyze_candidates_with_trace(
        query=payload.query,
        mode=mode,
        depth=payload.depth,
        candidates=candidates,
        on_progress=on_paper_progress,
    )

    # 3. Synthesize and (in research mode) compare papers against each other
    if emit:
        await emit(
            ProgressEvent(
                stage="synthesizing",
                message="Synthesizing findings and stance comparisons...",
                completed=len(analyzed_papers),
                total=len(analyzed_papers),
                percent=90,
            )
        )

    synthesis = await gemini_svc.synthesize_and_compare(
        query=payload.query, mode=mode, papers=analyzed_papers
    )
    if not isinstance(synthesis, dict):
        synthesis = {}
    if mode == "research":
        updates = synthesis.get("paper_updates")
        if isinstance(updates, dict):
            trace_by_pid = {row.paper_id: row for row in trace_rows}
            for paper in analyzed_papers:
                upd = updates.get(paper.paper_id)
                if isinstance(upd, dict):
                    stance = upd.get("stance")
                    if stance in {"Support", "Conflict", "Unrelated"}:
                        paper.stance = stance  # type: ignore[assignment]
                    if upd.get("one_line_reason"):
                        paper.one_line_reason = str(upd["one_line_reason"]).strip()
                    if paper.paper_id in trace_by_pid:
                        trace_by_pid[paper.paper_id].final_label = paper.stance
                        trace_by_pid[paper.paper_id].final_reason = paper.one_line_reason

    counts, verdict_summary, full_text_count, analyzed_count, coverage_text = compute_counts(
        analyzed_papers
    )
    summary_text = str(
        synthesis.get("summary")
        or f"Analyzed {analyzed_count} relevant papers: {verdict_summary}."
    ).strip()

    target_count = settings.max_papers_deep if payload.depth == "deep" else settings.max_papers_analyzed
    abstract_only_count = max(0, analyzed_count - full_text_count)
    logger.info(
        "Pipeline finished (mode=%s, depth=%s, storage=%s, target=%d): full_text=%d abstract_only=%d analyzed=%d",
        mode,
        payload.depth,
        firestore_svc.storage_mode,
        target_count,
        full_text_count,
        abstract_only_count,
        analyzed_count,
    )

    result = SearchResult(
        cache_key=cache_key,
        mode=mode,
        depth=payload.depth,
        original_query=(payload.original_query or payload.query).strip(),
        english_query=payload.query.strip(),
        detected_language=payload.detected_language,
        summary=summary_text,
        verdict_counts=counts,
        verdict_summary_text=verdict_summary,
        full_text_count=full_text_count,
        analyzed_count=analyzed_count,
        full_text_coverage_text=coverage_text,
        papers=analyzed_papers,
        trace=trace_rows,
        claim_parts=claim_parts,
        search_iterations=search_logs,
        pipeline_version=CURRENT_PIPELINE_VERSION,
        from_cache=False,
    )

    if emit:
        await emit(
            ProgressEvent(
                stage="saving",
                message="Saving results and quote verifications to Firestore...",
                completed=analyzed_count,
                total=analyzed_count,
                percent=96,
            )
        )

    await firestore_svc.save_search_result(result)

    if emit:
        await emit(
            ProgressEvent(
                stage="complete",
                message="Analysis complete.",
                completed=analyzed_count,
                total=analyzed_count,
                percent=100,
                result=result,
            )
        )

    return result


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.get("/health")
async def health(
    settings: Settings = Depends(get_settings),
    firestore_svc: FirestoreService = Depends(get_firestore),
) -> dict:
    """Health check reporting Gemini and Firestore status."""
    return {
        "status": "ok",
        "gemini_configured": bool(settings.gemini_api_key),
        "gemini_model": settings.gemini_model,
        "storage_mode": firestore_svc.storage_mode,
    }


@router.get("/showcase", response_model=List[ShowcaseItem])
async def list_showcases(
    firestore_svc: FirestoreService = Depends(get_firestore),
) -> List[ShowcaseItem]:
    """Return pre-seeded showcase topics for instant loading in the UI."""
    return await firestore_svc.list_showcases()


@router.get("/searches/{cache_key}", response_model=SearchResult)
async def get_cached_search(
    cache_key: str,
    firestore_svc: FirestoreService = Depends(get_firestore),
) -> SearchResult:
    """Fetch a cached search or showcase result directly by cache_key."""
    cached = await firestore_svc.get_cached_search(cache_key)
    if cached is None:
        raise HTTPException(status_code=404, detail="Cached search not found.")
    return cached


@router.post("/transcribe", response_model=TranscribeResponse)
async def transcribe_query(
    request: Request,
    gemini_svc: GeminiService = Depends(get_gemini),
) -> TranscribeResponse:
    """Transcribe spoken Urdu/English audio or normalize typed text into an English search query."""
    if not gemini_svc.is_configured:
        raise HTTPException(
            status_code=503,
            detail="GEMINI_API_KEY is not configured in backend/.env.",
        )

    content_type = request.headers.get("content-type", "").lower()
    text: Optional[str] = None
    audio_bytes: Optional[bytes] = None
    audio_mime_type: Optional[str] = None

    if "application/json" in content_type:
        body = await request.json()
        text = body.get("text")
    else:
        form = await request.form()
        raw_text = form.get("text")
        if isinstance(raw_text, str) and raw_text.strip():
            text = raw_text.strip()
        audio_file = form.get("audio")
        if audio_file is not None and hasattr(audio_file, "read"):
            audio_bytes = await audio_file.read()
            audio_mime_type = getattr(audio_file, "content_type", None) or "audio/webm"

    if not text and not audio_bytes:
        raise HTTPException(status_code=400, detail="Provide either 'text' or 'audio'.")

    try:
        if hasattr(gemini_svc, "transcribe_and_translate_query"):
            return await gemini_svc.transcribe_and_translate_query(
                text=text, audio_bytes=audio_bytes, audio_mime_type=audio_mime_type
            )
        return await gemini_svc.transcribe_and_translate(
            text=text, audio_bytes=audio_bytes, audio_mime_type=audio_mime_type
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Transcription failed")
        raise HTTPException(status_code=502, detail=f"Gemini transcription failed: {exc}") from exc


@router.post("/research", response_model=SearchResult)
async def research_topic(
    payload: SearchRequest,
    settings: Settings = Depends(get_settings),
    firestore_svc: FirestoreService = Depends(get_firestore),
    gemini_svc: GeminiService = Depends(get_gemini),
    paper_sources: PaperSourceClient = Depends(get_paper_sources),
) -> SearchResult:
    """Run Research a Topic mode with bounded Search & Checker loops."""
    return await execute_pipeline(
        mode="research",
        payload=payload,
        settings=settings,
        firestore_svc=firestore_svc,
        gemini_svc=gemini_svc,
        paper_sources=paper_sources,
    )


@router.post("/verify-claim", response_model=SearchResult)
async def verify_claim(
    payload: SearchRequest,
    settings: Settings = Depends(get_settings),
    firestore_svc: FirestoreService = Depends(get_firestore),
    gemini_svc: GeminiService = Depends(get_gemini),
    paper_sources: PaperSourceClient = Depends(get_paper_sources),
) -> SearchResult:
    """Run Check a Claim mode with bounded Search & Checker loops."""
    return await execute_pipeline(
        mode="verify_claim",
        payload=payload,
        settings=settings,
        firestore_svc=firestore_svc,
        gemini_svc=gemini_svc,
        paper_sources=paper_sources,
    )


def _stream_response(
    mode: ModeType,
    payload: SearchRequest,
    settings: Settings,
    firestore_svc: FirestoreService,
    gemini_svc: GeminiService,
    paper_sources: PaperSourceClient,
) -> StreamingResponse:
    """Stream SSE ProgressEvents while executing the pipeline."""
    queue: asyncio.Queue[Optional[ProgressEvent]] = asyncio.Queue()

    async def emit(event: ProgressEvent) -> None:
        await queue.put(event)

    async def runner() -> None:
        try:
            await execute_pipeline(
                mode=mode,
                payload=payload,
                settings=settings,
                firestore_svc=firestore_svc,
                gemini_svc=gemini_svc,
                paper_sources=paper_sources,
                emit=emit,
            )
        except HTTPException as exc:
            await queue.put(ProgressEvent(stage="error", message=str(exc.detail), percent=100))
        except Exception as exc:
            logger.exception("Streaming pipeline error")
            await queue.put(ProgressEvent(stage="error", message=str(exc), percent=100))
        finally:
            await queue.put(None)

    async def event_generator() -> AsyncGenerator[str, None]:
        task = asyncio.create_task(runner())
        try:
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=15.0)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                if item is None:
                    break
                yield f"data: {json.dumps(item.model_dump(mode='json'), ensure_ascii=False)}\n\n"
        finally:
            if not task.done():
                task.cancel()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@router.post("/research/stream")
async def research_topic_stream(
    payload: SearchRequest,
    settings: Settings = Depends(get_settings),
    firestore_svc: FirestoreService = Depends(get_firestore),
    gemini_svc: GeminiService = Depends(get_gemini),
    paper_sources: PaperSourceClient = Depends(get_paper_sources),
) -> StreamingResponse:
    """SSE streaming endpoint for Research a Topic (live progress in Quick/Deep mode)."""
    return _stream_response("research", payload, settings, firestore_svc, gemini_svc, paper_sources)


@router.post("/verify-claim/stream")
async def verify_claim_stream(
    payload: SearchRequest,
    settings: Settings = Depends(get_settings),
    firestore_svc: FirestoreService = Depends(get_firestore),
    gemini_svc: GeminiService = Depends(get_gemini),
    paper_sources: PaperSourceClient = Depends(get_paper_sources),
) -> StreamingResponse:
    """SSE streaming endpoint for Check a Claim (live progress in Quick/Deep mode)."""
    return _stream_response(
        "verify_claim", payload, settings, firestore_svc, gemini_svc, paper_sources
    )


@router.post("/translate-urdu", response_model=TranslateUrduResponse)
async def translate_urdu(
    payload: TranslateUrduRequest,
    firestore_svc: FirestoreService = Depends(get_firestore),
    gemini_svc: GeminiService = Depends(get_gemini),
) -> TranslateUrduResponse:
    """Translate summaries, one-line reasons, and verdicts to Urdu while keeping English quotes intact."""
    target_result: Optional[SearchResult] = payload.result
    cache_key = payload.cache_key or (target_result.cache_key if target_result else None)

    if cache_key:
        cached = await firestore_svc.get_cached_search(cache_key)
        if cached is not None:
            if cached.urdu_translation is not None:
                return TranslateUrduResponse(
                    cache_key=cache_key,
                    urdu_translation=cached.urdu_translation,
                    from_cache=True,
                )
            if target_result is None:
                target_result = cached

    if target_result is None:
        raise HTTPException(
            status_code=400,
            detail="Provide a valid cache_key or SearchResult payload to translate.",
        )

    if not gemini_svc.is_configured:
        raise HTTPException(
            status_code=503,
            detail="GEMINI_API_KEY is not configured in backend/.env.",
        )

    bundle = await gemini_svc.translate_result_to_urdu(target_result)
    await firestore_svc.save_urdu_translation(target_result.cache_key, bundle)
    return TranslateUrduResponse(
        cache_key=target_result.cache_key,
        urdu_translation=bundle,
        from_cache=False,
    )
