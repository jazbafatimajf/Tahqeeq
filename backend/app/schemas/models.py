"""Pydantic schemas for requests, responses, agent states, and Firestore documents."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field


ModeType = Literal["research", "verify_claim"]
DepthType = Literal["quick", "deep"]
StanceType = Literal["Support", "Conflict", "Unrelated", "unclear"]
RelevanceType = Literal["Directly relevant", "Partly relevant", "Off-topic", "unclear"]
SourceType = Literal["openalex", "arxiv", "europe_pmc"]
TextSourceType = Literal["full_text", "abstract_only"]


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Transcription & Query Preprocessing
# ---------------------------------------------------------------------------


class TranscribeResponse(BaseModel):
    """Result returned by POST /api/transcribe for user review before search."""

    transcript: str
    english_query: str
    detected_language: Literal["ur", "en", "mixed"] = "en"
    input_type: Literal["audio", "text"] = "text"


# ---------------------------------------------------------------------------
# Paper & Quote Verification Models
# ---------------------------------------------------------------------------


class CandidatePaper(BaseModel):
    """Raw normalized paper retrieved from OpenAlex, arXiv, or Europe PMC."""

    paper_id: str
    title: str
    authors: List[str] = Field(default_factory=list)
    year: Optional[int] = None
    doi: Optional[str] = None
    url: str
    source: SourceType
    abstract: str = ""
    pmcid: Optional[str] = None
    arxiv_id: Optional[str] = None
    oa_pdf_url: Optional[str] = None
    oa_html_url: Optional[str] = None
    extra_oa_urls: List[str] = Field(default_factory=list)
    is_open_access: bool = False


class VerifiedQuote(BaseModel):
    """A quote extracted from a paper along with verbatim verification status."""

    text: str
    verified: bool
    status: Literal["verified", "unverified"]
    match_start: Optional[int] = None
    match_end: Optional[int] = None
    matched_in: Optional[Literal["full_text", "abstract"]] = None
    retries_used: int = 0


class AnalyzedPaper(BaseModel):
    """Paper evaluated by the Checker Agent with verified quotes and stance."""

    paper_id: str
    title: str
    authors: List[str] = Field(default_factory=list)
    year: Optional[int] = None
    doi: Optional[str] = None
    url: str
    source: SourceType
    text_source: TextSourceType
    full_text_url: Optional[str] = None
    relevance: Literal["Directly relevant", "Partly relevant", "unclear"]
    relevance_reason: str
    stance: StanceType
    one_line_reason: str
    main_claim: str
    study_type: Optional[str] = None
    sample_size: Optional[str] = None
    text_excerpt: str = ""
    quotes: List[VerifiedQuote] = Field(default_factory=list)
    checker_retries: int = 0


# ---------------------------------------------------------------------------
# Bounded Search Agent Trace
# ---------------------------------------------------------------------------


class SearchIterationLog(BaseModel):
    """Audit trace for one iteration of the bounded Search Agent loop."""

    iteration: int
    query_used: str
    sources_queried: List[SourceType]
    candidates_found: int
    total_unique_candidates: int
    decision: Literal["exit_sufficient", "refine_query", "exit_max_retries"]
    reason: str


# ---------------------------------------------------------------------------
# Research / Verify Claim Requests & Responses
# ---------------------------------------------------------------------------


class SearchRequest(BaseModel):
    """Request payload for POST /api/research and POST /api/verify-claim."""

    query: str = Field(..., min_length=2, description="English search/claim query (edited or confirmed)")
    original_query: Optional[str] = Field(
        default=None, description="Original Urdu or English text/transcript before translation"
    )
    detected_language: Literal["ur", "en", "mixed"] = "en"
    depth: DepthType = "quick"
    bypass_cache: bool = False


class ClaimParts(BaseModel):
    """Decomposed components of a claim used to build academic search queries."""

    subject: str = ""
    intervention_or_factor: str = ""
    outcome: str = ""
    search_query: str = ""


class PaperTraceRow(BaseModel):
    """Per-paper audit row recorded for every candidate screened in a search."""

    paper_id: str
    title: str
    year: Optional[int] = None
    doi: Optional[str] = None
    source: SourceType
    relevance_verdict: RelevanceType
    relevance_reason: str
    text_used: Literal["full text", "abstract only"]
    full_text_failure_reason: Optional[str] = None
    extracted_claim: Optional[str] = None
    study_type: Optional[str] = None
    sample_size: Optional[str] = None
    quote_verification_result: Literal["verified", "unverified", "skipped"]
    quote_verification_reason: str
    final_label: str
    final_reason: str


class VerdictCounts(BaseModel):
    """Aggregate stance counts across analyzed papers."""

    support: int = 0
    conflict: int = 0
    unrelated: int = 0
    unclear: int = 0


class PaperUrduTranslation(BaseModel):
    """Urdu translation of a single paper's summary fields (never quotes)."""

    stance_ur: str
    one_line_reason_ur: str
    main_claim_ur: str
    relevance_reason_ur: str = ""


class UrduTranslationBundle(BaseModel):
    """Urdu translation payload persisted alongside a search result."""

    summary_ur: str
    verdict_summary_ur: str
    full_text_coverage_ur: str
    papers: Dict[str, PaperUrduTranslation] = Field(default_factory=dict)
    quote_verification_note_en: str = (
        "Original English quote (verified against source text). Only English quotes are verified."
    )
    quote_verification_note_ur: str = (
        "اصل انگریزی اقتباس (ماخذ متن سے تصدیق شدہ) — صرف انگریزی اقتباسات کی اصل تحریر سے تصدیق کی گئی ہے۔"
    )
    translated_at: str = Field(default_factory=utc_now_iso)


class SearchResult(BaseModel):
    """Full result returned by /api/research and /api/verify-claim and cached in Firestore."""

    cache_key: str
    mode: ModeType
    depth: DepthType
    original_query: str
    english_query: str
    detected_language: Literal["ur", "en", "mixed"] = "en"
    summary: str
    verdict_counts: VerdictCounts
    verdict_summary_text: str
    full_text_count: int
    analyzed_count: int
    full_text_coverage_text: str
    papers: List[AnalyzedPaper] = Field(default_factory=list)
    trace: List[PaperTraceRow] = Field(default_factory=list)
    claim_parts: Optional[ClaimParts] = None
    search_iterations: List[SearchIterationLog] = Field(default_factory=list)
    urdu_translation: Optional[UrduTranslationBundle] = None
    pipeline_version: int = 1
    from_cache: bool = False
    is_showcase: bool = False
    showcase_label: Optional[str] = None
    showcase_tag: Optional[str] = None
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


# ---------------------------------------------------------------------------
# Urdu Translation Endpoint
# ---------------------------------------------------------------------------


class TranslateUrduRequest(BaseModel):
    """Request payload for POST /api/translate-urdu."""

    cache_key: Optional[str] = None
    result: Optional[SearchResult] = None


class TranslateUrduResponse(BaseModel):
    """Response payload returning Urdu translations while preserving English quotes."""

    cache_key: str
    urdu_translation: UrduTranslationBundle
    from_cache: bool = False


# ---------------------------------------------------------------------------
# Showcase Metadata
# ---------------------------------------------------------------------------


class ShowcaseItem(BaseModel):
    """Lightweight metadata for quick-select showcase chips in the UI."""

    cache_key: str
    label: str
    tag: str
    mode: ModeType
    depth: DepthType
    original_query: str
    english_query: str
    detected_language: Literal["ur", "en", "mixed"]
    verdict_summary_text: str
    full_text_coverage_text: str
    analyzed_count: int


# ---------------------------------------------------------------------------
# Streaming Progress Event
# ---------------------------------------------------------------------------


class ProgressEvent(BaseModel):
    """SSE event emitted during search and Deep mode full-text analysis."""

    stage: Literal[
        "cache_check",
        "searching",
        "search_retry",
        "analyzing_paper",
        "synthesizing",
        "saving",
        "complete",
        "error",
    ]
    message: str
    completed: int = 0
    total: int = 0
    percent: int = 0
    result: Optional[SearchResult] = None
