"""Bounded Checker Agent loop (max 3 retries per paper) with verbatim quote verification."""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Awaitable, Callable, List, Optional, Tuple

from app.config import Settings
from app.schemas.models import (
    AnalyzedPaper,
    CandidatePaper,
    DepthType,
    ModeType,
    StanceType,
    VerifiedQuote,
)
from app.services.gemini_service import GeminiService
from app.services.paper_sources import PaperSourceClient

logger = logging.getLogger(__name__)

PaperProgressCallback = Optional[Callable[[int, int, str], Awaitable[None]]]


def _normalize_char_map(text: str) -> Tuple[str, List[int]]:
    """Normalize text for fuzzy-whitespace matching while mapping back to original indices."""
    norm_chars: List[str] = []
    index_map: List[int] = []
    prev_space = True

    replacements = {
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
        "–": "-",
        "—": "-",
        "\u00a0": " ",
    }

    for idx, ch in enumerate(text):
        mapped = replacements.get(ch, ch)
        if mapped.isspace():
            if not prev_space:
                norm_chars.append(" ")
                index_map.append(idx)
                prev_space = True
        else:
            norm_chars.append(mapped.lower())
            index_map.append(idx)
            prev_space = False

    if norm_chars and norm_chars[-1] == " ":
        norm_chars.pop()
        index_map.pop()

    return "".join(norm_chars), index_map


def verify_quote_in_text(
    quote: str, source_text: str
) -> Tuple[bool, Optional[int], Optional[int], str]:
    """Verify a quote directly against source_text using exact and normalized fuzzy-whitespace match.

    Returns (verified, match_start, match_end, verbatim_text_from_source).
    """
    cleaned_quote = quote.strip().strip('"').strip("'").strip()
    if len(cleaned_quote) < 12 or not source_text:
        return False, None, None, cleaned_quote

    # 1. Exact substring match
    exact_idx = source_text.find(cleaned_quote)
    if exact_idx != -1:
        end_idx = exact_idx + len(cleaned_quote)
        return True, exact_idx, end_idx, source_text[exact_idx:end_idx]

    # 2. Normalized whitespace/punctuation-quote match mapped back to original offsets
    norm_source, idx_map = _normalize_char_map(source_text)
    norm_quote, _ = _normalize_char_map(cleaned_quote)
    if len(norm_quote) >= 12:
        norm_pos = norm_source.find(norm_quote)
        if norm_pos != -1:
            orig_start = idx_map[norm_pos]
            norm_end_idx = min(norm_pos + len(norm_quote) - 1, len(idx_map) - 1)
            orig_end = idx_map[norm_end_idx] + 1
            return True, orig_start, orig_end, source_text[orig_start:orig_end]

    # 3. Token-level fuzzy-whitespace regex (handles minor hyphenation / line-break artifacts in PDFs)
    tokens = re.findall(r"[A-Za-z0-9]+", cleaned_quote)
    if len(tokens) >= 5:
        pattern = r"[\W_]+".join(re.escape(tok) for tok in tokens)
        match = re.search(pattern, source_text, flags=re.IGNORECASE)
        if match:
            return True, match.start(), match.end(), source_text[match.start() : match.end()]

    return False, None, None, cleaned_quote


def build_text_excerpt(
    source_text: str,
    quotes: List[VerifiedQuote],
    matched_in: str,
    window_chars: int = 950,
) -> Tuple[str, List[VerifiedQuote]]:
    """Build a readable excerpt containing verified quotes and recompute offsets relative to excerpt."""
    if not source_text:
        return "", quotes

    verified_quotes = [q for q in quotes if q.verified and q.match_start is not None and q.match_end is not None]
    if not verified_quotes:
        excerpt = source_text[:window_chars].strip()
        if len(source_text) > window_chars:
            excerpt += "…"
        return excerpt, quotes

    anchor = verified_quotes[0]
    assert anchor.match_start is not None and anchor.match_end is not None
    half_pad = max((window_chars - (anchor.match_end - anchor.match_start)) // 2, 180)
    start = max(0, anchor.match_start - half_pad)
    end = min(len(source_text), anchor.match_end + half_pad)

    # Snap start/end cleanly to word boundaries when truncated
    if start > 0:
        next_space = source_text.find(" ", start)
        if next_space != -1 and next_space < anchor.match_start:
            start = next_space + 1
    if end < len(source_text):
        prev_space = source_text.rfind(" ", anchor.match_end, end)
        if prev_space != -1:
            end = prev_space

    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(source_text) else ""
    core = source_text[start:end]
    excerpt = f"{prefix}{core}{suffix}"
    offset_shift = len(prefix) - start

    updated_quotes: List[VerifiedQuote] = []
    for q in quotes:
        if q.verified and q.match_start is not None and q.match_end is not None:
            rel_start = q.match_start + offset_shift
            rel_end = q.match_end + offset_shift
            if 0 <= rel_start < rel_end <= len(excerpt):
                updated_quotes.append(
                    q.model_copy(
                        update={
                            "match_start": rel_start,
                            "match_end": rel_end,
                            "matched_in": matched_in,
                        }
                    )
                )
            else:
                updated_quotes.append(
                    q.model_copy(update={"match_start": None, "match_end": None, "matched_in": matched_in})
                )
        else:
            updated_quotes.append(q)

    return excerpt, updated_quotes


class CheckerAgent:
    """Evaluates paper relevance, fetches full text in Deep mode, and verifies quotes (max 3 retries)."""

    def __init__(
        self,
        settings: Settings,
        paper_sources: PaperSourceClient,
        gemini: GeminiService,
    ) -> None:
        self.settings = settings
        self.paper_sources = paper_sources
        self.gemini = gemini

    async def analyze_candidates(
        self,
        *,
        query: str,
        mode: ModeType,
        depth: DepthType,
        candidates: List[CandidatePaper],
        on_progress: PaperProgressCallback = None,
    ) -> List[AnalyzedPaper]:
        """Screen and analyze candidate papers concurrently with bounded per-paper verification loops."""
        if not candidates:
            return []

        target_max = (
            self.settings.max_papers_deep
            if depth == "deep"
            else self.settings.max_papers_analyzed
        )
        pool = (
            candidates[: target_max + 2]
            if depth == "deep"
            else candidates
        )

        sem = asyncio.Semaphore(5 if depth == "deep" else 4)
        total = len(pool)
        completed = 0
        lock = asyncio.Lock()

        async def process_one(candidate: CandidatePaper) -> Optional[AnalyzedPaper]:
            nonlocal completed
            async with sem:
                try:
                    analyzed = await self._analyze_single_paper(
                        query=query, mode=mode, depth=depth, candidate=candidate
                    )
                except Exception as exc:
                    logger.warning("Checker failed for paper %s: %s", candidate.paper_id, exc)
                    analyzed = None

                async with lock:
                    completed += 1
                    if on_progress:
                        status_msg = (
                            f"Analyzed {completed}/{total}: {candidate.title[:70]}"
                            if analyzed
                            else f"Screened {completed}/{total}: {candidate.title[:70]}"
                        )
                        await on_progress(completed, total, status_msg)
                return analyzed

        results = await asyncio.gather(*(process_one(c) for c in pool))
        kept = [r for r in results if r is not None]
        # Prefer Directly relevant papers and Full text papers first
        kept.sort(
            key=lambda p: (
                0 if p.relevance == "Directly relevant" else 1,
                0 if p.text_source == "full_text" else 1,
                -(p.year or 0),
            )
        )
        return kept[:target_max]

    async def _analyze_single_paper(
        self,
        *,
        query: str,
        mode: ModeType,
        depth: DepthType,
        candidate: CandidatePaper,
    ) -> Optional[AnalyzedPaper]:
        # Step 1: Score relevance and drop Off-topic papers
        rel_data = await self.gemini.score_paper_relevance(
            query=query, title=candidate.title, abstract=candidate.abstract
        )
        relevance = rel_data["relevance"]
        if relevance == "Off-topic":
            return None
        relevance_reason = rel_data["relevance_reason"]

        # Step 2: Acquire text (Abstract only vs. Deep full-text retrieval)
        analysis_text = candidate.abstract
        text_source: str = "abstract_only"
        matched_in: str = "abstract"
        full_text_url: Optional[str] = None

        if depth == "deep":
            try:
                fetched_text, fetched_url = await asyncio.wait_for(
                    self.paper_sources.fetch_full_text(candidate),
                    timeout=min(self.settings.fulltext_timeout_seconds, 14.0),
                )
            except asyncio.TimeoutError:
                logger.debug("Full-text fetch timed out for %s; falling back to abstract.", candidate.paper_id)
                fetched_text, fetched_url = None, None
            if fetched_text:
                analysis_text = fetched_text
                text_source = "full_text"
                matched_in = "full_text"
                full_text_url = fetched_url

        # Step 3 & 4: Bounded extraction + verbatim quote verification loop (max 3 retries)
        max_attempts = min(max(self.settings.max_checker_retries, 1), 3)
        retries = 0
        failed_quotes: Optional[List[str]] = None
        extracted: dict = {}
        verified_quotes: List[VerifiedQuote] = []

        while retries < max_attempts:
            extracted = await self.gemini.extract_paper_evidence(
                query=query,
                mode=mode,
                title=candidate.title,
                paper_text=analysis_text,
                previous_failed_quotes=failed_quotes,
            )

            raw_quotes = [str(q).strip() for q in (extracted.get("quotes") or []) if str(q).strip()]
            current_quotes: List[VerifiedQuote] = []
            current_failed: List[str] = []

            for raw_q in raw_quotes[:2]:
                is_ok, start, end, matched_txt = verify_quote_in_text(raw_q, analysis_text)
                if is_ok:
                    current_quotes.append(
                        VerifiedQuote(
                            text=matched_txt,
                            verified=True,
                            status="verified",
                            match_start=start,
                            match_end=end,
                            matched_in=matched_in,  # type: ignore[arg-type]
                            retries_used=retries,
                        )
                    )
                else:
                    current_failed.append(raw_q)
                    current_quotes.append(
                        VerifiedQuote(
                            text=raw_q,
                            verified=False,
                            status="unverified",
                            match_start=None,
                            match_end=None,
                            matched_in=None,
                            retries_used=retries,
                        )
                    )

            verified_quotes = current_quotes
            has_verified = any(q.verified for q in current_quotes)
            all_verified = has_verified and not current_failed

            # Decision branch: exit if all extracted quotes verified verbatim, else retry up to max_attempts
            if all_verified:
                break
            if retries + 1 >= max_attempts:
                break

            failed_quotes = current_failed or ["No verbatim quote provided"]
            retries += 1

        # Hide unverified quote text if verified quotes exist; if none verified, keep explicit unverified status
        any_verified = any(q.verified for q in verified_quotes)
        if any_verified:
            final_quotes = [q for q in verified_quotes if q.verified]
        else:
            final_quotes = [
                VerifiedQuote(
                    text="",
                    verified=False,
                    status="unverified",
                    match_start=None,
                    match_end=None,
                    matched_in=None,
                    retries_used=retries,
                )
            ]

        excerpt, final_quotes = build_text_excerpt(analysis_text, final_quotes, matched_in)

        stance_raw = str(extracted.get("stance") or "Unrelated").strip()
        stance: StanceType = (
            stance_raw if stance_raw in {"Support", "Conflict", "Unrelated"} else "Unrelated"
        )  # type: ignore[assignment]

        study_type = extracted.get("study_type")
        if isinstance(study_type, str):
            study_type = study_type.strip() or None
            if study_type and study_type.lower() in {"null", "none", "n/a", "not stated"}:
                study_type = None
        else:
            study_type = None

        sample_size = extracted.get("sample_size")
        if isinstance(sample_size, str):
            sample_size = sample_size.strip() or None
            if sample_size and sample_size.lower() in {"null", "none", "n/a", "not stated"}:
                sample_size = None
        else:
            sample_size = None

        return AnalyzedPaper(
            paper_id=candidate.paper_id,
            title=candidate.title,
            authors=candidate.authors,
            year=candidate.year,
            doi=candidate.doi,
            url=candidate.url,
            source=candidate.source,
            text_source=text_source,  # type: ignore[arg-type]
            full_text_url=full_text_url,
            relevance=relevance,  # type: ignore[arg-type]
            relevance_reason=relevance_reason,
            stance=stance,
            one_line_reason=str(extracted.get("one_line_reason") or relevance_reason).strip(),
            main_claim=str(extracted.get("main_claim") or "").strip(),
            study_type=study_type,
            sample_size=sample_size,
            text_excerpt=excerpt,
            quotes=final_quotes,
            checker_retries=retries,
        )
