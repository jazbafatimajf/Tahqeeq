"""Bounded Checker Agent loop (max 3 retries per paper) with verbatim quote verification."""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from app.config import Settings
from app.schemas.models import (
    AnalyzedPaper,
    CandidatePaper,
    DepthType,
    ModeType,
    PaperTraceRow,
    StanceType,
    VerifiedQuote,
)
from app.services.gemini_service import GeminiService
from app.services.paper_sources import PaperSourceClient, has_fulltext_route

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
        """Screen all candidates and return analyzed papers."""
        analyzed, _ = await self.analyze_candidates_with_trace(
            query=query,
            mode=mode,
            depth=depth,
            candidates=candidates,
            on_progress=on_progress,
        )
        return analyzed

    async def _fetch_candidate_full_text(
        self, cand: CandidatePaper
    ) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """Fetch full text for a single candidate with generous timeout for multi-route fallback."""
        outer_timeout = max(self.settings.fulltext_timeout_seconds * 2.5, 25.0)
        try:
            if hasattr(self.paper_sources, "fetch_full_text_with_reason"):
                return await asyncio.wait_for(
                    self.paper_sources.fetch_full_text_with_reason(cand),
                    timeout=outer_timeout,
                )
            fetched_text, fetched_url = await asyncio.wait_for(
                self.paper_sources.fetch_full_text(cand),
                timeout=outer_timeout,
            )
            return fetched_text, fetched_url, (None if fetched_text else "no open-access link")
        except asyncio.TimeoutError:
            return None, None, "timeout"

    async def analyze_candidates_with_trace(
        self,
        *,
        query: str,
        mode: ModeType,
        depth: DepthType,
        candidates: List[CandidatePaper],
        on_progress: PaperProgressCallback = None,
    ) -> Tuple[List[AnalyzedPaper], List[PaperTraceRow]]:
        """Screen all candidates in ONE relevance call and return (analyzed_papers, per_paper_trace)."""
        if not candidates:
            return [], []

        target_max = (
            self.settings.max_papers_deep
            if depth == "deep"
            else self.settings.max_papers_analyzed
        )
        pool = list(candidates)

        # Compatibility fallback for unit-test stubs that only implement single-paper methods
        if not (
            hasattr(self.gemini, "score_papers_relevance_batch")
            and hasattr(self.gemini, "extract_papers_evidence_batch")
        ):
            return await self._analyze_candidates_sequential_fallback(
                query=query,
                mode=mode,
                depth=depth,
                pool=pool,
                target_max=target_max,
                on_progress=on_progress,
            )

        # Step 1: ONE Gemini call for relevance across all candidate abstracts
        scores_map = await self.gemini.score_papers_relevance_batch(
            query=query, candidates=pool
        )
        if not isinstance(scores_map, dict):
            scores_map = {}

        trace_by_id: Dict[str, PaperTraceRow] = {}
        relevant_candidates: List[Tuple[CandidatePaper, str, str]] = []

        for c in pool:
            rel_info = scores_map.get(c.paper_id)
            if not isinstance(rel_info, dict):
                rel_info = {}
            rel = str(rel_info.get("relevance") or "unclear")
            reason = str(rel_info.get("relevance_reason") or "Addresses aspects of the query.").strip()

            if rel == "Off-topic":
                trace_by_id[c.paper_id] = PaperTraceRow(
                    paper_id=c.paper_id,
                    title=c.title,
                    year=c.year,
                    doi=c.doi,
                    source=c.source,
                    relevance_verdict="Off-topic",
                    relevance_reason=reason,
                    text_used="abstract only",
                    full_text_failure_reason=None,
                    extracted_claim=None,
                    study_type=None,
                    sample_size=None,
                    quote_verification_result="skipped",
                    quote_verification_reason="Dropped at relevance screening (off-topic).",
                    final_label="Off-topic",
                    final_reason=reason,
                )
                continue

            if rel == "unclear":
                trace_by_id[c.paper_id] = PaperTraceRow(
                    paper_id=c.paper_id,
                    title=c.title,
                    year=c.year,
                    doi=c.doi,
                    source=c.source,
                    relevance_verdict="unclear",
                    relevance_reason=reason,
                    text_used="abstract only",
                    full_text_failure_reason=None,
                    extracted_claim=None,
                    study_type=None,
                    sample_size=None,
                    quote_verification_result="skipped",
                    quote_verification_reason="Relevance response was malformed; marked unclear.",
                    final_label="unclear",
                    final_reason=reason,
                )
                continue

            relevant_candidates.append((c, rel, reason))

        relevant_candidates.sort(
            key=lambda item: (
                0 if item[1] == "Directly relevant" else 1,
                0 if (depth == "deep" and has_fulltext_route(item[0])) else 1,
                -(item[0].year or 0),
            )
        )

        if not relevant_candidates:
            ordered_trace = [trace_by_id[c.paper_id] for c in pool if c.paper_id in trace_by_id]
            return [], ordered_trace

        # Step 2: Select up to target_max papers (in Deep mode, backfill across relevant_candidates until target_max full-text papers succeed)
        paper_texts: Dict[str, Tuple[str, str, str, Optional[str], Optional[str]]] = {}
        kept_entries: List[Tuple[CandidatePaper, str, str]] = []

        if depth == "deep":
            if on_progress:
                await on_progress(
                    0,
                    target_max,
                    f"Screened {len(pool)} papers ({len(relevant_candidates)} relevant); fetching up to {target_max} full-text papers...",
                )

            full_text_entries: List[Tuple[CandidatePaper, str, str]] = []
            abstract_backups: List[Tuple[CandidatePaper, str, str, str]] = []
            cursor = 0

            while cursor < len(relevant_candidates) and len(full_text_entries) < target_max:
                needed = target_max - len(full_text_entries)
                wave_size = min(needed, 3)
                wave = relevant_candidates[cursor : cursor + wave_size]
                cursor += len(wave)

                results = await asyncio.gather(
                    *(self._fetch_candidate_full_text(cand) for cand, _, _ in wave)
                )

                for (cand, rel, rel_reason), (fetched_text, fetched_url, ft_failure) in zip(wave, results):
                    if fetched_text and len(full_text_entries) < target_max:
                        full_text_entries.append((cand, rel, rel_reason))
                        paper_texts[cand.paper_id] = (
                            fetched_text,
                            "full_text",
                            "full_text",
                            fetched_url,
                            None,
                        )
                    else:
                        reason_fail = ft_failure or "no open-access link"
                        abstract_backups.append((cand, rel, rel_reason, reason_fail))
                        paper_texts[cand.paper_id] = (
                            cand.abstract,
                            "abstract_only",
                            "abstract",
                            None,
                            reason_fail,
                        )

                if on_progress:
                    await on_progress(
                        len(full_text_entries),
                        target_max,
                        f"Full text {len(full_text_entries)}/{target_max} retrieved (checked {cursor}/{len(relevant_candidates)} relevant)...",
                    )

            kept_entries = list(full_text_entries)
            if len(kept_entries) < target_max and abstract_backups:
                abstract_backups.sort(
                    key=lambda item: (0 if item[1] == "Directly relevant" else 1, -(item[0].year or 0))
                )
                needed_backups = target_max - len(kept_entries)
                used_backups = abstract_backups[:needed_backups]
                unused_backups = abstract_backups[needed_backups:]
                kept_entries.extend((c, r, rr) for c, r, rr, _ in used_backups)
            else:
                unused_backups = abstract_backups

            for cand, rel, rel_reason, fail_reason in unused_backups:
                trace_by_id[cand.paper_id] = PaperTraceRow(
                    paper_id=cand.paper_id,
                    title=cand.title,
                    year=cand.year,
                    doi=cand.doi,
                    source=cand.source,
                    relevance_verdict=rel,  # type: ignore[arg-type]
                    relevance_reason=rel_reason,
                    text_used="abstract only",
                    full_text_failure_reason=fail_reason,
                    extracted_claim=None,
                    study_type=None,
                    sample_size=None,
                    quote_verification_result="skipped",
                    quote_verification_reason=f"Backfilled by full-text paper ({fail_reason}); reached {target_max} deep papers.",
                    final_label="Unrelated",
                    final_reason=f"Not analyzed (replaced via deep-mode backfill after full text failed: {fail_reason}).",
                )

            for cand, rel, rel_reason in relevant_candidates[cursor:]:
                trace_by_id[cand.paper_id] = PaperTraceRow(
                    paper_id=cand.paper_id,
                    title=cand.title,
                    year=cand.year,
                    doi=cand.doi,
                    source=cand.source,
                    relevance_verdict=rel,  # type: ignore[arg-type]
                    relevance_reason=rel_reason,
                    text_used="abstract only",
                    full_text_failure_reason=None,
                    extracted_claim=None,
                    study_type=None,
                    sample_size=None,
                    quote_verification_result="skipped",
                    quote_verification_reason=f"Skipped (already reached {target_max} analyzed deep papers).",
                    final_label="Unrelated",
                    final_reason=f"Not analyzed (exceeded max {target_max} paper cap).",
                )

            logger.info(
                "Deep mode selection: target=%d full_text=%d abstract_backup=%d total_kept=%d "
                "attempted_ft=%d relevant_pool=%d total_candidates=%d",
                target_max,
                len(full_text_entries),
                max(0, len(kept_entries) - len(full_text_entries)),
                len(kept_entries),
                cursor,
                len(relevant_candidates),
                len(pool),
            )
        else:
            kept_entries = relevant_candidates[:target_max]
            skipped_entries = relevant_candidates[target_max:]

            for cand, rel, rel_reason in skipped_entries:
                trace_by_id[cand.paper_id] = PaperTraceRow(
                    paper_id=cand.paper_id,
                    title=cand.title,
                    year=cand.year,
                    doi=cand.doi,
                    source=cand.source,
                    relevance_verdict=rel,  # type: ignore[arg-type]
                    relevance_reason=rel_reason,
                    text_used="abstract only",
                    full_text_failure_reason=None,
                    extracted_claim=None,
                    study_type=None,
                    sample_size=None,
                    quote_verification_result="skipped",
                    quote_verification_reason=f"Skipped (exceeded max {target_max} analyzed papers).",
                    final_label="Unrelated",
                    final_reason=f"Not analyzed (exceeded max {target_max} paper cap).",
                )

            for cand, _, _ in kept_entries:
                paper_texts[cand.paper_id] = (cand.abstract, "abstract_only", "abstract", None, None)

            if on_progress:
                await on_progress(
                    0,
                    len(kept_entries),
                    f"Screened {len(pool)} papers; preparing {len(kept_entries)} relevant papers...",
                )

        total = len(kept_entries)

        # Step 3 & 4: ONE batched Gemini call for claims & quotes (+ batched retries only for unverified quotes)
        max_attempts = min(max(self.settings.max_checker_retries, 1), 3)
        remaining_ids = [cand.paper_id for cand, _, _ in kept_entries]
        entry_by_id = {cand.paper_id: (cand, rel, rel_reason) for cand, rel, rel_reason in kept_entries}
        failed_quotes_by_id: Dict[str, List[str]] = {}
        extracted_by_id: Dict[str, Dict[str, Any]] = {}
        verified_by_id: Dict[str, List[VerifiedQuote]] = {}
        retries_by_id: Dict[str, int] = {pid: 0 for pid in remaining_ids}

        retries = 0
        while remaining_ids and retries < max_attempts:
            batch_items = [
                {
                    "paper_id": pid,
                    "title": entry_by_id[pid][0].title,
                    "paper_text": paper_texts[pid][0],
                    "previous_failed_quotes": failed_quotes_by_id.get(pid),
                }
                for pid in remaining_ids
            ]
            batch_results = await self.gemini.extract_papers_evidence_batch(
                query=query, mode=mode, items=batch_items
            )
            if not isinstance(batch_results, dict):
                batch_results = {}

            next_remaining: List[str] = []
            for pid in remaining_ids:
                analysis_text, _, matched_in, _, _ = paper_texts[pid]
                extracted = batch_results.get(pid)
                if not isinstance(extracted, dict):
                    extracted = {}
                extracted_by_id[pid] = extracted
                retries_by_id[pid] = retries

                if extracted.get("_malformed"):
                    verified_by_id[pid] = []
                    continue

                v_quotes, current_failed = self._verify_raw_quotes(
                    extracted.get("quotes") or [], analysis_text, matched_in, retries
                )
                verified_by_id[pid] = v_quotes
                has_verified = any(q.verified for q in v_quotes)
                if not (has_verified and not current_failed):
                    failed_quotes_by_id[pid] = current_failed or ["No verbatim quote provided"]
                    next_remaining.append(pid)

            remaining_ids = next_remaining
            if not remaining_ids or retries + 1 >= max_attempts:
                break
            retries += 1

        analyzed_list: List[AnalyzedPaper] = []
        for cand, rel, rel_reason in kept_entries:
            pid = cand.paper_id
            analysis_text, text_source, matched_in, full_text_url, ft_failure = paper_texts[pid]
            extracted = extracted_by_id.get(pid) or {}
            v_quotes = verified_by_id.get(pid) or []
            retries_used = retries_by_id.get(pid, 0)

            analyzed = self._assemble_analyzed_paper(
                candidate=cand,
                relevance=rel,
                relevance_reason=rel_reason,
                analysis_text=analysis_text,
                text_source=text_source,
                matched_in=matched_in,
                full_text_url=full_text_url,
                extracted=extracted,
                verified_quotes=v_quotes,
                retries=retries_used,
            )
            analyzed_list.append(analyzed)

            any_verified = any(q.verified for q in analyzed.quotes)
            text_label = "full text" if text_source == "full_text" else "abstract only"
            if extracted.get("_malformed") or analyzed.stance == "unclear":
                q_res = "unverified"
                q_reason = "Model response malformed; marked unclear."
            elif any_verified:
                q_res = "verified"
                retry_note = f" after {retries_used} retry(s)" if retries_used else ""
                q_reason = f"Exact/fuzzy verbatim match in {text_label}{retry_note}."
            else:
                q_res = "unverified"
                q_reason = f"Quote not found verbatim in {text_label} after {retries_used + 1} attempt(s)."

            trace_by_id[pid] = PaperTraceRow(
                paper_id=pid,
                title=cand.title,
                year=cand.year,
                doi=cand.doi,
                source=cand.source,
                relevance_verdict=rel,  # type: ignore[arg-type]
                relevance_reason=rel_reason,
                text_used=text_label,  # type: ignore[arg-type]
                full_text_failure_reason=ft_failure,
                extracted_claim=analyzed.main_claim or None,
                study_type=analyzed.study_type,
                sample_size=analyzed.sample_size,
                quote_verification_result=q_res,  # type: ignore[arg-type]
                quote_verification_reason=q_reason,
                final_label=analyzed.stance,
                final_reason=analyzed.one_line_reason,
            )

        if on_progress:
            await on_progress(total, total, f"Verified claims & quotes for {total} papers.")

        analyzed_list.sort(
            key=lambda p: (
                0 if p.text_source == "full_text" else 1,
                0 if p.relevance == "Directly relevant" else 1,
                -(p.year or 0),
            )
        )
        ordered_trace = [trace_by_id[c.paper_id] for c in pool if c.paper_id in trace_by_id]
        return analyzed_list[:target_max], ordered_trace

    async def _analyze_candidates_sequential_fallback(
        self,
        *,
        query: str,
        mode: ModeType,
        depth: DepthType,
        pool: List[CandidatePaper],
        target_max: int,
        on_progress: PaperProgressCallback = None,
    ) -> Tuple[List[AnalyzedPaper], List[PaperTraceRow]]:
        """Sequential (concurrency=1) fallback used when single-paper stubs are injected."""
        sem = asyncio.Semaphore(1)
        total = len(pool)
        completed = 0
        kept: List[AnalyzedPaper] = []
        trace_rows: List[PaperTraceRow] = []

        full_text_kept = 0
        for candidate in pool:
            if depth == "deep" and full_text_kept >= target_max:
                break
            async with sem:
                try:
                    analyzed = await self._analyze_single_paper(
                        query=query, mode=mode, depth=depth, candidate=candidate
                    )
                except Exception as exc:
                    logger.warning("Checker failed for paper %s: %s", candidate.paper_id, exc)
                    analyzed = None
                if analyzed is not None:
                    kept.append(analyzed)
                    if analyzed.text_source == "full_text":
                        full_text_kept += 1
                    any_verified = any(q.verified for q in analyzed.quotes)
                    text_label = "full text" if analyzed.text_source == "full_text" else "abstract only"
                    trace_rows.append(
                        PaperTraceRow(
                            paper_id=analyzed.paper_id,
                            title=analyzed.title,
                            year=analyzed.year,
                            doi=analyzed.doi,
                            source=analyzed.source,
                            relevance_verdict=analyzed.relevance,
                            relevance_reason=analyzed.relevance_reason,
                            text_used=text_label,  # type: ignore[arg-type]
                            full_text_failure_reason=None,
                            extracted_claim=analyzed.main_claim or None,
                            study_type=analyzed.study_type,
                            sample_size=analyzed.sample_size,
                            quote_verification_result="verified" if any_verified else "unverified",
                            quote_verification_reason=(
                                f"Matched verbatim in {text_label}."
                                if any_verified
                                else f"No verbatim match in {text_label}."
                            ),
                            final_label=analyzed.stance,
                            final_reason=analyzed.one_line_reason,
                        )
                    )
                else:
                    trace_rows.append(
                        PaperTraceRow(
                            paper_id=candidate.paper_id,
                            title=candidate.title,
                            year=candidate.year,
                            doi=candidate.doi,
                            source=candidate.source,
                            relevance_verdict="Off-topic",
                            relevance_reason="Filtered out during screening.",
                            text_used="abstract only",
                            full_text_failure_reason=None,
                            extracted_claim=None,
                            study_type=None,
                            sample_size=None,
                            quote_verification_result="skipped",
                            quote_verification_reason="Dropped at relevance screening.",
                            final_label="Off-topic",
                            final_reason="Filtered out during screening.",
                        )
                    )
                completed += 1
                if on_progress:
                    status_msg = (
                        f"Analyzed {completed}/{total}: {candidate.title[:70]}"
                        if analyzed
                        else f"Screened {completed}/{total}: {candidate.title[:70]}"
                    )
                    await on_progress(completed, total, status_msg)

        kept.sort(
            key=lambda p: (
                0 if p.text_source == "full_text" else 1,
                0 if p.relevance == "Directly relevant" else 1,
                -(p.year or 0),
            )
        )
        return kept[:target_max], trace_rows

    @staticmethod
    def _verify_raw_quotes(
        raw_quotes_input: Any,
        analysis_text: str,
        matched_in: str,
        retries: int,
    ) -> Tuple[List[VerifiedQuote], List[str]]:
        if isinstance(raw_quotes_input, str):
            raw_list = [raw_quotes_input]
        elif isinstance(raw_quotes_input, list):
            raw_list = raw_quotes_input
        else:
            raw_list = []
        raw_quotes = [str(q).strip() for q in raw_list if str(q).strip()]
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
        return current_quotes, current_failed

    @staticmethod
    def _assemble_analyzed_paper(
        *,
        candidate: CandidatePaper,
        relevance: str,
        relevance_reason: str,
        analysis_text: str,
        text_source: str,
        matched_in: str,
        full_text_url: Optional[str],
        extracted: Dict[str, Any],
        verified_quotes: List[VerifiedQuote],
        retries: int,
    ) -> AnalyzedPaper:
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
            stance_raw
            if stance_raw in {"Support", "Conflict", "Unrelated", "unclear"}
            else "Unrelated"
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
            fetched_text, fetched_url, _ = await self._fetch_candidate_full_text(candidate)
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

            verified_quotes, current_failed = self._verify_raw_quotes(
                extracted.get("quotes") or [], analysis_text, matched_in, retries
            )
            has_verified = any(q.verified for q in verified_quotes)
            all_verified = has_verified and not current_failed

            if all_verified or retries + 1 >= max_attempts:
                break

            failed_quotes = current_failed or ["No verbatim quote provided"]
            retries += 1

        return self._assemble_analyzed_paper(
            candidate=candidate,
            relevance=relevance,
            relevance_reason=relevance_reason,
            analysis_text=analysis_text,
            text_source=text_source,
            matched_in=matched_in,
            full_text_url=full_text_url,
            extracted=extracted,
            verified_quotes=verified_quotes,
            retries=retries,
        )
