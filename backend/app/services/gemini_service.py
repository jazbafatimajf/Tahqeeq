"""Google Gemini API service for audio transcription, agent reasoning, and Urdu translation."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from typing import Any, Dict, List, Optional

from google import genai
from google.genai import types

from app.config import Settings
from app.schemas.models import (
    AnalyzedPaper,
    CandidatePaper,
    ClaimParts,
    ModeType,
    PaperUrduTranslation,
    SearchResult,
    TranscribeResponse,
    UrduTranslationBundle,
)

logger = logging.getLogger(__name__)


def _strip_json_fences(raw: str) -> str:
    """Remove optional markdown code fences around JSON output."""
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _unwrap_json_dict(data: Any) -> Dict[str, Any]:
    """Normalize a parsed JSON payload into a dict, unwrapping single-item lists or 'results'."""
    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict):
                return _unwrap_json_dict(item)
        return {}
    if isinstance(data, dict):
        if isinstance(data.get("results"), dict) and len(data) == 1:
            return data["results"]
        return data
    return {}


def _normalize_per_paper_map(
    data: Any,
    *,
    wrapper_keys: tuple[str, ...],
    ordered_ids: List[str],
) -> Dict[str, Dict[str, Any]]:
    """Normalize batched Gemini JSON (list, {'results': ...}, or dict) into {paper_id: dict}."""
    container: Any = data
    if isinstance(data, dict):
        for key in wrapper_keys:
            if key in data and isinstance(data[key], (dict, list)):
                container = data[key]
                break

    mapped: Dict[str, Dict[str, Any]] = {}
    if isinstance(container, dict):
        for k, v in container.items():
            if isinstance(v, dict):
                mapped[str(k)] = v
        return mapped

    if isinstance(container, list):
        for idx, elem in enumerate(container):
            if not isinstance(elem, dict):
                continue
            pid = elem.get("paper_id") or elem.get("id")
            if pid:
                mapped[str(pid).strip()] = elem
            elif idx < len(ordered_ids):
                mapped[ordered_ids[idx]] = elem
    return mapped


RELEVANCE_MAP = {
    "directly relevant": "Directly relevant",
    "directly": "Directly relevant",
    "partly relevant": "Partly relevant",
    "partly": "Partly relevant",
    "off-topic": "Off-topic",
    "off topic": "Off-topic",
}

STANCE_MAP = {
    "support": "Support",
    "supports": "Support",
    "conflict": "Conflict",
    "conflicts": "Conflict",
    "contradict": "Conflict",
    "contradicts": "Conflict",
    "unrelated": "Unrelated",
}


def _normalize_relevance_value(raw: Any) -> Optional[str]:
    if not isinstance(raw, str):
        return None
    return RELEVANCE_MAP.get(raw.strip().lower())


def _normalize_stance_value(raw: Any) -> Optional[str]:
    if not isinstance(raw, str):
        return None
    return STANCE_MAP.get(raw.strip().lower())


def _fallback_claim_parts(claim: str) -> ClaimParts:
    """Deterministic stopword-stripped claim breakdown used if Gemini returns malformed JSON."""
    stop = {
        "is", "are", "was", "were", "be", "been", "being", "a", "an", "the", "for",
        "of", "in", "on", "to", "with", "by", "and", "or", "that", "this", "does",
        "do", "can", "good", "bad", "better", "worse", "helpful", "harmful", "effect",
        "affect", "affects", "cause", "causes", "drinking", "taking", "eating", "using",
    }
    tokens = [t for t in re.findall(r"[A-Za-z0-9\-]+", claim) if t.lower() not in stop]
    query = " ".join(tokens[:8]) if tokens else claim.strip()
    return ClaimParts(
        subject="",
        intervention_or_factor=" ".join(tokens[:3]) if tokens else claim.strip(),
        outcome=" ".join(tokens[3:6]) if len(tokens) > 3 else "",
        search_query=query,
    )


def _contains_devanagari(text: str) -> bool:
    """Return True if text contains any Hindi Devanagari script characters."""
    return bool(re.search(r"[\u0900-\u097F]", text))


def detect_script_language(text: str) -> str:
    """Detect whether text uses Urdu/Arabic script or English Latin script."""
    has_urdu = bool(re.search(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]", text))
    if has_urdu:
        return "ur"
    return "en"


def _is_rate_limit_error(exc: Exception) -> bool:
    """Return True if exception represents a Gemini HTTP 429 / RESOURCE_EXHAUSTED error."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code == 429:
        return True
    resp = getattr(exc, "response", None)
    if resp is not None and getattr(resp, "status_code", None) == 429:
        return True
    msg = str(exc).upper()
    return "429" in msg or "RESOURCE_EXHAUSTED" in msg or "RATE_LIMIT" in msg


def _extract_retry_delay_seconds(exc: Exception, default: float = 30.0) -> float:
    """Extract retryDelay from a 429 error payload/headers, defaulting to 30s."""
    resp = getattr(exc, "response", None)
    if resp is not None and hasattr(resp, "headers"):
        retry_after = resp.headers.get("Retry-After")
        if retry_after:
            try:
                return max(float(retry_after), 1.0)
            except ValueError:
                pass

    haystack = " ".join(
        str(part)
        for part in (
            exc,
            getattr(exc, "details", ""),
            getattr(exc, "message", ""),
        )
        if part
    )
    for pattern in (
        r"""['"]?retryDelay['"]?\s*[:=]\s*['"]?(\d+(?:\.\d+)?)\s*s?""",
        r"""retry\s+(?:in|after)\s+(\d+(?:\.\d+)?)\s*s""",
    ):
        match = re.search(pattern, haystack, flags=re.IGNORECASE)
        if match:
            try:
                return max(float(match.group(1)), 1.0)
            except ValueError:
                pass
    return default


class GeminiService:
    """Async wrapper around the official google-genai SDK with concurrency=1 and 429 retry."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model = (settings.gemini_model or "").strip()
        self._client: Optional[genai.Client] = (
            genai.Client(api_key=settings.gemini_api_key)
            if settings.gemini_api_key
            else None
        )
        self._call_semaphore = asyncio.Semaphore(1)
        self._min_call_spacing_seconds = max(
            float(getattr(settings, "gemini_min_interval_seconds", 2.0)), 0.0
        )
        self._last_call_monotonic: float = 0.0

    @property
    def is_configured(self) -> bool:
        """Return True if a Gemini API key and model are configured."""
        return self._client is not None and bool(self.model)

    def _require_client(self) -> genai.Client:
        if self._client is None:
            raise RuntimeError(
                "GEMINI_API_KEY is not configured. Set GEMINI_API_KEY in backend/.env."
            )
        if not self.model:
            raise RuntimeError(
                "GEMINI_MODEL is not configured. Set GEMINI_MODEL in environment or backend/.env.example."
            )
        return self._client

    async def _generate_json(
        self,
        contents: Any,
        *,
        temperature: float = 0.1,
        max_retries: int = 3,
    ) -> Dict[str, Any]:
        """Call Gemini serialized (concurrency=1) with 429 retryDelay/30s backoff up to 3 retries."""
        client = self._require_client()
        config = types.GenerateContentConfig(
            temperature=temperature,
            response_mime_type="application/json",
        )
        last_exc: Optional[Exception] = None

        async with self._call_semaphore:
            active_contents = contents
            strict_retried = False
            for retry_num in range(max_retries + 1):
                if self._min_call_spacing_seconds > 0 and self._last_call_monotonic > 0:
                    elapsed = time.monotonic() - self._last_call_monotonic
                    gap = self._min_call_spacing_seconds - elapsed
                    if gap > 0:
                        await asyncio.sleep(gap)

                try:
                    response = await client.aio.models.generate_content(
                        model=self.model,
                        contents=active_contents,
                        config=config,
                    )
                    self._last_call_monotonic = time.monotonic()
                    text = response.text or "{}"
                    parsed = json.loads(_strip_json_fences(text))
                    if not isinstance(parsed, (dict, list)):
                        raise ValueError(f"Expected JSON object or list, got {type(parsed).__name__}")
                    return parsed
                except (json.JSONDecodeError, ValueError) as exc:
                    self._last_call_monotonic = time.monotonic()
                    last_exc = exc
                    if not strict_retried and retry_num < max_retries:
                        strict_retried = True
                        strict_note = (
                            "\n\nSTRICT FORMAT INSTRUCTION: Your previous response was malformed. "
                            "Return ONLY valid JSON matching the exact requested keys with no prose or markdown."
                        )
                        if isinstance(contents, list):
                            active_contents = [f"{contents[0]}{strict_note}", *contents[1:]]
                        else:
                            active_contents = f"{contents}{strict_note}"
                        logger.warning("Gemini returned malformed JSON; retrying once with stricter instruction.")
                        continue
                    break
                except Exception as exc:
                    self._last_call_monotonic = time.monotonic()
                    last_exc = exc
                    if retry_num >= max_retries:
                        logger.warning(
                            "Gemini call failed after %d retries: %s", max_retries, exc
                        )
                        break

                    if _is_rate_limit_error(exc):
                        delay = _extract_retry_delay_seconds(exc, default=30.0)
                        logger.warning(
                            "Gemini 429 rate limit hit (retry %d/%d); waiting %.1fs...",
                            retry_num + 1,
                            max_retries,
                            delay,
                        )
                    else:
                        delay = 1.5 * (2 ** retry_num)
                        logger.warning(
                            "Gemini call failed (retry %d/%d) in %.1fs: %s",
                            retry_num + 1,
                            max_retries,
                            delay,
                            exc,
                        )
                    await asyncio.sleep(delay)

        assert last_exc is not None
        raise last_exc

    async def _ensure_urdu_script(self, text: str) -> str:
        """If Devanagari accidentally appears in an Urdu transcript, convert it to Urdu Perso-Arabic script."""
        if not _contains_devanagari(text):
            return text
        prompt = (
            "Convert the following text from Devanagari script into standard Urdu Perso-Arabic script "
            "(نستعلیق / اردو رسم الخط). Keep any English technical terms if present, and NEVER output Devanagari.\n"
            f"Text: {text}\n"
            'Return JSON: {"urdu_text": "..."}'
        )
        raw_data = await self._generate_json(prompt, temperature=0.0)
        data = _unwrap_json_dict(raw_data)
        converted = (data.get("urdu_text") or "").strip()
        return converted if converted and not _contains_devanagari(converted) else text

    async def transcribe_and_translate_query(
        self,
        *,
        text: Optional[str] = None,
        audio_bytes: Optional[bytes] = None,
        audio_mime_type: Optional[str] = None,
    ) -> TranscribeResponse:
        """Transcribe audio (Urdu/English) or normalize typed text and produce an English search query."""
        script_rule = (
            "CRITICAL SCRIPT RULE:\n"
            "- Whenever the speaker/user uses Urdu or mixed Urdu-English (including Roman Urdu), "
            "ALWAYS write `transcript` in standard Urdu Perso-Arabic script (نستعلیق / اردو رسم الخط) — "
            "NEVER in Hindi Devanagari script (देवनागरी), and set `detected_language` to 'ur'.\n"
            "- Only output Latin script in `transcript` and set `detected_language` to 'en' when the input is primarily in English.\n"
            "- Keep `english_query` as a concise, high-precision English academic search query or claim.\n"
        )

        if audio_bytes:
            mime = audio_mime_type or "audio/webm"
            prompt = (
                "Listen carefully to this spoken academic research question or claim. "
                "The speaker may speak in Urdu, English, or mixed Urdu-English.\n\n"
                f"{script_rule}\n"
                "1) Transcribe what the speaker said in `transcript` following the script rule above.\n"
                "2) Translate/refine it into a concise English academic search query or claim in `english_query`.\n"
                "3) Set `detected_language` to 'ur' (for Urdu or mixed Urdu-English) or 'en' (only when primarily English).\n"
                'Return JSON: {"transcript": "...", "english_query": "...", "detected_language": "ur|en"}.'
            )
            audio_part = types.Part.from_bytes(data=audio_bytes, mime_type=mime)
            data = _unwrap_json_dict(await self._generate_json([prompt, audio_part], temperature=0.1))
            transcript = (data.get("transcript") or "").strip()
            if _contains_devanagari(transcript):
                transcript = await self._ensure_urdu_script(transcript)
            english_query = (data.get("english_query") or transcript).strip()
            raw_lang = str(data.get("detected_language") or "").strip().lower()
            if raw_lang in {"ur", "mixed"} or detect_script_language(transcript) == "ur":
                lang = "ur"
            elif raw_lang == "en":
                lang = "en"
            else:
                lang = detect_script_language(transcript)
            return TranscribeResponse(
                transcript=transcript,
                english_query=english_query,
                detected_language=lang,  # type: ignore[arg-type]
                input_type="audio",
            )

        cleaned_text = (text or "").strip()
        if not cleaned_text:
            raise ValueError("Either text or audio must be provided.")

        detected = detect_script_language(cleaned_text)
        prompt = (
            "You preprocess a user's typed academic research query or claim "
            "(which may be in Urdu Perso-Arabic script, Roman Urdu, mixed Urdu-English, or English).\n\n"
            f"{script_rule}\n"
            f"User input: {cleaned_text}\n\n"
            "1) Output `transcript`: if the input is Urdu, Roman Urdu, or mixed Urdu-English, "
            "write it cleanly in standard Urdu Perso-Arabic script (نستعلیق / اردو رسم الخط) — NEVER Devanagari; "
            "if the input is primarily English, preserve the English text cleanly in Latin script.\n"
            "2) Output `english_query`: a concise, high-precision English academic search query or claim.\n"
            "3) Set `detected_language` to 'ur' (for Urdu, Roman Urdu, or mixed Urdu-English) or 'en' (only when primarily English).\n"
            'Return JSON: {"transcript": "...", "english_query": "...", "detected_language": "ur|en"}.'
        )
        data = _unwrap_json_dict(await self._generate_json(prompt, temperature=0.1))
        transcript = (data.get("transcript") or cleaned_text).strip()
        if _contains_devanagari(transcript):
            transcript = await self._ensure_urdu_script(transcript)
        english_query = (data.get("english_query") or cleaned_text).strip()
        raw_lang = str(data.get("detected_language") or "").strip().lower()
        if raw_lang in {"ur", "mixed"} or detect_script_language(transcript) == "ur":
            lang = "ur"
        elif raw_lang == "en":
            lang = "en"
        else:
            lang = detected
        return TranscribeResponse(
            transcript=transcript,
            english_query=english_query,
            detected_language=lang,  # type: ignore[arg-type]
            input_type="text",
        )

    async def transcribe_and_translate(
        self,
        *,
        text: Optional[str] = None,
        audio_bytes: Optional[bytes] = None,
        audio_mime_type: Optional[str] = None,
    ) -> TranscribeResponse:
        """Backward-compatible alias for transcribe_and_translate_query."""
        return await self.transcribe_and_translate_query(
            text=text, audio_bytes=audio_bytes, audio_mime_type=audio_mime_type
        )

    async def evaluate_search_candidates_and_refine(
        self,
        original_query: str,
        current_query: str,
        candidates: List[CandidatePaper],
        iteration: int,
    ) -> Dict[str, Any]:
        """Search Agent decision step: assess candidate adequacy and suggest refined query if needed."""
        sample_titles = [
            f"- ({p.year or 'n.d.'}) {p.title}: {p.abstract[:220]}"
            for p in candidates[:12]
        ]
        titles_block = "\n".join(sample_titles) if sample_titles else "(No candidates retrieved)"
        prompt = (
            "You are the Search Agent evaluating whether retrieved academic papers are sufficient to answer a query.\n"
            f"Original English query: {original_query}\n"
            f"Query used in iteration {iteration}: {current_query}\n"
            f"Total unique candidates with abstracts so far: {len(candidates)}\n"
            f"Sample candidates:\n{titles_block}\n\n"
            "Decide:\n"
            "1) `relevant_estimate`: integer estimate of how many of the sample candidates actually address the core topic/claim.\n"
            "2) `sufficient`: boolean. True ONLY if there are at least 5 genuinely relevant candidates (or >= 4 very strong direct matches on a niche topic).\n"
            "3) `reason`: one concise sentence explaining the decision.\n"
            "4) `refined_query`: if `sufficient` is false, write a better academic search query (e.g., broader synonyms, removed overly narrow qualifiers, or standard MeSH/scientific terms) distinct from the previous query.\n"
            'Return JSON: {"relevant_estimate": 0, "sufficient": false, "reason": "...", "refined_query": "..."}'
        )
        return _unwrap_json_dict(await self._generate_json(prompt, temperature=0.2))

    async def decompose_claim(self, claim: str) -> ClaimParts:
        """Split a claim into (subject, intervention_or_factor, outcome) and build a keyword search query."""
        base_prompt = (
            "Split this empirical claim into its core academic search components instead of searching the raw sentence.\n"
            f"Claim: {claim}\n\n"
            "Extract:\n"
            "- `subject`: the target population, organism, system, or material (or empty string if general)\n"
            "- `intervention_or_factor`: the treatment, exposure, method, or independent factor\n"
            "- `outcome`: the measured effect, disease, metric, or dependent outcome\n"
            "- `search_query`: a concise 3-7 keyword English academic search query combining those core parts (no filler verbs like 'is good for').\n"
            'Return JSON: {"subject": "...", "intervention_or_factor": "...", "outcome": "...", "search_query": "..."}'
        )

        for attempt in range(2):
            prompt = (
                base_prompt
                if attempt == 0
                else (
                    base_prompt
                    + "\nSTRICT FORMAT: Return a single JSON object with string fields "
                    "'subject', 'intervention_or_factor', 'outcome', and non-empty 'search_query'."
                )
            )
            try:
                raw = await self._generate_json(prompt, temperature=0.1)
                data = _unwrap_json_dict(raw)
                if isinstance(data, dict):
                    subj = str(data.get("subject") or "").strip()
                    interv = str(data.get("intervention_or_factor") or "").strip()
                    outcome = str(data.get("outcome") or "").strip()
                    sq = str(data.get("search_query") or "").strip()
                    if not sq:
                        sq = " ".join(part for part in (subj, interv, outcome) if part).strip()
                    if sq:
                        return ClaimParts(
                            subject=subj,
                            intervention_or_factor=interv,
                            outcome=outcome,
                            search_query=sq,
                        )
            except Exception as exc:
                logger.warning("Claim decomposition attempt %d failed: %s", attempt + 1, exc)

        return _fallback_claim_parts(claim)

    async def score_papers_relevance_batch(
        self,
        query: str,
        candidates: List[CandidatePaper],
    ) -> Dict[str, Dict[str, str]]:
        """Checker Agent Step 1 (batched): Classify all candidate papers in ONE Gemini call (+1 strict retry if malformed)."""
        if not candidates:
            return {}

        async def _call_batch(subset: List[CandidatePaper], strict: bool = False) -> Dict[str, Dict[str, Any]]:
            papers_payload = [
                {
                    "paper_id": c.paper_id,
                    "title": c.title,
                    "abstract": c.abstract[:1500],
                }
                for c in subset
            ]
            strict_note = (
                "\nSTRICT FORMAT: Return ONLY a JSON object with a 'scores' dict mapping every exact `paper_id` "
                "to {'relevance': 'Directly relevant'|'Partly relevant'|'Off-topic', 'relevance_reason': '...'}.\n"
                if strict
                else ""
            )
            prompt = (
                "Classify the relevance of EVERY academic paper below to the user's query or claim.\n"
                f"Query/Claim: {query}\n"
                f"{strict_note}\n"
                f"Papers:\n{json.dumps(papers_payload, ensure_ascii=False, indent=2)}\n\n"
                "For each paper_id:\n"
                "- Allowed `relevance` values: 'Directly relevant', 'Partly relevant', 'Off-topic'.\n"
                "- Provide a crisp one-line `relevance_reason`.\n"
                'Return JSON: {"scores": {"<paper_id>": {"relevance": "Directly relevant|Partly relevant|Off-topic", "relevance_reason": "..."}}}'
            )
            try:
                data = await self._generate_json(prompt, temperature=0.1)
                return _normalize_per_paper_map(
                    data,
                    wrapper_keys=("scores", "results", "papers"),
                    ordered_ids=[c.paper_id for c in subset],
                )
            except Exception as exc:
                logger.warning("Batch relevance call failed (strict=%s): %s", strict, exc)
                return {}

        raw_scores = await _call_batch(candidates, strict=False)
        malformed_subset: List[CandidatePaper] = []
        normalized: Dict[str, Dict[str, str]] = {}

        for c in candidates:
            item = raw_scores.get(c.paper_id)
            rel = _normalize_relevance_value(item.get("relevance")) if isinstance(item, dict) else None
            if rel is None:
                malformed_subset.append(c)
            else:
                normalized[c.paper_id] = {
                    "relevance": rel,
                    "relevance_reason": str(
                        item.get("relevance_reason") or "Addresses aspects of the query."
                    ).strip(),
                }

        if malformed_subset:
            retry_scores = await _call_batch(malformed_subset, strict=True)
            for c in malformed_subset:
                item = retry_scores.get(c.paper_id)
                rel = _normalize_relevance_value(item.get("relevance")) if isinstance(item, dict) else None
                if rel is not None:
                    normalized[c.paper_id] = {
                        "relevance": rel,
                        "relevance_reason": str(
                            item.get("relevance_reason") or "Addresses aspects of the query."
                        ).strip(),
                    }
                else:
                    normalized[c.paper_id] = {
                        "relevance": "unclear",
                        "relevance_reason": "Model returned malformed relevance output; marked unclear.",
                    }

        return normalized

    async def score_paper_relevance(
        self,
        query: str,
        title: str,
        abstract: str,
    ) -> Dict[str, str]:
        """Single-paper relevance wrapper."""
        prompt = (
            "Classify the relevance of this academic paper to the user's query or claim.\n"
            f"Query/Claim: {query}\n"
            f"Paper Title: {title}\n"
            f"Abstract: {abstract[:2200]}\n\n"
            "Allowed `relevance` values: 'Directly relevant', 'Partly relevant', 'Off-topic'.\n"
            "Provide a crisp one-line `relevance_reason`.\n"
            'Return JSON: {"relevance": "Directly relevant|Partly relevant|Off-topic", "relevance_reason": "..."}'
        )
        data = _unwrap_json_dict(await self._generate_json(prompt, temperature=0.1))
        rel = data.get("relevance", "Partly relevant")
        if rel not in {"Directly relevant", "Partly relevant", "Off-topic"}:
            rel = "Partly relevant"
        return {
            "relevance": rel,
            "relevance_reason": str(data.get("relevance_reason") or "Addresses aspects of the query.").strip(),
        }

    async def extract_papers_evidence_batch(
        self,
        *,
        query: str,
        mode: ModeType,
        items: List[Dict[str, Any]],
    ) -> Dict[str, Dict[str, Any]]:
        """Checker Agent Step 3 (batched): Extract claims/quotes in ONE call (+1 strict retry if malformed)."""
        if not items:
            return {}

        async def _call_batch(subset: List[Dict[str, Any]], strict: bool = False) -> Dict[str, Dict[str, Any]]:
            per_paper_char_limit = 12000 if len(subset) > 1 else 28000
            papers_payload = []
            for item in subset:
                entry: Dict[str, Any] = {
                    "paper_id": item["paper_id"],
                    "title": item["title"],
                    "paper_text": str(item["paper_text"])[:per_paper_char_limit],
                }
                if item.get("previous_failed_quotes"):
                    entry["previous_failed_quotes_MUST_FIX"] = item["previous_failed_quotes"]
                papers_payload.append(entry)

            stance_instruction = (
                "Compare each paper directly against the user's claim and set `stance` to 'Support', 'Conflict', or 'Unrelated', "
                "with a crisp `one_line_reason` explaining why."
                if mode == "verify_claim"
                else "Set a preliminary `stance` ('Support', 'Conflict', or 'Unrelated' relative to the query's main proposition) "
                "and a crisp `one_line_reason` summarizing each paper's directional finding."
            )
            strict_note = (
                "\nSTRICT FORMAT: Return ONLY a JSON object with a 'papers' dict mapping every exact `paper_id` "
                "to an object containing string 'main_claim', 'stance' ('Support'|'Conflict'|'Unrelated'), 'one_line_reason', and array 'quotes'.\n"
                if strict
                else ""
            )

            prompt = (
                "Analyze EVERY academic paper below and extract structured evidence keyed by `paper_id`.\n"
                f"User Query/Claim: {query}\n"
                f"{strict_note}\n"
                "Instructions for EACH paper:\n"
                "- `main_claim`: One clear sentence summarizing the paper's main empirical finding or conclusion.\n"
                "- `study_type`: Study design ONLY if explicitly stated or clearly described in its `paper_text` "
                "(e.g., 'Randomized controlled trial', 'Meta-analysis', 'Field experiment', 'Cohort study', 'Simulation study'), otherwise null.\n"
                "- `sample_size`: Sample size ONLY if explicitly stated in its `paper_text` "
                "(e.g., 'n = 420 patients', '12 wheat cultivars', '35 years of records'), otherwise null.\n"
                f"- {stance_instruction}\n"
                "- `quotes`: Array of 1 to 2 EXACT verbatim sentences copied character-for-character from THAT paper's `paper_text` "
                "that back up its main claim or stance. Never paraphrase, merge sentences, or add '...'.\n"
                "- If `previous_failed_quotes_MUST_FIX` is present for a paper, those previous quotes were NOT found verbatim; "
                "you MUST copy an exact verbatim sentence directly from that paper's `paper_text`.\n\n"
                f"PAPERS:\n{json.dumps(papers_payload, ensure_ascii=False)}\n\n"
                'Return JSON: {"papers": {"<paper_id>": {"main_claim": "...", "study_type": null, "sample_size": null, '
                '"stance": "Support|Conflict|Unrelated", "one_line_reason": "...", "quotes": ["exact verbatim sentence"]}}}'
            )
            try:
                data = await self._generate_json(prompt, temperature=0.05)
                return _normalize_per_paper_map(
                    data,
                    wrapper_keys=("papers", "results"),
                    ordered_ids=[str(item["paper_id"]) for item in subset],
                )
            except Exception as exc:
                logger.warning("Batch extraction call failed (strict=%s): %s", strict, exc)
                return {}

        def _is_valid_entry(entry: Any) -> bool:
            if not isinstance(entry, dict):
                return False
            stance_ok = _normalize_stance_value(entry.get("stance")) is not None
            claim_ok = isinstance(entry.get("main_claim"), str) and bool(entry["main_claim"].strip())
            return stance_ok and claim_ok

        raw_papers = await _call_batch(items, strict=False)
        malformed_items: List[Dict[str, Any]] = []
        final_map: Dict[str, Dict[str, Any]] = {}

        for item in items:
            pid = str(item["paper_id"])
            entry = raw_papers.get(pid)
            if _is_valid_entry(entry):
                assert isinstance(entry, dict)
                entry["stance"] = _normalize_stance_value(entry.get("stance"))
                final_map[pid] = entry
            else:
                malformed_items.append(item)

        if malformed_items:
            retry_papers = await _call_batch(malformed_items, strict=True)
            for item in malformed_items:
                pid = str(item["paper_id"])
                entry = retry_papers.get(pid)
                if _is_valid_entry(entry):
                    assert isinstance(entry, dict)
                    entry["stance"] = _normalize_stance_value(entry.get("stance"))
                    final_map[pid] = entry
                else:
                    final_map[pid] = {
                        "_malformed": True,
                        "main_claim": "",
                        "study_type": None,
                        "sample_size": None,
                        "stance": "unclear",
                        "one_line_reason": "Model returned malformed extraction output; marked unclear.",
                        "quotes": [],
                    }

        return final_map

    async def extract_paper_evidence(
        self,
        *,
        query: str,
        mode: ModeType,
        title: str,
        paper_text: str,
        previous_failed_quotes: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Checker Agent Step 3: Extract claim, metadata, stance, and verbatim quotes from paper text."""
        trimmed_text = paper_text[:32000]
        retry_instruction = ""
        if previous_failed_quotes:
            joined = "\n".join(f'- "{q}"' for q in previous_failed_quotes)
            retry_instruction = (
                "\nIMPORTANT RETRY CORRECTION:\n"
                "Your previous quote(s) were NOT found verbatim in the paper text:\n"
                f"{joined}\n"
                "You MUST copy 1 or 2 exact, contiguous verbatim sentences or clauses character-for-character "
                "from the PAPER TEXT below without paraphrasing, altering numbers, or using ellipses (...).\n"
            )

        stance_instruction = (
            "Compare the paper directly against the user's claim and set `stance` to 'Support', 'Conflict', or 'Unrelated', "
            "with a crisp `one_line_reason` explaining why."
            if mode == "verify_claim"
            else "Set a preliminary `stance` ('Support', 'Conflict', or 'Unrelated' relative to the query's main proposition) "
            "and a crisp `one_line_reason` summarizing the paper's directional finding."
        )

        prompt = (
            "Analyze the academic paper text below and extract structured evidence.\n"
            f"User Query/Claim: {query}\n"
            f"Paper Title: {title}\n"
            f"{retry_instruction}\n"
            "Instructions:\n"
            "- `main_claim`: One clear sentence summarizing the paper's main empirical finding or conclusion.\n"
            "- `study_type`: Study design ONLY if explicitly stated or clearly described in the text (e.g., 'Randomized controlled trial', 'Meta-analysis', 'Field experiment', 'Cohort study', 'Simulation study'), otherwise null.\n"
            "- `sample_size`: Sample size ONLY if explicitly stated in the text (e.g., 'n = 420 patients', '12 wheat cultivars', '35 years of records'), otherwise null.\n"
            f"- {stance_instruction}\n"
            "- `quotes`: Array of 1 to 2 EXACT verbatim sentences copied word-for-word from PAPER TEXT below that back up the main claim or stance. Never paraphrase, merge sentences, or add '...'.\n\n"
            "PAPER TEXT:\n"
            f"{trimmed_text}\n\n"
            'Return JSON: {"main_claim": "...", "study_type": null, "sample_size": null, '
            '"stance": "Support|Conflict|Unrelated", "one_line_reason": "...", "quotes": ["exact verbatim sentence"]}'
        )
        return _unwrap_json_dict(await self._generate_json(prompt, temperature=0.05))

    async def synthesize_and_compare(
        self,
        *,
        query: str,
        mode: ModeType,
        papers: List[AnalyzedPaper],
    ) -> Dict[str, Any]:
        """Compare papers against each other in Research mode and generate the overall summary."""
        if not papers:
            return {
                "summary": "No sufficiently relevant academic papers were retained after screening.",
                "paper_updates": {},
            }

        papers_brief = [
            {
                "paper_id": p.paper_id,
                "title": p.title,
                "year": p.year,
                "main_claim": p.main_claim,
                "current_stance": p.stance,
                "one_line_reason": p.one_line_reason,
            }
            for p in papers
        ]

        if mode == "research":
            prompt = (
                "You are synthesizing a multi-paper academic literature review.\n"
                f"Research topic: {query}\n"
                f"Analyzed papers:\n{json.dumps(papers_brief, ensure_ascii=False, indent=2)}\n\n"
                "Tasks:\n"
                "1) Identify the dominant empirical consensus or primary thesis across these papers.\n"
                "2) Compare each paper against that consensus/the other papers and assign `stance` as:\n"
                "   - 'Support': agrees with / reinforces the primary consensus or positive finding on the topic\n"
                "   - 'Conflict': reports contradictory, null, adverse, or opposing findings relative to the other papers\n"
                "   - 'Unrelated': tangential context or different outcome that neither supports nor conflicts with the core comparison\n"
                "3) Write a sharp `one_line_reason` for each paper explaining how it compares to the other papers.\n"
                "4) Write a concise 2-3 sentence `summary` synthesizing the consensus and any conflicts.\n"
                'Return JSON: {"summary": "...", "paper_updates": {"<paper_id>": {"stance": "Support|Conflict|Unrelated", "one_line_reason": "..."}}}'
            )
            data = _unwrap_json_dict(await self._generate_json(prompt, temperature=0.1))
            if isinstance(data.get("paper_updates"), list):
                data["paper_updates"] = _normalize_per_paper_map(
                    data["paper_updates"],
                    wrapper_keys=("paper_updates", "results"),
                    ordered_ids=[p.paper_id for p in papers],
                )
            return data

        prompt = (
            "Write a concise 2-3 sentence overall evidence summary evaluating this claim based strictly on the analyzed papers.\n"
            f"Claim: {query}\n"
            f"Analyzed papers:\n{json.dumps(papers_brief, ensure_ascii=False, indent=2)}\n\n"
            'Return JSON: {"summary": "..."}'
        )
        return _unwrap_json_dict(await self._generate_json(prompt, temperature=0.1))

    async def translate_result_to_urdu(self, result: SearchResult) -> UrduTranslationBundle:
        """Translate summaries, one-line reasons, and verdicts to Urdu while keeping English quotes untouched."""
        paper_inputs = [
            {
                "paper_id": p.paper_id,
                "stance": p.stance,
                "one_line_reason": p.one_line_reason,
                "main_claim": p.main_claim,
                "relevance_reason": p.relevance_reason,
            }
            for p in result.papers
        ]
        prompt = (
            "Translate the academic research summary, counts, and per-paper explanations into natural, clear, formal Urdu.\n"
            "CRITICAL RULE: Do NOT include or translate any verbatim source quotes. Only translate the provided summary fields.\n\n"
            f"Input payload:\n"
            f"{json.dumps({'summary': result.summary, 'verdict_summary_text': result.verdict_summary_text, 'full_text_coverage_text': result.full_text_coverage_text, 'papers': paper_inputs}, ensure_ascii=False, indent=2)}\n\n"
            "For `stance_ur`, use natural Urdu labels such as 'تائید' (Support), 'اختلاف' (Conflict), 'غیر متعلق' (Unrelated).\n"
            "Return JSON matching this structure:\n"
            "{\n"
            '  "summary_ur": "...",\n'
            '  "verdict_summary_ur": "...",\n'
            '  "full_text_coverage_ur": "...",\n'
            '  "papers": {\n'
            '    "<paper_id>": {\n'
            '      "stance_ur": "...",\n'
            '      "one_line_reason_ur": "...",\n'
            '      "main_claim_ur": "...",\n'
            '      "relevance_reason_ur": "..."\n'
            "    }\n"
            "  }\n"
            "}"
        )
        data = _unwrap_json_dict(await self._generate_json(prompt, temperature=0.15))
        papers_map: Dict[str, PaperUrduTranslation] = {}
        raw_papers = _normalize_per_paper_map(
            data,
            wrapper_keys=("papers", "results"),
            ordered_ids=[p.paper_id for p in result.papers],
        )
        for p in result.papers:
            item = raw_papers.get(p.paper_id)
            if not isinstance(item, dict):
                item = {}
            papers_map[p.paper_id] = PaperUrduTranslation(
                stance_ur=item.get("stance_ur") or p.stance,
                one_line_reason_ur=item.get("one_line_reason_ur") or p.one_line_reason,
                main_claim_ur=item.get("main_claim_ur") or p.main_claim,
                relevance_reason_ur=item.get("relevance_reason_ur") or p.relevance_reason,
            )

        return UrduTranslationBundle(
            summary_ur=(data.get("summary_ur") or result.summary).strip(),
            verdict_summary_ur=(data.get("verdict_summary_ur") or result.verdict_summary_text).strip(),
            full_text_coverage_ur=(
                data.get("full_text_coverage_ur") or result.full_text_coverage_text
            ).strip(),
            papers=papers_map,
        )
