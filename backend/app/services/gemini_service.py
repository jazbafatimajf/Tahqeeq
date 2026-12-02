"""Google Gemini API service for audio transcription, agent reasoning, and Urdu translation."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any, Dict, List, Optional

from google import genai
from google.genai import types

from app.config import Settings
from app.schemas.models import (
    AnalyzedPaper,
    CandidatePaper,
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


def _contains_devanagari(text: str) -> bool:
    """Return True if text contains any Hindi Devanagari script characters."""
    return bool(re.search(r"[\u0900-\u097F]", text))


def detect_script_language(text: str) -> str:
    """Detect whether text uses Urdu/Arabic script or English Latin script."""
    has_urdu = bool(re.search(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]", text))
    if has_urdu:
        return "ur"
    return "en"


class GeminiService:
    """Async wrapper around the official google-genai SDK with retry/backoff."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model = settings.gemini_model
        self._client: Optional[genai.Client] = (
            genai.Client(api_key=settings.gemini_api_key)
            if settings.gemini_api_key
            else None
        )

    @property
    def is_configured(self) -> bool:
        """Return True if a Gemini API key is configured."""
        return self._client is not None

    def _require_client(self) -> genai.Client:
        if self._client is None:
            raise RuntimeError(
                "GEMINI_API_KEY is not configured. Set GEMINI_API_KEY in backend/.env."
            )
        return self._client

    async def _generate_json(
        self,
        contents: Any,
        *,
        temperature: float = 0.1,
        max_attempts: int = 3,
    ) -> Dict[str, Any]:
        """Call Gemini asynchronously with retry/backoff and parse JSON output."""
        client = self._require_client()
        config = types.GenerateContentConfig(
            temperature=temperature,
            response_mime_type="application/json",
        )
        last_exc: Optional[Exception] = None
        for attempt in range(1, max_attempts + 1):
            try:
                response = await client.aio.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=config,
                )
                text = response.text or "{}"
                return json.loads(_strip_json_fences(text))
            except Exception as exc:
                last_exc = exc
                logger.warning("Gemini call failed (attempt %d/%d): %s", attempt, max_attempts, exc)
                if attempt >= max_attempts:
                    break
                await asyncio.sleep(0.9 * (2 ** (attempt - 1)))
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
        data = await self._generate_json(prompt, temperature=0.0)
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
            data = await self._generate_json([prompt, audio_part], temperature=0.1)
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
        data = await self._generate_json(prompt, temperature=0.1)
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
        return await self._generate_json(prompt, temperature=0.2)

    async def score_paper_relevance(
        self,
        query: str,
        title: str,
        abstract: str,
    ) -> Dict[str, str]:
        """Checker Agent Step 1: Classify paper as Directly relevant, Partly relevant, or Off-topic."""
        prompt = (
            "Classify the relevance of this academic paper to the user's query or claim.\n"
            f"Query/Claim: {query}\n"
            f"Paper Title: {title}\n"
            f"Abstract: {abstract[:2200]}\n\n"
            "Allowed `relevance` values: 'Directly relevant', 'Partly relevant', 'Off-topic'.\n"
            "Provide a crisp one-line `relevance_reason`.\n"
            'Return JSON: {"relevance": "Directly relevant|Partly relevant|Off-topic", "relevance_reason": "..."}'
        )
        data = await self._generate_json(prompt, temperature=0.1)
        rel = data.get("relevance", "Partly relevant")
        if rel not in {"Directly relevant", "Partly relevant", "Off-topic"}:
            rel = "Partly relevant"
        return {
            "relevance": rel,
            "relevance_reason": (data.get("relevance_reason") or "Addresses aspects of the query.").strip(),
        }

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
        return await self._generate_json(prompt, temperature=0.05)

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
            return await self._generate_json(prompt, temperature=0.1)

        prompt = (
            "Write a concise 2-3 sentence overall evidence summary evaluating this claim based strictly on the analyzed papers.\n"
            f"Claim: {query}\n"
            f"Analyzed papers:\n{json.dumps(papers_brief, ensure_ascii=False, indent=2)}\n\n"
            'Return JSON: {"summary": "..."}'
        )
        return await self._generate_json(prompt, temperature=0.1)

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
        data = await self._generate_json(prompt, temperature=0.15)
        papers_map: Dict[str, PaperUrduTranslation] = {}
        raw_papers = data.get("papers") or {}
        for p in result.papers:
            item = raw_papers.get(p.paper_id) or {}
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
