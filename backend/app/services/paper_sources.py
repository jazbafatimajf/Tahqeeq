"""Async multi-source academic paper retrieval and open-access full-text extraction."""

from __future__ import annotations

import asyncio
import hashlib
import io
import logging
import re
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Tuple

import httpx
from bs4 import BeautifulSoup
from pypdf import PdfReader

from app.config import Settings
from app.schemas.models import CandidatePaper, SourceType

logger = logging.getLogger(__name__)

OPENALEX_URL = "https://api.openalex.org/works"
ARXIV_URL = "https://export.arxiv.org/api/query"
EUROPE_PMC_SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
EUROPE_PMC_FULLTEXT_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"

BIOMED_KEYWORDS = {
    "health", "disease", "clinical", "patient", "patients", "trial", "randomized",
    "dengue", "malaria", "diabetes", "cancer", "vaccine", "infection", "virus",
    "bacteria", "drug", "therapy", "treatment", "mortality", "hospital", "fever",
    "heat stress", "heatwave", "cardiovascular", "crop", "wheat", "rice", "yield",
    "agriculture", "soil", "drought", "nutrition", "gene", "protein", "insulin",
    "epidemic", "public health", "pregnancy", "antibiotic", "vitamin",
}

ARXIV_KEYWORDS = {
    "algorithm", "neural", "transformer", "llm", "language model", "machine learning",
    "deep learning", "quantum", "physics", "mathematics", "theorem", "cryptography",
    "robotics", "computer vision", "software", "compiler", "climate model",
    "satellite", "remote sensing", "hydrology", "optimization", "graph", "benchmark",
}


def normalize_doi(doi: Optional[str]) -> Optional[str]:
    """Normalize DOI strings by stripping resolver URLs and lowercasing."""
    if not doi:
        return None
    cleaned = doi.strip().lower()
    cleaned = re.sub(r"^https?://(dx\.)?doi\.org/", "", cleaned)
    return cleaned or None


def normalize_title(title: str) -> str:
    """Normalize a paper title for deduplication."""
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


def make_paper_id(doi: Optional[str], title: str, source: SourceType) -> str:
    """Create a deterministic document ID from DOI or normalized title."""
    norm_doi = normalize_doi(doi)
    key = f"doi:{norm_doi}" if norm_doi else f"title:{normalize_title(title)}:{source}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]


def choose_sources(query: str) -> List[SourceType]:
    """Select OpenAlex plus domain-appropriate secondary sources (arXiv / Europe PMC)."""
    q_lower = query.lower()
    sources: List[SourceType] = ["openalex"]

    has_biomed = any(kw in q_lower for kw in BIOMED_KEYWORDS)
    has_arxiv = any(kw in q_lower for kw in ARXIV_KEYWORDS)

    if has_biomed:
        sources.append("europe_pmc")
    if has_arxiv:
        sources.append("arxiv")

    # For broad or interdisciplinary topics with no explicit keyword hit, query all three.
    if len(sources) == 1:
        sources.extend(["europe_pmc", "arxiv"])
    return sources


def reconstruct_openalex_abstract(inverted_index: Optional[Dict[str, List[int]]]) -> str:
    """Rebuild abstract text from OpenAlex's abstract_inverted_index structure."""
    if not inverted_index:
        return ""
    position_words: List[Tuple[int, str]] = []
    for word, positions in inverted_index.items():
        for pos in positions:
            position_words.append((pos, word))
    if not position_words:
        return ""
    position_words.sort(key=lambda item: item[0])
    return " ".join(word for _, word in position_words)


def _mask_secret(text: str, secret: Optional[str] = None) -> str:
    """Mask API keys or bearer tokens in URLs and error strings."""
    masked = re.sub(r"(api_key=)[^&\s\"']+", r"\1***", text, flags=re.IGNORECASE)
    masked = re.sub(r"(Bearer\s+)[^\s\"']+", r"\1***", masked, flags=re.IGNORECASE)
    if secret and secret.strip():
        masked = masked.replace(secret.strip(), "***")
    return masked


def _sanitize_exception(exc: Exception, secret: Optional[str] = None) -> Exception:
    """Return an exception with any API key or keyed URL masked."""
    safe_msg = _mask_secret(str(exc), secret)
    if isinstance(exc, httpx.HTTPStatusError):
        safe_url = _mask_secret(str(exc.request.url), secret)
        safe_req = httpx.Request(exc.request.method, safe_url)
        return httpx.HTTPStatusError(safe_msg, request=safe_req, response=exc.response)
    if isinstance(exc, httpx.RequestError):
        safe_url = _mask_secret(str(exc.request.url), secret)
        safe_req = httpx.Request(exc.request.method, safe_url)
        return type(exc)(safe_msg, request=safe_req)
    return RuntimeError(safe_msg)


async def request_with_retry(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    params: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    max_attempts: int = 3,
    base_delay: float = 0.8,
    secret: Optional[str] = None,
) -> httpx.Response:
    """Execute an async HTTP request with exponential backoff on transient failures."""
    last_exc: Optional[Exception] = None
    for attempt in range(1, max_attempts + 1):
        try:
            resp = await client.request(method, url, params=params, headers=headers)
            if resp.status_code in {429, 500, 502, 503, 504} and attempt < max_attempts:
                retry_after = float(resp.headers.get("Retry-After", base_delay * (2 ** (attempt - 1))))
                await asyncio.sleep(min(retry_after, 6.0))
                continue
            resp.raise_for_status()
            return resp
        except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
            last_exc = _sanitize_exception(exc, secret)
            if attempt >= max_attempts:
                break
            await asyncio.sleep(base_delay * (2 ** (attempt - 1)))
    assert last_exc is not None
    raise last_exc


class PaperSourceClient:
    """Client for querying OpenAlex, arXiv, and Europe PMC plus fetching open-access full text."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        api_key = (settings.openalex_api_key or "").strip()
        mailto = (settings.openalex_mailto or "").strip()
        user_agent = (
            f"ResearchVerifier/1.0 (mailto:{mailto})"
            if (not api_key and mailto)
            else "ResearchVerifier/1.0"
        )
        self.headers = {"User-Agent": user_agent}

    async def _openalex_get(
        self,
        client: httpx.AsyncClient,
        url: str,
        params: Optional[Dict[str, Any]] = None,
    ) -> httpx.Response:
        """Send an OpenAlex GET request using OPENALEX_API_KEY, falling back to mailto or neither."""
        req_params = dict(params or {})
        req_headers: Dict[str, str] = {}
        api_key = (self.settings.openalex_api_key or "").strip()
        mailto = (self.settings.openalex_mailto or "").strip()

        if api_key:
            req_headers["Authorization"] = f"Bearer {api_key}"
        elif mailto:
            req_params["mailto"] = mailto

        return await request_with_retry(
            client,
            "GET",
            url,
            params=req_params,
            headers=req_headers or None,
            secret=api_key or None,
        )

    async def search_sources(
        self,
        query: str,
        sources: Optional[List[SourceType]] = None,
        per_source_limit: int = 8,
    ) -> Tuple[List[CandidatePaper], List[SourceType]]:
        """Query selected academic sources concurrently and return deduplicated candidates."""
        active_sources = sources or choose_sources(query)
        async with httpx.AsyncClient(
            timeout=self.settings.http_timeout_seconds,
            headers=self.headers,
            follow_redirects=True,
        ) as client:
            tasks = []
            for src in active_sources:
                if src == "openalex":
                    tasks.append(self._search_openalex(client, query, per_source_limit))
                elif src == "arxiv":
                    tasks.append(self._search_arxiv(client, query, per_source_limit))
                elif src == "europe_pmc":
                    tasks.append(self._search_europe_pmc(client, query, per_source_limit))

            results = await asyncio.gather(*tasks, return_exceptions=True)

        merged: List[CandidatePaper] = []
        for src, res in zip(active_sources, results):
            if isinstance(res, Exception):
                logger.warning("Source %s failed for query %r: %s", src, query, res)
                continue
            merged.extend(res)

        return deduplicate_candidates(merged), active_sources

    async def _search_openalex(
        self, client: httpx.AsyncClient, query: str, limit: int
    ) -> List[CandidatePaper]:
        params = {
            "search": query,
            "per-page": limit,
            "filter": "has_abstract:true",
        }
        resp = await self._openalex_get(client, OPENALEX_URL, params=params)
        data = resp.json()
        papers: List[CandidatePaper] = []
        for work in data.get("results", []):
            title = (work.get("title") or "").strip()
            if not title:
                continue
            abstract = reconstruct_openalex_abstract(work.get("abstract_inverted_index"))
            if not abstract:
                continue
            doi = normalize_doi(work.get("doi"))
            authors = [
                a.get("author", {}).get("display_name", "")
                for a in work.get("authorships", [])[:6]
                if a.get("author", {}).get("display_name")
            ]
            best_oa = work.get("best_oa_location") or {}
            primary_loc = work.get("primary_location") or {}
            oa_info = work.get("open_access") or {}
            url = (
                primary_loc.get("landing_page_url")
                or (f"https://doi.org/{doi}" if doi else work.get("id", ""))
            )
            oa_pdf = best_oa.get("pdf_url")
            oa_html = best_oa.get("landing_page_url") or oa_info.get("oa_url")
            papers.append(
                CandidatePaper(
                    paper_id=make_paper_id(doi, title, "openalex"),
                    title=title,
                    authors=authors,
                    year=work.get("publication_year"),
                    doi=doi,
                    url=url,
                    source="openalex",
                    abstract=abstract,
                    oa_pdf_url=oa_pdf,
                    oa_html_url=oa_html,
                    is_open_access=bool(oa_info.get("is_oa")),
                )
            )
        return papers

    async def _search_arxiv(
        self, client: httpx.AsyncClient, query: str, limit: int
    ) -> List[CandidatePaper]:
        params = {
            "search_query": f"all:{query}",
            "start": 0,
            "max_results": limit,
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
        resp = await request_with_retry(client, "GET", ARXIV_URL, params=params)
        root = ET.fromstring(resp.text)
        ns = {
            "atom": "http://www.w3.org/2005/Atom",
            "arxiv": "http://arxiv.org/schemas/atom",
        }
        papers: List[CandidatePaper] = []
        for entry in root.findall("atom:entry", ns):
            raw_title = entry.findtext("atom:title", default="", namespaces=ns)
            title = re.sub(r"\s+", " ", raw_title).strip()
            raw_summary = entry.findtext("atom:summary", default="", namespaces=ns)
            abstract = re.sub(r"\s+", " ", raw_summary).strip()
            if not title or not abstract:
                continue

            entry_id = entry.findtext("atom:id", default="", namespaces=ns).strip()
            arxiv_id_match = re.search(r"arxiv\.org/abs/(.+)$", entry_id)
            arxiv_id = arxiv_id_match.group(1) if arxiv_id_match else None
            published = entry.findtext("atom:published", default="", namespaces=ns)
            year = int(published[:4]) if len(published) >= 4 and published[:4].isdigit() else None
            doi = normalize_doi(entry.findtext("arxiv:doi", default="", namespaces=ns))
            authors = [
                a.findtext("atom:name", default="", namespaces=ns).strip()
                for a in entry.findall("atom:author", ns)[:6]
            ]
            authors = [a for a in authors if a]

            papers.append(
                CandidatePaper(
                    paper_id=make_paper_id(doi, title, "arxiv"),
                    title=title,
                    authors=authors,
                    year=year,
                    doi=doi,
                    url=entry_id or f"https://arxiv.org/abs/{arxiv_id}",
                    source="arxiv",
                    abstract=abstract,
                    arxiv_id=arxiv_id,
                    oa_pdf_url=f"https://arxiv.org/pdf/{arxiv_id}" if arxiv_id else None,
                    oa_html_url=f"https://arxiv.org/html/{arxiv_id}" if arxiv_id else None,
                    is_open_access=True,
                )
            )
        return papers

    async def _search_europe_pmc(
        self, client: httpx.AsyncClient, query: str, limit: int
    ) -> List[CandidatePaper]:
        params = {
            "query": f"{query} AND HAS_ABSTRACT:Y",
            "resultType": "core",
            "pageSize": limit,
            "format": "json",
        }
        resp = await request_with_retry(client, "GET", EUROPE_PMC_SEARCH_URL, params=params)
        data = resp.json()
        papers: List[CandidatePaper] = []
        for item in data.get("resultList", {}).get("result", []):
            title = re.sub(r"<[^>]+>", "", (item.get("title") or "")).strip()
            abstract = re.sub(r"<[^>]+>", "", (item.get("abstractText") or "")).strip()
            if not title or not abstract:
                continue

            doi = normalize_doi(item.get("doi"))
            pmcid = item.get("pmcid")
            pmid = item.get("pmid")
            pub_year = item.get("pubYear")
            year = int(pub_year) if pub_year and str(pub_year).isdigit() else None
            author_str = item.get("authorString") or ""
            authors = [a.strip() for a in author_str.split(",") if a.strip()][:6]

            is_oa = item.get("isOpenAccess") == "Y"
            oa_pdf_url = None
            oa_html_url = None
            for ft in item.get("fullTextUrlList", {}).get("fullTextUrl", []):
                doc_style = (ft.get("documentStyle") or "").lower()
                if ft.get("availabilityCode") == "OA":
                    if doc_style == "pdf" and not oa_pdf_url:
                        oa_pdf_url = ft.get("url")
                    elif doc_style in {"html", "doi"} and not oa_html_url:
                        oa_html_url = ft.get("url")

            url = (
                f"https://europepmc.org/article/PMC/{pmcid.replace('PMC', '')}"
                if pmcid
                else (
                    f"https://europepmc.org/article/MED/{pmid}"
                    if pmid
                    else (f"https://doi.org/{doi}" if doi else oa_html_url or "")
                )
            )
            papers.append(
                CandidatePaper(
                    paper_id=make_paper_id(doi, title, "europe_pmc"),
                    title=title,
                    authors=authors,
                    year=year,
                    doi=doi,
                    url=url,
                    source="europe_pmc",
                    abstract=abstract,
                    pmcid=pmcid,
                    oa_pdf_url=oa_pdf_url,
                    oa_html_url=oa_html_url,
                    is_open_access=is_oa or bool(pmcid),
                )
            )
        return papers

    async def fetch_full_text_with_reason(
        self, paper: CandidatePaper
    ) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """Attempt to fetch free open-access full text (XML, HTML, or PDF).

        Returns (full_text, full_text_url, failure_reason) where failure_reason is one of:
        'no open-access link', 'download failed', 'parse failed', 'timeout', or None on success.
        """
        attempts: List[Tuple[str, str, int]] = []
        if paper.pmcid:
            attempts.append(("xml", EUROPE_PMC_FULLTEXT_URL.format(pmcid=paper.pmcid), 300))
        if paper.arxiv_id and paper.oa_html_url:
            attempts.append(("html", paper.oa_html_url, 300))
        if paper.oa_pdf_url:
            attempts.append(("pdf", paper.oa_pdf_url, 300))
        if paper.oa_html_url and paper.is_open_access:
            attempts.append(("html", paper.oa_html_url, 450))

        if not attempts:
            return None, None, "no open-access link"

        last_failure = "download failed"
        async with httpx.AsyncClient(
            timeout=self.settings.fulltext_timeout_seconds,
            headers=self.headers,
            follow_redirects=True,
        ) as client:
            for kind, url, min_delta in attempts:
                try:
                    resp = await request_with_retry(client, "GET", url, max_attempts=2)
                except httpx.TimeoutException:
                    last_failure = "timeout"
                    continue
                except Exception as exc:
                    logger.debug("Full-text download failed (%s) for %s: %s", kind, url, exc)
                    last_failure = "download failed"
                    continue

                try:
                    content_type = resp.headers.get("content-type", "").lower()
                    if kind == "xml":
                        text = extract_text_from_jats_xml(resp.text)
                    elif kind == "pdf":
                        if "pdf" not in content_type and resp.content[:4] != b"%PDF":
                            last_failure = "parse failed"
                            continue
                        text = await asyncio.to_thread(extract_text_from_pdf_bytes, resp.content)
                    else:
                        if "html" not in content_type and "<html" not in resp.text[:400].lower():
                            last_failure = "parse failed"
                            continue
                        text = extract_text_from_html(resp.text)

                    if len(text) > len(paper.abstract) + min_delta:
                        return text, url, None
                    last_failure = "parse failed"
                except Exception as exc:
                    logger.debug("Full-text parse failed (%s) for %s: %s", kind, url, exc)
                    last_failure = "parse failed"

        return None, None, last_failure

    async def fetch_full_text(self, paper: CandidatePaper) -> Tuple[Optional[str], Optional[str]]:
        """Backward-compatible wrapper returning (full_text, full_text_url)."""
        text, url, _ = await self.fetch_full_text_with_reason(paper)
        return text, url


def deduplicate_candidates(papers: List[CandidatePaper]) -> List[CandidatePaper]:
    """Deduplicate candidate papers across sources by normalized DOI and normalized title."""
    seen_dois: Dict[str, int] = {}
    seen_titles: Dict[str, int] = {}
    deduped: List[CandidatePaper] = []

    for paper in papers:
        norm_doi = normalize_doi(paper.doi)
        norm_title = normalize_title(paper.title)

        existing_idx: Optional[int] = None
        if norm_doi and norm_doi in seen_dois:
            existing_idx = seen_dois[norm_doi]
        elif norm_title and norm_title in seen_titles:
            existing_idx = seen_titles[norm_title]

        if existing_idx is not None:
            # Merge richer metadata (e.g., PMCID or OA PDF URL) onto existing entry.
            existing = deduped[existing_idx]
            if not existing.pmcid and paper.pmcid:
                existing.pmcid = paper.pmcid
            if not existing.oa_pdf_url and paper.oa_pdf_url:
                existing.oa_pdf_url = paper.oa_pdf_url
            if not existing.oa_html_url and paper.oa_html_url:
                existing.oa_html_url = paper.oa_html_url
            if len(paper.abstract) > len(existing.abstract):
                existing.abstract = paper.abstract
            existing.is_open_access = existing.is_open_access or paper.is_open_access
            continue

        idx = len(deduped)
        deduped.append(paper)
        if norm_doi:
            seen_dois[norm_doi] = idx
        if norm_title:
            seen_titles[norm_title] = idx

    return deduped


def extract_text_from_jats_xml(xml_text: str) -> str:
    """Extract clean article prose from Europe PMC JATS fullTextXML."""
    root = ET.fromstring(xml_text)
    chunks: List[str] = []
    for elem in root.iter():
        tag = elem.tag.split("}")[-1].lower()
        if tag in {"p", "title"}:
            text = re.sub(r"\s+", " ", "".join(elem.itertext())).strip()
            if len(text) > 20:
                chunks.append(text)
    return "\n\n".join(chunks)[:65000]


def extract_text_from_html(html_text: str) -> str:
    """Extract readable article paragraphs from open-access HTML pages."""
    soup = BeautifulSoup(html_text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()
    paragraphs = []
    for p in soup.find_all(["p", "h2", "h3"]):
        txt = re.sub(r"\s+", " ", p.get_text(" ", strip=True)).strip()
        if len(txt) > 40:
            paragraphs.append(txt)
    return "\n\n".join(paragraphs)[:65000]


def extract_text_from_pdf_bytes(pdf_bytes: bytes) -> str:
    """Extract text from open-access PDF bytes using pypdf (first ~18 pages)."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages_text: List[str] = []
    for page in reader.pages[:18]:
        txt = page.extract_text() or ""
        cleaned = re.sub(r"\s+", " ", txt).strip()
        if cleaned:
            pages_text.append(cleaned)
    return "\n\n".join(pages_text)[:65000]


PaperSourceService = PaperSourceClient

