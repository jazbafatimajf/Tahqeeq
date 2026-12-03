"""Async multi-source academic paper retrieval and open-access full-text extraction."""

from __future__ import annotations

import asyncio
import hashlib
import io
import logging
import re
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urljoin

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


def _extract_pmcid(*values: Optional[str]) -> Optional[str]:
    """Extract a normalized PMCID (e.g. 'PMC1234567') from IDs or PMC/EuropePMC URLs."""
    for val in values:
        if not val or not isinstance(val, str):
            continue
        match = re.search(r"\b(PMC\d+)\b", val, flags=re.IGNORECASE)
        if match:
            return match.group(1).upper()
        epmc_match = re.search(r"europepmc\.org/article/PMC/(\d+)", val, flags=re.IGNORECASE)
        if epmc_match:
            return f"PMC{epmc_match.group(1)}"
    return None


def _extract_arxiv_id(*values: Optional[str]) -> Optional[str]:
    """Extract an arXiv identifier from URLs or arXiv DOIs."""
    for val in values:
        if not val or not isinstance(val, str):
            continue
        url_match = re.search(
            r"arxiv\.org/(?:abs|pdf|html)/([A-Za-z\-]+/\d{7}(?:v\d+)?|\d{4}\.\d{4,5}(?:v\d+)?)",
            val,
            flags=re.IGNORECASE,
        )
        if url_match:
            return url_match.group(1)
        doi_match = re.search(r"10\.48550/arxiv\.(\d{4}\.\d{4,5}(?:v\d+)?)", val, flags=re.IGNORECASE)
        if doi_match:
            return doi_match.group(1)
    return None


def has_fulltext_route(paper: CandidatePaper) -> bool:
    """Return True when a candidate exposes at least one likely open-access full-text route."""
    if _extract_pmcid(paper.pmcid, paper.url, paper.oa_html_url, paper.oa_pdf_url):
        return True
    if _extract_arxiv_id(paper.arxiv_id, paper.doi, paper.url, paper.oa_html_url, paper.oa_pdf_url):
        return True
    if paper.oa_pdf_url or paper.extra_oa_urls:
        return True
    return bool(paper.oa_html_url and paper.is_open_access)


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


NON_RETRYABLE_HTTP_STATUSES = {400, 401, 403, 404, 410, 422, 451}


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
            if resp.status_code in NON_RETRYABLE_HTTP_STATUSES:
                resp.raise_for_status()
            if resp.status_code in {429, 500, 502, 503, 504} and attempt < max_attempts:
                retry_after = float(resp.headers.get("Retry-After", base_delay * (2 ** (attempt - 1))))
                await asyncio.sleep(min(retry_after, 6.0))
                continue
            resp.raise_for_status()
            return resp
        except httpx.HTTPStatusError as exc:
            last_exc = _sanitize_exception(exc, secret)
            if exc.response.status_code in NON_RETRYABLE_HTTP_STATUSES or attempt >= max_attempts:
                break
            await asyncio.sleep(base_delay * (2 ** (attempt - 1)))
        except (httpx.TimeoutException, httpx.TransportError) as exc:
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
        self.fulltext_headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36 "
                f"ResearchVerifier/1.0 ({mailto or 'research'})"
            ),
            "Accept": "application/xml, text/xml, application/pdf, text/html, application/xhtml+xml;q=0.9, */*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }
        auth_mode = "api_key" if api_key else ("mailto" if mailto else "anonymous")
        logger.info("PaperSourceClient initialized (OpenAlex auth=%s).", auth_mode)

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
        per_source_counts: Dict[str, int] = {}
        for src, res in zip(active_sources, results):
            if isinstance(res, Exception):
                logger.warning("Source %s failed for query %r: %s", src, query, res)
                continue
            per_source_counts[src] = len(res)
            merged.extend(res)

        deduped = deduplicate_candidates(merged)
        oa_count = sum(1 for p in deduped if has_fulltext_route(p))
        logger.info(
            "Search sources=%s per_source=%s merged=%d deduped=%d oa_routable=%d",
            active_sources,
            per_source_counts,
            len(merged),
            len(deduped),
            oa_count,
        )
        return deduped, active_sources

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
                if isinstance(a, dict) and isinstance(a.get("author"), dict) and a["author"].get("display_name")
            ]
            best_oa = work.get("best_oa_location") or {}
            primary_loc = work.get("primary_location") or {}
            oa_info = work.get("open_access") or {}
            ids_info = work.get("ids") or {}

            candidate_pdf_urls: List[str] = []
            candidate_html_urls: List[str] = []
            if best_oa.get("pdf_url"):
                candidate_pdf_urls.append(str(best_oa["pdf_url"]).strip())
            if primary_loc.get("is_oa") and primary_loc.get("pdf_url"):
                candidate_pdf_urls.append(str(primary_loc["pdf_url"]).strip())
            if best_oa.get("landing_page_url"):
                candidate_html_urls.append(str(best_oa["landing_page_url"]).strip())
            if oa_info.get("oa_url"):
                oa_u = str(oa_info["oa_url"]).strip()
                if ".pdf" in oa_u.lower():
                    candidate_pdf_urls.append(oa_u)
                else:
                    candidate_html_urls.append(oa_u)
            for loc in work.get("locations") or []:
                if not isinstance(loc, dict):
                    continue
                if loc.get("is_oa"):
                    if loc.get("pdf_url"):
                        candidate_pdf_urls.append(str(loc["pdf_url"]).strip())
                    if loc.get("landing_page_url"):
                        candidate_html_urls.append(str(loc["landing_page_url"]).strip())

            # Deduplicate preserving order
            pdf_urls = list(dict.fromkeys(u for u in candidate_pdf_urls if u))
            html_urls = list(dict.fromkeys(u for u in candidate_html_urls if u and u not in pdf_urls))

            url = (
                primary_loc.get("landing_page_url")
                or (f"https://doi.org/{doi}" if doi else work.get("id", ""))
            )
            pmcid = _extract_pmcid(ids_info.get("pmcid"), *pdf_urls, *html_urls, url)
            arxiv_id = _extract_arxiv_id(doi, url, *pdf_urls, *html_urls)
            oa_pdf = pdf_urls[0] if pdf_urls else None
            oa_html = html_urls[0] if html_urls else None
            extra_urls = [u for u in (pdf_urls[1:] + html_urls[1:]) if u]
            is_oa = bool(oa_info.get("is_oa")) or bool(pmcid) or bool(oa_pdf)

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
                    pmcid=pmcid,
                    arxiv_id=arxiv_id,
                    oa_pdf_url=oa_pdf,
                    oa_html_url=oa_html,
                    extra_oa_urls=extra_urls,
                    is_open_access=is_oa,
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
            pmcid = _extract_pmcid(item.get("pmcid"))
            pmid = item.get("pmid")
            pub_year = item.get("pubYear")
            year = int(pub_year) if pub_year and str(pub_year).isdigit() else None
            author_str = item.get("authorString") or ""
            authors = [a.strip() for a in author_str.split(",") if a.strip()][:6]

            is_oa = item.get("isOpenAccess") == "Y" or item.get("inPMC") == "Y"
            pdf_urls: List[str] = []
            html_urls: List[str] = []
            for ft in item.get("fullTextUrlList", {}).get("fullTextUrl", []):
                if not isinstance(ft, dict):
                    continue
                doc_style = (ft.get("documentStyle") or "").lower()
                avail_code = (ft.get("availabilityCode") or "").upper()
                avail_text = (ft.get("availability") or "").lower()
                ft_url = (ft.get("url") or "").strip()
                if not ft_url:
                    continue
                if avail_code in {"OA", "F"} or "open access" in avail_text or avail_text == "free":
                    if doc_style == "pdf":
                        pdf_urls.append(ft_url)
                    elif doc_style in {"html", "doi", "xml"}:
                        html_urls.append(ft_url)

            pdf_urls = list(dict.fromkeys(pdf_urls))
            html_urls = list(dict.fromkeys(u for u in html_urls if u not in pdf_urls))
            oa_pdf_url = pdf_urls[0] if pdf_urls else None
            oa_html_url = html_urls[0] if html_urls else None
            extra_oa_urls = [u for u in (pdf_urls[1:] + html_urls[1:]) if u]

            url = (
                f"https://europepmc.org/article/PMC/{pmcid.replace('PMC', '')}"
                if pmcid
                else (
                    f"https://europepmc.org/article/MED/{pmid}"
                    if pmid
                    else (f"https://doi.org/{doi}" if doi else oa_html_url or "")
                )
            )
            arxiv_id = _extract_arxiv_id(doi, url, oa_pdf_url, oa_html_url, *extra_oa_urls)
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
                    arxiv_id=arxiv_id,
                    oa_pdf_url=oa_pdf_url,
                    oa_html_url=oa_html_url,
                    extra_oa_urls=extra_oa_urls,
                    is_open_access=is_oa or bool(pmcid) or bool(oa_pdf_url),
                )
            )
        return papers

    async def _parse_full_text_response(
        self,
        resp: httpx.Response,
        expected_kind: str,
        abstract: str,
        min_delta: int,
    ) -> Optional[str]:
        """Parse an HTTP response as PDF, JATS XML, or HTML based on content sniffing."""
        content_type = resp.headers.get("content-type", "").lower()
        body_bytes = resp.content or b""
        head_str = resp.text[:600].lstrip().lower() if body_bytes else ""

        is_pdf = (
            "pdf" in content_type
            or body_bytes[:4] == b"%PDF"
            or (expected_kind == "pdf" and "html" not in content_type and "xml" not in content_type)
        )
        if is_pdf and body_bytes[:4] == b"%PDF":
            text = await asyncio.to_thread(extract_text_from_pdf_bytes, body_bytes)
        elif (
            expected_kind == "xml" and "html" not in content_type and not head_str.startswith("<!doctype html")
        ) or "xml" in content_type or head_str.startswith(("<?xml", "<article", "<!doctype article")):
            text = extract_text_from_jats_xml(resp.text)
        elif "html" in content_type or "<html" in head_str or "<!doctype html" in head_str:
            text = extract_text_from_html(resp.text)
        else:
            return None

        min_len = max(len(abstract) + min_delta, 600)
        return text if len(text) > min_len else None

    async def fetch_full_text_with_reason(
        self, paper: CandidatePaper
    ) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """Attempt to fetch free open-access full text (XML, HTML, or PDF).

        Returns (full_text, full_text_url, failure_reason) where failure_reason is one of:
        'no open-access link', 'download failed', 'parse failed', 'timeout', or None on success.
        """
        pmcid = _extract_pmcid(paper.pmcid, paper.url, paper.oa_html_url, paper.oa_pdf_url)
        arxiv_id = _extract_arxiv_id(
            paper.arxiv_id, paper.doi, paper.url, paper.oa_html_url, paper.oa_pdf_url
        )

        attempts: List[Tuple[str, str, int]] = []
        seen_urls: set[str] = set()

        def _add_attempt(kind: str, raw_url: Optional[str], min_delta: int) -> None:
            if not raw_url:
                return
            cleaned = raw_url.strip()
            if not cleaned or cleaned in seen_urls:
                return
            seen_urls.add(cleaned)
            attempts.append((kind, cleaned, min_delta))

        # 1. Europe PMC XML + PDF + HTML when PMCID is known (works reliably in Cloud Run)
        if pmcid:
            _add_attempt("xml", EUROPE_PMC_FULLTEXT_URL.format(pmcid=pmcid), 300)
            _add_attempt(
                "pdf",
                f"https://europepmc.org/backend/ptpmcrender.fcgi?accid={pmcid}&blobtype=pdf",
                300,
            )
            _add_attempt(
                "html",
                f"https://europepmc.org/article/PMC/{pmcid.replace('PMC', '')}",
                350,
            )

        # 2. arXiv HTML & PDF routes
        if arxiv_id:
            _add_attempt("html", paper.oa_html_url or f"https://arxiv.org/html/{arxiv_id}", 300)
            _add_attempt("pdf", paper.oa_pdf_url or f"https://arxiv.org/pdf/{arxiv_id}", 300)

        # 3. Direct Open-Access PDF URLs (primary + backup locations)
        _add_attempt("pdf", paper.oa_pdf_url, 300)
        for extra_url in paper.extra_oa_urls:
            if ".pdf" in extra_url.lower() or "/pdf" in extra_url.lower():
                _add_attempt("pdf", extra_url, 300)

        # 4. Open-Access HTML / landing URLs (plus embedded citation_pdf_url discovery)
        if paper.is_open_access or pmcid or arxiv_id:
            _add_attempt("html", paper.oa_html_url, 400)
            for extra_url in paper.extra_oa_urls:
                _add_attempt("html", extra_url, 400)

        if not attempts:
            return None, None, "no open-access link"

        last_failure = "download failed"
        timeout_cfg = httpx.Timeout(self.settings.fulltext_timeout_seconds, connect=5.0)
        async with httpx.AsyncClient(
            timeout=timeout_cfg,
            headers=self.fulltext_headers,
            follow_redirects=True,
        ) as client:
            idx = 0
            followed_citation_pdf = False
            while idx < len(attempts):
                kind, url, min_delta = attempts[idx]
                idx += 1
                try:
                    resp = await request_with_retry(client, "GET", url, max_attempts=2)
                except httpx.TimeoutException:
                    last_failure = "timeout"
                    logger.info("[fulltext] TIMEOUT (%s) %s -> %s", kind, paper.paper_id, url)
                    continue
                except httpx.HTTPStatusError as exc:
                    status = exc.response.status_code if exc.response is not None else "?"
                    last_failure = "download failed"
                    logger.info("[fulltext] HTTP %s (%s) %s -> %s", status, kind, paper.paper_id, url)
                    continue
                except Exception as exc:
                    last_failure = "download failed"
                    logger.debug("[fulltext] Download failed (%s) %s -> %s: %s", kind, paper.paper_id, url, exc)
                    continue

                try:
                    text = await self._parse_full_text_response(resp, kind, paper.abstract, min_delta)
                    if text:
                        logger.info(
                            "[fulltext] OK (%s, %d chars) %s <- %s",
                            kind,
                            len(text),
                            paper.paper_id,
                            url,
                        )
                        return text, url, None

                    # If an OA HTML landing page links to a citation_pdf_url, enqueue that PDF once
                    if not followed_citation_pdf:
                        ctype = resp.headers.get("content-type", "").lower()
                        if "html" in ctype or "<html" in resp.text[:600].lower():
                            pdf_link = extract_citation_pdf_url(resp.text, str(resp.url))
                            if pdf_link and pdf_link not in seen_urls:
                                followed_citation_pdf = True
                                seen_urls.add(pdf_link)
                                attempts.insert(idx, ("pdf", pdf_link, 300))

                    last_failure = "parse failed"
                    logger.info("[fulltext] PARSE/SHORT (%s) %s <- %s", kind, paper.paper_id, url)
                except Exception as exc:
                    logger.debug("[fulltext] Parse failed (%s) %s -> %s: %s", kind, paper.paper_id, url, exc)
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
            # Merge richer metadata (e.g., PMCID, arXiv ID, or alternate OA URLs) onto existing entry.
            existing = deduped[existing_idx]
            if not existing.pmcid and paper.pmcid:
                existing.pmcid = paper.pmcid
            if not existing.arxiv_id and paper.arxiv_id:
                existing.arxiv_id = paper.arxiv_id
            if not existing.oa_pdf_url and paper.oa_pdf_url:
                existing.oa_pdf_url = paper.oa_pdf_url
            elif paper.oa_pdf_url and paper.oa_pdf_url != existing.oa_pdf_url:
                if paper.oa_pdf_url not in existing.extra_oa_urls:
                    existing.extra_oa_urls.append(paper.oa_pdf_url)
            if not existing.oa_html_url and paper.oa_html_url:
                existing.oa_html_url = paper.oa_html_url
            elif paper.oa_html_url and paper.oa_html_url != existing.oa_html_url:
                if paper.oa_html_url not in existing.extra_oa_urls:
                    existing.extra_oa_urls.append(paper.oa_html_url)
            for u in paper.extra_oa_urls:
                if u not in existing.extra_oa_urls and u not in {existing.oa_pdf_url, existing.oa_html_url}:
                    existing.extra_oa_urls.append(u)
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


def extract_citation_pdf_url(html_text: str, base_url: str) -> Optional[str]:
    """Extract a publisher's <meta name='citation_pdf_url'> target if present in OA HTML."""
    soup = BeautifulSoup(html_text[:80000], "html.parser")
    meta = soup.find("meta", attrs={"name": re.compile(r"^citation_pdf_url$", re.I)})
    if meta and meta.get("content"):
        raw = str(meta["content"]).strip()
        if raw:
            return urljoin(base_url, raw)
    return None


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

