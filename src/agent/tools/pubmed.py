"""PubMed retrieval tools, thin wrappers over NCBI E-utilities.

Public API:

    search_pubmed(query, *, mindate=None, maxdate=None,
                  article_types=None, retmax=20) -> list[str]   # PMIDs
    fetch_abstracts(pmids) -> list[Evidence]

Plain functions the graph calls directly (not model-picked tools), so retrieval
stays predictable and cheap. Both use a lazily built default PubMedClient that
handles rate limits and retries. Pass your own client in tests.

NCBI docs: https://www.ncbi.nlm.nih.gov/books/NBK25501/
Rate limits are 3 req/s without a key, 10 with one. Set NCBI_API_KEY (and
NCBI_EMAIL) to get the higher limit.
"""

from __future__ import annotations

import os
import re
import threading
import time
import xml.etree.ElementTree as ET
from typing import Iterable

import httpx

from agent.cache import RetrievalCache, make_search_key
from agent.logging_config import get_logger
from agent.state import Evidence

log = get_logger("agent.tools.pubmed")

__all__ = ["search_pubmed", "fetch_abstracts", "PubMedClient", "PubMedError"]

_EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
_TOOL_NAME = "healthtech_agent"

# Friendly names to PubMed publication-type tokens. Anything not here is passed
# through as a literal "<value>[pt]", so any valid pub type works.
_ARTICLE_TYPE_TAGS: dict[str, str] = {
    "rct": '"Randomized Controlled Trial"[pt]',
    "randomized controlled trial": '"Randomized Controlled Trial"[pt]',
    "systematic review": '"Systematic Review"[pt]',
    "meta-analysis": '"Meta-Analysis"[pt]',
    "meta analysis": '"Meta-Analysis"[pt]',
    "review": '"Review"[pt]',
    "guideline": '"Guideline"[pt]',
    "practice guideline": '"Practice Guideline"[pt]',
    "clinical trial": '"Clinical Trial"[pt]',
    "observational study": '"Observational Study"[pt]',
    "cohort": '"Cohort Studies"[mh]',
}

_YEAR_RE = re.compile(r"\b(1[89]\d{2}|20\d{2})\b")


class PubMedError(RuntimeError):
    """NCBI returned an error or we couldn't parse the response."""


def _article_type_clause(article_types: Iterable[str]) -> str:
    """Build an 'AND (x[pt] OR y[pt])' clause from friendly type names."""
    tokens = []
    for raw in article_types:
        key = raw.strip().lower()
        tokens.append(_ARTICLE_TYPE_TAGS.get(key, f'"{raw.strip()}"[pt]'))
    if not tokens:
        return ""
    return " AND (" + " OR ".join(tokens) + ")"


class _RateLimiter:
    """Keeps a minimum gap between requests. Thread-safe."""

    def __init__(self, min_interval: float) -> None:
        self._min_interval = min_interval
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def acquire(self) -> None:
        with self._lock:
            now = time.monotonic()
            wait = self._next_allowed - now
            if wait > 0:
                time.sleep(wait)
                now = time.monotonic()
            self._next_allowed = now + self._min_interval


class PubMedClient:
    """NCBI E-utilities client with rate limiting and retries.

    api_key / email fall back to NCBI_API_KEY / NCBI_EMAIL. http_client lets
    tests pass a MockTransport. cache is an optional RetrievalCache: when set,
    searches and abstracts come from it first (abstracts by partial hit, only
    the missing PMIDs get fetched). With no cache every call hits NCBI, which is
    what the offline tests do.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        email: str | None = None,
        timeout: float = 20.0,
        max_retries: int = 3,
        http_client: httpx.Client | None = None,
        cache: RetrievalCache | None = None,
    ) -> None:
        self._api_key = api_key or os.environ.get("NCBI_API_KEY") or None
        self._email = email or os.environ.get("NCBI_EMAIL") or None
        self._max_retries = max_retries
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(
            base_url=_EUTILS_BASE, timeout=timeout
        )
        self._cache = cache
        # 10 req/s with a key, 3 without, with a bit of margin
        self._limiter = _RateLimiter(min_interval=0.11 if self._api_key else 0.34)

    # lifecycle

    def close(self) -> None:
        if self._cache is not None:
            self._cache.flush()
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> "PubMedClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # internals

    def _common_params(self) -> dict[str, str]:
        params = {"db": "pubmed", "tool": _TOOL_NAME}
        if self._api_key:
            params["api_key"] = self._api_key
        if self._email:
            params["email"] = self._email
        return params

    def _request(self, method: str, path: str, **kwargs: object) -> httpx.Response:
        """Rate-limited request, backs off and retries on failure."""
        last_exc: Exception | None = None
        for attempt in range(self._max_retries + 1):
            self._limiter.acquire()
            try:
                resp = self._client.request(method, path, **kwargs)  # type: ignore[arg-type]
            except httpx.HTTPError as exc:
                last_exc = exc
            else:
                if resp.status_code == 429 or resp.status_code >= 500:
                    last_exc = PubMedError(
                        f"NCBI returned HTTP {resp.status_code} for {path}"
                    )
                else:
                    resp.raise_for_status()
                    return resp
            if attempt < self._max_retries:
                time.sleep(min(2.0**attempt, 8.0))
        assert last_exc is not None
        raise PubMedError(f"NCBI request to {path} failed after retries") from last_exc

    # public operations

    def search(
        self,
        query: str,
        *,
        mindate: str | int | None = None,
        maxdate: str | int | None = None,
        article_types: list[str] | None = None,
        retmax: int = 20,
    ) -> list[str]:
        if not query.strip():
            return []

        # cache check (TTL is applied inside the cache)
        cache_key = None
        if self._cache is not None:
            cache_key = make_search_key(query, mindate, maxdate, article_types, retmax)
            cached = self._cache.get_search(cache_key)
            if cached is not None:
                log.info("cache: search HIT (%d PMIDs)", len(cached))
                return cached

        pmids = self._search_ncbi(
            query, mindate=mindate, maxdate=maxdate,
            article_types=article_types, retmax=retmax,
        )
        if cache_key is not None:
            log.info("cache: search MISS, stored (%d PMIDs)", len(pmids))
            self._cache.put_search(cache_key, pmids)
        return pmids

    def _search_ncbi(
        self,
        query: str,
        *,
        mindate: str | int | None = None,
        maxdate: str | int | None = None,
        article_types: list[str] | None = None,
        retmax: int = 20,
    ) -> list[str]:
        term = query.strip()
        if article_types:
            term += _article_type_clause(article_types)

        params = self._common_params()
        params.update({"term": term, "retmax": str(retmax), "retmode": "json"})
        if mindate is not None or maxdate is not None:
            params["datetype"] = "pdat"
            # NCBI wants both ends, so default the open side to a wide bound
            params["mindate"] = str(mindate) if mindate is not None else "1800"
            params["maxdate"] = str(maxdate) if maxdate is not None else "3000"

        resp = self._request("GET", "/esearch.fcgi", params=params)
        try:
            payload = resp.json()
        except ValueError as exc:
            raise PubMedError("esearch returned non-JSON response") from exc

        result = payload.get("esearchresult", {})
        if "ERROR" in result:
            raise PubMedError(f"esearch error: {result['ERROR']}")
        return list(result.get("idlist", []))

    def fetch(self, pmids: list[str]) -> list[Evidence]:
        if not pmids:
            return []

        # no cache, just fetch (dedup the input so we don't waste a call)
        if self._cache is None:
            deduped = list(dict.fromkeys(pmids))
            by_pmid = self._fetch_ncbi(deduped)
            return [by_pmid[p] for p in deduped if p in by_pmid]

        # serve cached abstracts, fetch only the ones we're missing
        hits, misses = self._cache.get_abstracts(pmids)
        if misses:
            fetched = self._fetch_ncbi(misses)
            self._cache.put_abstracts(list(fetched.values()))
            hits.update(fetched)
        log.info(
            "cache: abstracts %d/%d HIT, %d fetched",
            len(pmids) - len(misses),
            len(pmids),
            len(misses),
        )
        # keep caller order, drop PMIDs NCBI didn't return, dedup
        seen: set[str] = set()
        out: list[Evidence] = []
        for p in pmids:
            if p in hits and p not in seen:
                seen.add(p)
                out.append(hits[p])
        return out

    def _fetch_ncbi(self, pmids: list[str]) -> dict[str, Evidence]:
        """Fetch and parse abstracts from NCBI, returns {pmid: Evidence}."""
        if not pmids:
            return {}
        params = self._common_params()
        params.update({"retmode": "xml", "rettype": "abstract"})
        # id goes in the POST body, the list can be long and comma-heavy
        data = {"id": ",".join(pmids)}

        resp = self._request("POST", "/efetch.fcgi", params=params, data=data)
        try:
            root = ET.fromstring(resp.content)
        except ET.ParseError as exc:
            raise PubMedError("efetch returned malformed XML") from exc

        return {
            ev["pmid"]: ev
            for art in root.findall(".//PubmedArticle")
            if (ev := _parse_article(art)) is not None
        }


# XML parsing helpers


def _text(el: ET.Element | None) -> str:
    """Flatten an element's text, inline markup like <i>/<sup> included."""
    if el is None:
        return ""
    return "".join(el.itertext()).strip()


def _parse_abstract(article: ET.Element) -> str:
    """Join AbstractText parts, keeping section labels like 'BACKGROUND:'."""
    parts: list[str] = []
    for node in article.findall(".//Abstract/AbstractText"):
        body = _text(node)
        if not body:
            continue
        label = node.get("Label")
        parts.append(f"{label}: {body}" if label else body)
    return "\n".join(parts)


def _parse_year(article: ET.Element) -> int | None:
    pubdate = article.find(".//Article/Journal/JournalIssue/PubDate")
    if pubdate is None:
        return None
    year_el = pubdate.find("Year")
    if year_el is not None and year_el.text:
        try:
            return int(year_el.text)
        except ValueError:
            pass
    # MedlineDate is free text like "2019 Jan-Feb" or "1998 Winter", so grab a year out of it
    medline = pubdate.find("MedlineDate")
    if medline is not None and medline.text and (m := _YEAR_RE.search(medline.text)):
        return int(m.group(0))
    return None


def _parse_authors(article: ET.Element) -> list[str]:
    authors: list[str] = []
    for author in article.findall(".//AuthorList/Author"):
        last = _text(author.find("LastName"))
        if last:
            fore = _text(author.find("ForeName")) or _text(author.find("Initials"))
            authors.append(f"{last} {fore}".strip() if fore else last)
        elif collective := _text(author.find("CollectiveName")):
            authors.append(collective)
    return authors


def _parse_doi(article: ET.Element) -> str | None:
    for el in article.findall(".//ArticleIdList/ArticleId"):
        if el.get("IdType") == "doi" and el.text:
            return el.text.strip()
    for el in article.findall(".//Article/ELocationID"):
        if el.get("EIdType") == "doi" and el.text:
            return el.text.strip()
    return None


def _parse_article(article: ET.Element) -> Evidence | None:
    pmid = _text(article.find(".//MedlineCitation/PMID"))
    if not pmid:
        return None
    journal = _text(article.find(".//Article/Journal/Title")) or _text(
        article.find(".//Article/Journal/ISOAbbreviation")
    )
    return Evidence(
        pmid=pmid,
        title=_text(article.find(".//Article/ArticleTitle")),
        abstract=_parse_abstract(article),
        journal=journal,
        year=_parse_year(article),
        authors=_parse_authors(article),
        doi=_parse_doi(article),
        score=0.0,  # grade sets this
        reason="",  # grade sets this
    )


# default client + convenience functions

_default_client: PubMedClient | None = None
_default_lock = threading.Lock()


def _get_default_client() -> PubMedClient:
    global _default_client
    if _default_client is None:
        with _default_lock:
            if _default_client is None:
                # The default client is cache-backed and persists across runs.
                # Flush at exit so a run that never calls close() still saves
                # what it fetched.
                import atexit

                cache = RetrievalCache()
                _default_client = PubMedClient(cache=cache)
                atexit.register(cache.flush)
    return _default_client


def search_pubmed(
    query: str,
    *,
    mindate: str | int | None = None,
    maxdate: str | int | None = None,
    article_types: list[str] | None = None,
    retmax: int = 20,
) -> list[str]:
    """esearch, returns PMIDs. Optional date and study-type filters."""
    return _get_default_client().search(
        query,
        mindate=mindate,
        maxdate=maxdate,
        article_types=article_types,
        retmax=retmax,
    )


def fetch_abstracts(pmids: list[str]) -> list[Evidence]:
    """efetch, returns Evidence records in the input PMID order.

    Records with no abstract come back with abstract="", not dropped.
    """
    return _get_default_client().fetch(pmids)
