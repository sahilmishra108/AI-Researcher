"""Thin, typed client for the public arXiv Atom API (no key required)."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path

import requests

logger = logging.getLogger(__name__)

ARXIV_API = "https://export.arxiv.org/api/query"
_NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
_USER_AGENT = "DocuPilot/1.0 (research assistant)"
_MIN_INTERVAL = 3.0
_BLOCK_SECONDS = 300.0
_last_request = 0.0
_blocked_until = 0.0


@dataclass
class Paper:
    arxiv_id: str
    title: str
    summary: str
    authors: list[str]
    published: str
    categories: list[str]
    pdf_url: str
    abs_url: str

    @property
    def year(self) -> str:
        return self.published[:4] if self.published else "n.d."

    @property
    def cite_key(self) -> str:
        """Stable BibTeX key, e.g. ``vaswani2017attention``."""
        surname = re.sub(r"[^a-z]", "", (self.authors[0].split()[-1] if self.authors else "anon").lower())
        first_word = next(
            (w for w in re.findall(r"[a-z]+", self.title.lower()) if w not in {"a", "an", "the", "on", "of"}),
            "paper",
        )
        year = self.year if self.year.isdigit() else ""  # keys must stay [A-Za-z0-9] for citation parsing
        return f"{surname or 'anon'}{year}{first_word}"

    def to_dict(self) -> dict:
        return asdict(self)


def _text(node: ET.Element | None) -> str:
    return " ".join((node.text or "").split()) if node is not None else ""


def parse_feed(xml_text: str) -> list[Paper]:
    """Parse an arXiv Atom feed into :class:`Paper` objects."""
    root = ET.fromstring(xml_text)
    papers: list[Paper] = []
    for entry in root.findall("atom:entry", _NS):
        abs_url = _text(entry.find("atom:id", _NS))
        if not abs_url:
            continue
        pdf_url = ""
        for link in entry.findall("atom:link", _NS):
            if link.attrib.get("title") == "pdf" or link.attrib.get("type") == "application/pdf":
                pdf_url = link.attrib.get("href", "")
        arxiv_id = abs_url.rsplit("/abs/", 1)[-1]
        if not pdf_url:
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}"
        papers.append(
            Paper(
                arxiv_id=arxiv_id,
                title=_text(entry.find("atom:title", _NS)),
                summary=_text(entry.find("atom:summary", _NS)),
                authors=[_text(a.find("atom:name", _NS)) for a in entry.findall("atom:author", _NS)],
                published=_text(entry.find("atom:published", _NS)),
                categories=[c.attrib.get("term", "") for c in entry.findall("atom:category", _NS)],
                pdf_url=pdf_url.replace("http://", "https://"),
                abs_url=abs_url.replace("http://", "https://"),
            )
        )
    return papers


_STOPWORDS = {"a", "an", "the", "of", "for", "in", "on", "and", "or", "to", "with", "using", "via", "by"}


def build_query(text: str) -> str:
    """Require every keyword (arXiv ORs bare terms by default), e.g. ``all:rag AND all:medical``."""
    terms = [t for t in re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]*", text) if t.lower() not in _STOPWORDS]
    return " AND ".join(f"all:{t}" for t in terms[:8]) or f"all:{text}"


def search_arxiv(
    query: str,
    max_results: int = 5,
    sort_by: str = "relevance",
    timeout: float = 15.0,
    retries: int = 2,
) -> list[Paper]:
    """Search arXiv. ``sort_by`` is ``relevance``, ``submittedDate`` or ``lastUpdatedDate``."""
    global _last_request, _blocked_until
    query = " ".join(query.split())
    if not query:
        raise ValueError("Search query must not be empty.")
    if time.monotonic() < _blocked_until:
        raise RuntimeError("arXiv API is rate-limiting this connection; skipping it for now.")
    params = {
        "search_query": build_query(query),
        "start": 0,
        "max_results": max(1, min(max_results, 50)),
        "sortBy": sort_by,
        "sortOrder": "descending",
    }
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        # arXiv asks API clients to leave ~3 s between requests.
        wait = _MIN_INTERVAL - (time.monotonic() - _last_request)
        if wait > 0:
            time.sleep(wait)
        _last_request = time.monotonic()
        try:
            resp = requests.get(ARXIV_API, params=params, timeout=timeout, headers={"User-Agent": _USER_AGENT})
            resp.raise_for_status()
            papers = parse_feed(resp.text)
            logger.info("arXiv returned %d papers for %r", len(papers), query)
            return papers
        except (requests.RequestException, ET.ParseError) as exc:
            last_error = exc
            logger.info("arXiv request failed (attempt %d/%d): %s", attempt, retries, exc)
            rate_limited = isinstance(exc, requests.HTTPError) and exc.response is not None \
                and exc.response.status_code in (429, 503)
            if rate_limited:
                break  # Waiting out a rate limit takes minutes; let the caller use the fallback index.
            if attempt < retries:
                time.sleep(2**attempt)
    _blocked_until = time.monotonic() + _BLOCK_SECONDS
    logger.warning("arXiv API unavailable (%s); using OpenAlex for the next %d min.",
                   type(last_error).__name__, _BLOCK_SECONDS // 60)
    raise RuntimeError(f"arXiv search failed: {last_error}")


# ---------------------------------------------------------------- OpenAlex fallback

OPENALEX_API = "https://api.openalex.org/works"
_ARXIV_ABS_RE = re.compile(r"arxiv\.org/abs/([^\s?#]+)")


def _openalex_abstract(inverted: dict | None) -> str:
    if not inverted:
        return ""
    words = sorted((pos, word) for word, positions in inverted.items() for pos in positions)
    return " ".join(word for _, word in words)


def parse_openalex(results: list[dict]) -> list[Paper]:
    """Convert OpenAlex works to :class:`Paper`, keeping only works that have an arXiv copy."""
    papers: list[Paper] = []
    for work in results:
        arxiv_id = ""
        for loc in work.get("locations") or []:
            m = _ARXIV_ABS_RE.search(loc.get("landing_page_url") or "")
            if m:
                arxiv_id = m.group(1)
                break
        if not arxiv_id or not work.get("title"):
            continue
        papers.append(
            Paper(
                arxiv_id=arxiv_id,
                title=" ".join(work["title"].split()),
                summary=_openalex_abstract(work.get("abstract_inverted_index")),
                authors=[a["author"]["display_name"] for a in work.get("authorships") or [] if a.get("author")],
                published=work.get("publication_date") or "",
                categories=[],
                pdf_url=f"https://arxiv.org/pdf/{arxiv_id}",
                abs_url=f"https://arxiv.org/abs/{arxiv_id}",
            )
        )
    return papers


def search_openalex(query: str, max_results: int = 5, timeout: float = 20.0) -> list[Paper]:
    """Search the OpenAlex index (no key needed) for arXiv papers."""
    resp = requests.get(
        OPENALEX_API,
        params={
            "search": query,
            "filter": "has_abstract:true",
            "per_page": 50,
            "select": "title,publication_date,authorships,locations,abstract_inverted_index",
        },
        timeout=timeout,
        headers={"User-Agent": _USER_AGENT},
    )
    resp.raise_for_status()
    papers = parse_openalex(resp.json().get("results", []))[:max_results]
    logger.info("OpenAlex returned %d arXiv papers for %r", len(papers), query)
    return papers


# ---------------------------------------------------------------- combined search with cache


def search_papers(query: str, max_results: int = 5, cache_dir: Path | None = None) -> list[Paper]:
    """Search arXiv, falling back to OpenAlex if arXiv is rate-limited or down. Results are cached on disk."""
    query = " ".join(query.split())
    cache_file = None
    if cache_dir is not None:
        digest = hashlib.sha1(f"{query.lower()}|{max_results}".encode()).hexdigest()[:16]
        cache_file = cache_dir / f"{digest}.json"
        if cache_file.exists():
            return [Paper(**p) for p in json.loads(cache_file.read_text(encoding="utf-8"))]
    try:
        # One quick attempt: when arXiv is struggling, OpenAlex answers faster than retries would.
        papers = search_arxiv(query, max_results=max_results, timeout=10.0, retries=1)
    except RuntimeError as exc:
        logger.info("%s Falling back to OpenAlex.", exc)
        papers = search_openalex(query, max_results=max_results)
    if cache_file is not None and papers:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps([p.to_dict() for p in papers]), encoding="utf-8")
    return papers
