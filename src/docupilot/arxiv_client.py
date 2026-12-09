"""Thin, typed client for the public arXiv Atom API (no key required)."""

from __future__ import annotations

import logging
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass

import requests

logger = logging.getLogger(__name__)

ARXIV_API = "https://export.arxiv.org/api/query"
_NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
_USER_AGENT = "DocuPilot/1.0 (research assistant)"
_MIN_INTERVAL = 3.0
_last_request = 0.0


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
        return f"{surname or 'anon'}{self.year}{first_word}"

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
    timeout: float = 30.0,
    retries: int = 3,
) -> list[Paper]:
    """Search arXiv. ``sort_by`` is ``relevance``, ``submittedDate`` or ``lastUpdatedDate``."""
    query = " ".join(query.split())
    if not query:
        raise ValueError("Search query must not be empty.")
    params = {
        "search_query": build_query(query),
        "start": 0,
        "max_results": max(1, min(max_results, 50)),
        "sortBy": sort_by,
        "sortOrder": "descending",
    }
    global _last_request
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
            logger.warning("arXiv request failed (attempt %d/%d): %s", attempt, retries, exc)
            rate_limited = isinstance(exc, requests.HTTPError) and exc.response is not None \
                and exc.response.status_code in (429, 503)
            if attempt < retries:
                time.sleep(10 * attempt if rate_limited else 2**attempt)
    raise RuntimeError(f"arXiv search failed after {retries} attempts: {last_error}")
