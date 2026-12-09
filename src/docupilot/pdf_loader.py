"""Download arXiv PDFs, extract their text and split it into retrievable chunks."""

from __future__ import annotations

import io
import logging
import re
from pathlib import Path

import requests
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from .arxiv_client import Paper

logger = logging.getLogger(__name__)


def download_pdf(paper: Paper, cache_dir: Path, timeout: float = 45.0) -> bytes:
    """Return PDF bytes for ``paper``, using an on-disk cache."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / (re.sub(r"[^\w.-]", "_", paper.arxiv_id) + ".pdf")
    if path.exists() and path.stat().st_size > 0:
        return path.read_bytes()
    resp = requests.get(paper.pdf_url, timeout=timeout, headers={"User-Agent": "DocuPilot/1.0"})
    resp.raise_for_status()
    if not resp.content.startswith(b"%PDF"):
        raise ValueError(f"{paper.pdf_url} did not return a PDF")
    path.write_bytes(resp.content)
    return resp.content


def extract_pages(pdf_bytes: bytes, max_pages: int | None = None) -> list[str]:
    """Extract text per page, normalising whitespace and de-hyphenating line breaks."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages: list[str] = []
    for i, page in enumerate(reader.pages):
        if max_pages is not None and i >= max_pages:
            break
        try:
            raw = page.extract_text() or ""
        except Exception as exc:  # pypdf can fail on exotic encodings; skip the page.
            logger.warning("Could not extract page %d: %s", i + 1, exc)
            raw = ""
        text = re.sub(r"-\n(\w)", r"\1", raw)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        pages.append(text)
    return pages


def chunk_paper(
    paper: Paper,
    pages: list[str],
    chunk_size: int = 1500,
    chunk_overlap: int = 200,
) -> list[Document]:
    """Split page texts into LangChain documents carrying citation metadata."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    docs: list[Document] = []
    for page_no, text in enumerate(pages, start=1):
        if not text:
            continue
        for chunk in splitter.split_text(text):
            docs.append(
                Document(
                    page_content=chunk,
                    metadata={
                        "arxiv_id": paper.arxiv_id,
                        "title": paper.title,
                        "cite_key": paper.cite_key,
                        "page": page_no,
                        "source": paper.abs_url,
                    },
                )
            )
    if not docs:  # Scanned/empty PDF: fall back to the abstract so the paper is still searchable.
        docs.append(
            Document(
                page_content=paper.summary,
                metadata={
                    "arxiv_id": paper.arxiv_id,
                    "title": paper.title,
                    "cite_key": paper.cite_key,
                    "page": 0,
                    "source": paper.abs_url,
                },
            )
        )
    return docs


def load_uploaded_pdf(name: str, pdf_bytes: bytes, max_pages: int | None = None) -> tuple[Paper, list[str]]:
    """Wrap a user-uploaded PDF as a pseudo-:class:`Paper` so it can be indexed alongside arXiv papers."""
    pages = extract_pages(pdf_bytes, max_pages=max_pages)
    stem = Path(name).stem
    safe_id = re.sub(r"[^\w-]", "_", stem)[:40]
    paper = Paper(
        arxiv_id=f"local-{safe_id}",
        title=stem.replace("_", " "),
        summary=(pages[0][:1500] if pages else ""),
        authors=["Uploaded"],
        published="",
        categories=["local"],
        pdf_url="",
        abs_url=name,
    )
    return paper, pages
