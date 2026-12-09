"""Retrieval-augmented generation over the papers collected for a research session."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore

from .arxiv_client import Paper

logger = logging.getLogger(__name__)

QA_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are DocuPilot, a careful research assistant. Answer ONLY from the numbered context "
            "excerpts. Cite every claim with the bracketed source key, e.g. [vaswani2017attention]. "
            "If the context does not contain the answer, say so plainly instead of guessing.",
        ),
        ("human", "Context excerpts:\n{context}\n\nQuestion: {question}"),
    ]
)


def format_context(docs: list[Document]) -> str:
    return "\n\n".join(
        f"[{d.metadata.get('cite_key', '?')}] (p. {d.metadata.get('page', '?')}) {d.page_content}" for d in docs
    )


@dataclass
class Answer:
    text: str
    sources: list[Document] = field(default_factory=list)


class KnowledgeBase:
    """An embedding index of paper chunks plus the paper metadata they came from."""

    def __init__(self, embeddings: Embeddings):
        self.store = InMemoryVectorStore(embeddings)
        self.papers: dict[str, Paper] = {}
        self.chunk_count = 0

    def add(self, paper: Paper, chunks: list[Document], batch_size: int = 64) -> None:
        for i in range(0, len(chunks), batch_size):
            self.store.add_documents(chunks[i : i + batch_size])
        self.papers[paper.arxiv_id] = paper
        self.chunk_count += len(chunks)
        logger.info("Indexed %d chunks from %s", len(chunks), paper.arxiv_id)

    def retrieve(self, query: str, k: int = 6, arxiv_id: str | None = None) -> list[Document]:
        if not self.chunk_count:
            return []
        flt = (lambda d: d.metadata.get("arxiv_id") == arxiv_id) if arxiv_id else None
        return self.store.similarity_search(query, k=k, filter=flt)

    def ask(self, llm: BaseChatModel, question: str, k: int = 6) -> Answer:
        docs = self.retrieve(question, k=k)
        if not docs:
            return Answer("The knowledge base is empty. Run a research session or upload a PDF first.")
        msg = (QA_PROMPT | llm).invoke({"context": format_context(docs), "question": question})
        return Answer(text=_content_text(msg.content), sources=docs)


def _content_text(content) -> str:
    """Chat models may return a list of content parts; flatten to plain text."""
    if isinstance(content, str):
        return content
    parts = []
    for part in content:
        if isinstance(part, str):
            parts.append(part)
        elif isinstance(part, dict) and part.get("type") == "text":
            parts.append(part.get("text", ""))
    return "".join(parts)
