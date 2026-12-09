"""Retrieval-augmented generation over the papers collected for a research session.

Retrieval is hybrid: BM25 keyword scoring catches exact terms (numbers, dataset and method names) and
dense embeddings catch paraphrases; the two rankings are merged with reciprocal-rank fusion.
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.vectorstores import InMemoryVectorStore

from .arxiv_client import Paper
from .llm import message_text
from .schemas import clean_text

logger = logging.getLogger(__name__)

QA_SYSTEM = """You are DocuPilot, a research assistant that answers questions about a fixed set of \
academic papers, using numbered excerpts retrieved from their full text.

Rules:
1. Base your answer on the excerpts. Cite each claim taken from them right after it, in exactly this \
format: [cite_key, p. N], for example [hu2023llm, p. 6]. Use only cite keys that appear in the excerpts.
2. Be precise: report numbers, datasets, model names and settings exactly as the excerpts state them.
3. If the excerpts answer only part of the question, answer that part and state what is not covered.
4. If the question is general (for example, a definition) or the excerpts do not address it, say so in \
one sentence, then give a brief, accurate explanation under the heading "General background (not from \
the papers)", without citations, and relate it to the papers where you can.
5. Write concise paragraphs or bullet lists. Use a Markdown table only to compare several items. \
Do not add a preamble."""

CONDENSE_PROMPT = """Rewrite the user's latest question as one standalone search query, resolving \
references such as "it", "they" or "the second paper" using the conversation. Reply with the query only.

Conversation:
{history}

Latest question: {question}"""

_STOPWORDS = set(
    "a an and are as at be by can do does for from has have how in is it its of on or that the their "
    "there these this to was were what when which who why will with about into than then they them".split()
)
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


def format_context(docs: list[Document]) -> str:
    return "\n\n".join(
        f"[{i}] [{d.metadata.get('cite_key', '?')}, p. {d.metadata.get('page', '?')}] {d.page_content}"
        for i, d in enumerate(docs, start=1)
    )


_LENTICULAR_RE = re.compile(r"【([^】]{1,160})】")
_PAGE_RE = re.compile(r"\s*\(?\bp(?:age|p)?\.?\s*(\d+)\)?")


def normalize_citations(text: str) -> str:
    """Rewrite model-specific citation styles (e.g. 【key†p.6】, [key (p. 6)]) as [key, p. 6]."""

    def clean(inner: str) -> str:
        inner = inner.replace("†", ", ")
        inner = _PAGE_RE.sub(lambda m: f", p. {m.group(1)}", inner)
        inner = re.sub(r"\s*,\s*(,\s*)+", ", ", inner)
        return re.sub(r"\s+", " ", inner).strip(" ,")

    text = _LENTICULAR_RE.sub(lambda m: f"[{clean(m.group(1))}]", text)
    return re.sub(r"\[([A-Za-z][\w:\-]*\d{4}[\w:\-]*)\s*\(p\.?\s*(\d+)\)\]", r"[\1, p. \2]", text)


@dataclass
class Answer:
    text: str
    sources: list[Document] = field(default_factory=list)
    query: str = ""

    @property
    def grounded(self) -> bool:
        return bool(self.sources)


class KnowledgeBase:
    """Paper chunks indexed for hybrid (BM25 + dense) retrieval, plus the papers they came from.

    With ``embeddings=None`` retrieval is keyword-only (BM25), for hosts too small to run an embedding model.
    """

    def __init__(self, embeddings: Embeddings | None, rrf_k: int = 60):
        self.store = InMemoryVectorStore(embeddings) if embeddings is not None else None
        self.papers: dict[str, Paper] = {}
        self.docs: list[Document] = []
        self._tokens: list[Counter] = []
        self._lengths: list[int] = []
        self._df: Counter = Counter()
        self.rrf_k = rrf_k

    @property
    def chunk_count(self) -> int:
        return len(self.docs)

    def add(self, paper: Paper, chunks: list[Document], batch_size: int = 64) -> None:
        start = len(self.docs)
        ids = [str(start + i) for i in range(len(chunks))]
        if self.store is not None:
            for i in range(0, len(chunks), batch_size):
                self.store.add_documents(chunks[i : i + batch_size], ids=ids[i : i + batch_size])
        for doc in chunks:
            counts = Counter(tokenize(doc.page_content))
            self._tokens.append(counts)
            self._lengths.append(sum(counts.values()))
            self._df.update(counts.keys())
        self.docs.extend(chunks)
        self.papers[paper.arxiv_id] = paper
        logger.info("Indexed %d chunks from %s", len(chunks), paper.arxiv_id)

    # ---- retrieval -----------------------------------------------------------------------

    def _bm25(self, query: str, candidates: list[int], k1: float = 1.5, b: float = 0.75) -> list[int]:
        terms = set(tokenize(query))
        if not terms or not candidates:
            return []
        n, avg = len(self.docs), (sum(self._lengths) / len(self._lengths)) or 1.0
        scored = []
        for i in candidates:
            tf, length, score = self._tokens[i], self._lengths[i], 0.0
            for t in terms:
                if tf[t]:
                    idf = math.log(1 + (n - self._df[t] + 0.5) / (self._df[t] + 0.5))
                    score += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * length / avg))
            if score > 0:
                scored.append((score, i))
        return [i for _, i in sorted(scored, reverse=True)]

    def retrieve(self, query: str, k: int = 8, arxiv_id: str | None = None) -> list[Document]:
        if not self.docs:
            return []
        candidates = [i for i, d in enumerate(self.docs) if not arxiv_id or d.metadata.get("arxiv_id") == arxiv_id]
        if not candidates:
            return []
        # A review holds a few hundred passages, so rank every candidate both ways; a passage that ranks
        # well on keywords and only moderately on meaning still beats one that ranks well on neither.
        flt = (lambda d: d.metadata.get("arxiv_id") == arxiv_id) if arxiv_id else None
        dense = [] if self.store is None else [
            int(d.id) for d in self.store.similarity_search(query, k=len(candidates), filter=flt) if d.id is not None
        ]
        sparse = self._bm25(query, candidates)
        if not dense and not sparse:  # keyword-only and no word in common: fall back to document order
            sparse = candidates
        fused: dict[int, float] = {}
        for ranking in (dense, sparse):
            for rank, i in enumerate(ranking):
                fused[i] = fused.get(i, 0.0) + 1.0 / (self.rrf_k + rank + 1)
        best = sorted(fused, key=fused.get, reverse=True)[:k]
        return [self.docs[i] for i in best]

    # ---- question answering --------------------------------------------------------------

    def _standalone_query(self, llm: BaseChatModel, question: str, history: list[dict]) -> str:
        if not history:
            return question
        convo = "\n".join(f"{m['role']}: {m['text'][:600]}" for m in history[-6:])
        try:
            reply = llm.invoke([HumanMessage(CONDENSE_PROMPT.format(history=convo, question=question))])
            query = clean_text(message_text(reply.content)).strip().strip('"')
            return query if 3 <= len(query) <= 400 else question
        except Exception as exc:  # fall back to the raw question rather than failing the answer
            logger.info("Query rewriting failed: %s", exc)
            last_user = next((m["text"] for m in reversed(history) if m["role"] == "user"), "")
            return f"{last_user} {question}".strip()

    def ask(self, llm: BaseChatModel, question: str, history: list[dict] | None = None, k: int = 8) -> Answer:
        """Answer with citations. ``history`` is a list of ``{"role": "user"|"assistant", "text": ...}``."""
        history = [m for m in (history or []) if m.get("role") in ("user", "assistant") and m.get("text")]
        if not self.docs:
            return Answer("The knowledge base is empty. Run a review or upload a PDF first.")
        query = self._standalone_query(llm, question, history)
        docs = self.retrieve(query, k=k)
        catalogue = "\n".join(f"[{p.cite_key}] {p.title} ({p.year})" for p in self.papers.values())

        messages: list[BaseMessage] = [SystemMessage(QA_SYSTEM + f"\n\nPapers in this review:\n{catalogue}")]
        for m in history[-6:]:
            cls = HumanMessage if m["role"] == "user" else AIMessage
            messages.append(cls(m["text"][:2000]))
        messages.append(HumanMessage(f"Excerpts:\n{format_context(docs)}\n\nQuestion: {question}"))

        text = normalize_citations(clean_text(message_text(llm.invoke(messages).content))).strip()
        return Answer(text=text, sources=cited_sources(text, docs), query=query)


def cited_sources(text: str, docs: list[Document]) -> list[Document]:
    """The retrieved passages the answer actually cites.

    For each cited paper, keep the passages on the cited pages; if none of its cited pages were among the
    retrieved passages (or it was cited without a page), keep all of its retrieved passages.
    """
    cited_pages: dict[str, set[int]] = {}
    for m in re.finditer(r"([A-Za-z][\w:\-]*\d{4}[\w:\-]*),\s*pp?\.\s*(\d+)(?:\s*[-–]\s*(\d+))?", text):
        start = int(m.group(2))
        end = int(m.group(3)) if m.group(3) and int(m.group(3)) >= start else start
        cited_pages.setdefault(m.group(1), set()).update(range(start, min(end, start + 20) + 1))
    out: list[Document] = []
    for key in dict.fromkeys(d.metadata.get("cite_key") for d in docs):
        if not key or not re.search(rf"(?<![\w-]){re.escape(key)}(?![\w-])", text):
            continue
        mine = [d for d in docs if d.metadata.get("cite_key") == key]
        on_page = [d for d in mine if d.metadata.get("page") in cited_pages.get(key, set())]
        out.extend(on_page or mine)
    return out
