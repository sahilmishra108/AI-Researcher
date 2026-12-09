"""The DocuPilot research workflow, expressed as a LangGraph state machine.

    plan_queries -> search -> ingest -> summarize -> synthesize -> render

Each step is a node; progress is streamed to the caller so a UI can show live status.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from typing import Any, TypedDict

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from .arxiv_client import Paper, search_papers
from .config import Settings, get_settings
from .latex import compile_latex, render_fallback_pdf, render_latex
from .llm import structured
from .pdf_loader import chunk_paper, download_pdf, extract_pages
from .rag import KnowledgeBase, format_context
from .schemas import PaperSummary, ResearchReport, SearchPlan

logger = logging.getLogger(__name__)

SearchFn = Callable[[str, int], list[Paper]]


def raise_if_fatal(exc: Exception) -> None:
    """Re-raise auth/billing errors with a readable message: retrying or degrading can't fix those."""
    status = getattr(exc, "status_code", None)
    hints = {
        401: "The API key is invalid or expired.",
        402: "The provider account has no credits left (Hugging Face free accounts get a small monthly "
             "allowance). Add credits, or switch provider in the sidebar / DOCUPILOT_PROVIDER.",
        403: "The key lacks permission. For Hugging Face, enable 'Make calls to Inference Providers'.",
        404: "This provider doesn't serve that model (providers retire models often). Pick another "
             "model in the sidebar or set the provider's DOCUPILOT_*_CHAT_MODEL.",
        413: "The request is larger than the provider's per-minute token limit. Review fewer papers, "
             "or pick a model with higher limits.",
        429: "The provider's rate limit or daily quota is used up. Wait a minute and retry, review fewer "
             "papers, or pick another model or provider.",
    }
    if status not in hints:
        return
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        body = body.get("error", body)
    if isinstance(body, dict):  # OpenAI-style {"error": {"message": ...}}
        body = body.get("message", body)
    detail = body or exc
    hint = hints[status]
    raise RuntimeError(f"Model provider error {status}: {str(detail).rstrip('.')}. {hint}") from exc


class ResearchState(TypedDict, total=False):
    topic: str
    max_papers: int
    queries: list[str]
    papers: list[Paper]
    summaries: list[PaperSummary]
    report: ResearchReport
    latex: str
    pdf: bytes
    pdf_engine: str
    warnings: list[str]


class ResearchPipeline:
    def __init__(
        self,
        llm: BaseChatModel,
        embeddings: Embeddings,
        settings: Settings | None = None,
        search_fn: SearchFn | None = None,
        pdf_fetcher: Callable[[Paper], bytes] | None = None,
    ):
        self.llm = llm
        self.settings = settings or get_settings()
        self.kb = KnowledgeBase(embeddings)
        self.search_fn = search_fn or (
            lambda q, n: search_papers(q, max_results=n, cache_dir=self.settings.data_dir / "search_cache")
        )
        self.pdf_fetcher = pdf_fetcher or (lambda p: download_pdf(p, self.settings.pdf_cache_dir))
        self.graph = self._build_graph()

    # ---- nodes -------------------------------------------------------------------------------

    def plan_queries(self, state: ResearchState) -> dict:
        topic = state["topic"]
        try:
            plan = structured(self.llm, SearchPlan).invoke(
                "You plan literature searches on arXiv. Propose 2-3 short, distinct keyword queries that "
                f"together cover the main angles of this research topic: {topic!r}"
            )
            queries = [q for q in plan.queries if q.strip()][:3]
        except Exception as exc:
            raise_if_fatal(exc)
            logger.warning("Query planning failed, using topic as query: %s", exc)
            queries = []
        return {"queries": [topic, *[q for q in queries if q.lower() != topic.lower()]]}

    def search(self, state: ResearchState) -> dict:
        limit = state.get("max_papers", 5)
        seen: dict[str, Paper] = {}
        warnings = list(state.get("warnings", []))
        results: list[list[Paper]] = []
        for query in state["queries"]:
            try:
                results.append(self.search_fn(query, limit))
            except Exception as exc:
                warnings.append(f"Search for {query!r} failed: {exc}")
        # Interleave results so every query contributes, then de-duplicate.
        for rank in range(limit):
            for batch in results:
                if rank < len(batch) and batch[rank].arxiv_id not in seen:
                    seen[batch[rank].arxiv_id] = batch[rank]
        papers = list(seen.values())[:limit]
        if not papers:
            raise RuntimeError(f"No arXiv papers found for {state['topic']!r}. Try a broader topic.")
        return {"papers": papers, "warnings": warnings}

    def ingest(self, state: ResearchState) -> dict:
        warnings = list(state.get("warnings", []))
        for paper in state["papers"]:
            try:
                pages = extract_pages(self.pdf_fetcher(paper), max_pages=self.settings.max_pages_per_paper)
            except Exception as exc:
                warnings.append(f"Could not read full text of {paper.arxiv_id}; using abstract only ({exc}).")
                pages = []
            chunks = chunk_paper(paper, pages, self.settings.chunk_size, self.settings.chunk_overlap)
            self.kb.add(paper, chunks)
        return {"warnings": warnings}

    def summarize(self, state: ResearchState) -> dict:
        summarizer = structured(self.llm, PaperSummary)
        summaries: list[PaperSummary] = []
        warnings = list(state.get("warnings", []))
        for paper in state["papers"]:
            evidence = self.kb.retrieve(
                f"{state['topic']} method results contributions limitations", k=6, arxiv_id=paper.arxiv_id
            )
            prompt = (
                f"Research topic: {state['topic']}\n\n"
                f"Paper: {paper.title} ({paper.arxiv_id}, {paper.year})\n"
                f"Abstract: {paper.summary}\n\n"
                f"Excerpts from the full text:\n{format_context(evidence)}\n\n"
                "Summarise this paper faithfully. Use only the information above."
            )
            try:
                summary = summarizer.invoke(prompt)
            except Exception as exc:
                raise_if_fatal(exc)
                warnings.append(f"Could not summarise {paper.arxiv_id}; using its abstract ({exc}).")
                summary = PaperSummary(arxiv_id=paper.arxiv_id, problem=paper.summary[:400], method="See abstract.",
                                       key_findings=[], limitations="Not assessed.", relevance="")
            summary.arxiv_id = paper.arxiv_id
            summaries.append(summary)
        return {"summaries": summaries, "warnings": warnings}

    def synthesize(self, state: ResearchState) -> dict:
        papers = {p.arxiv_id: p for p in state["papers"]}
        digest = "\n\n".join(
            f"[{papers[s.arxiv_id].cite_key}] {papers[s.arxiv_id].title} ({papers[s.arxiv_id].year})\n"
            f"Problem: {s.problem}\nMethod: {s.method}\n"
            f"Findings: {'; '.join(s.key_findings)}\nLimitations: {s.limitations}"
            for s in state["summaries"]
        )
        evidence = format_context(self.kb.retrieve(state["topic"], k=8))
        keys = ", ".join(p.cite_key for p in state["papers"])
        try:
            report = self._write_report(state, digest, evidence, keys)
        except Exception as exc:
            raise_if_fatal(exc)
            raise
        return {"report": report}

    def _write_report(self, state: ResearchState, digest: str, evidence: str, keys: str) -> ResearchReport:
        return structured(self.llm, ResearchReport).invoke(
            "You are writing an academic literature review.\n"
            f"Topic: {state['topic']}\n\nPaper summaries:\n{digest}\n\n"
            f"Supporting excerpts:\n{evidence}\n\n"
            "Write a structured review that compares and synthesises the papers rather than listing them. "
            f"Cite with these keys only, in square brackets: {keys}. Do not invent papers, numbers or results."
        )

    def render(self, state: ResearchState) -> dict:
        tex = render_latex(state["report"], state["papers"], state["topic"])
        pdf = compile_latex(tex)
        engine = "latex"
        if pdf is None:
            pdf = render_fallback_pdf(state["report"], state["papers"], state["topic"])
            engine = "fallback"
        return {"latex": tex, "pdf": pdf, "pdf_engine": engine}

    # ---- graph -------------------------------------------------------------------------------

    def _build_graph(self):
        g = StateGraph(ResearchState)
        steps = ["plan_queries", "search", "ingest", "summarize", "synthesize", "render"]
        for name in steps:
            g.add_node(name, getattr(self, name))
        g.add_edge(START, steps[0])
        for a, b in zip(steps, steps[1:], strict=False):
            g.add_edge(a, b)
        g.add_edge(steps[-1], END)
        return g.compile()

    def stream(self, topic: str, max_papers: int = 5) -> Iterator[tuple[str, dict[str, Any]]]:
        """Yield ``(node_name, state_update)`` as each step finishes."""
        inputs: ResearchState = {"topic": topic.strip(), "max_papers": max_papers, "warnings": []}
        for update in self.graph.stream(inputs, stream_mode="updates"):
            yield from update.items()

    def run(self, topic: str, max_papers: int = 5) -> ResearchState:
        state: ResearchState = {"topic": topic.strip(), "max_papers": max_papers}
        for _, update in self.stream(topic, max_papers):
            state.update(update)
        return state


STEP_LABELS = {
    "plan_queries": "Planning search queries",
    "search": "Searching arXiv",
    "ingest": "Downloading, parsing and embedding PDFs",
    "summarize": "Summarising each paper",
    "synthesize": "Writing the literature review",
    "render": "Typesetting the LaTeX report",
}
