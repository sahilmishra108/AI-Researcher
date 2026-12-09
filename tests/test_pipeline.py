from docupilot.config import Settings
from docupilot.latex import render_fallback_pdf, render_latex, to_latex
from docupilot.pdf_loader import chunk_paper, extract_pages
from docupilot.pipeline import ResearchPipeline
from docupilot.rag import KnowledgeBase


def test_extract_and_chunk(paper, pdf_bytes):
    pages = extract_pages(pdf_bytes)
    assert len(pages) == 2 and "self attention" in pages[0]
    docs = chunk_paper(paper, pages, chunk_size=200, chunk_overlap=20)
    assert {d.metadata["page"] for d in docs} == {1, 2}
    assert all(d.metadata["cite_key"] == "vaswani2017attention" for d in docs)


def test_chunk_falls_back_to_abstract(paper):
    [doc] = chunk_paper(paper, ["", ""])
    assert doc.page_content == paper.summary


def test_knowledge_base_ask(paper, pdf_bytes, fake_llm, fake_embeddings):
    kb = KnowledgeBase(fake_embeddings)
    assert "empty" in kb.ask(fake_llm, "anything").text
    kb.add(paper, chunk_paper(paper, extract_pages(pdf_bytes)))
    answer = kb.ask(fake_llm, "What does the Transformer use?", k=2)
    assert "[vaswani2017attention]" in answer.text
    assert len(answer.sources) == 2


def test_to_latex_escapes_and_cites():
    out = to_latex("100% of $O(n^2)$ uses A_B [k1, nope] and [k2]", {"k1", "k2"})
    assert r"100\%" in out and "$O(n^2)$" in out and r"A\_B" in out
    assert r"\cite{k1}" in out and r"\cite{k2}" in out


def test_to_latex_unbalanced_dollar():
    assert to_latex("costs $5", set()) == r"costs \$5"


def test_full_pipeline(tmp_path, paper, pdf_bytes, fake_llm, fake_embeddings):
    settings = Settings(google_api_key="x", data_dir=tmp_path)
    calls = []

    def search(query, n):
        calls.append(query)
        return [paper]

    pipeline = ResearchPipeline(fake_llm, fake_embeddings, settings, search_fn=search,
                                pdf_fetcher=lambda p: pdf_bytes)
    steps = []
    state = {}
    for step, update in pipeline.stream("transformers", max_papers=3):
        steps.append(step)
        state.update(update)

    assert steps == ["plan_queries", "search", "ingest", "summarize", "synthesize", "render"]
    assert calls == ["transformers", "transformer attention", "sequence transduction"]
    assert len(state["papers"]) == 1  # de-duplicated across queries
    assert state["summaries"][0].arxiv_id == paper.arxiv_id
    tex = state["latex"]
    assert r"\cite{vaswani2017attention}" in tex
    assert r"\bibitem{vaswani2017attention}" in tex
    assert "[unknown2020key]" in tex  # unknown keys are left as text, never a broken \cite
    assert r"Attention \& Transformers" in tex
    assert state["pdf"].startswith(b"%PDF")


def test_fallback_pdf(paper, fake_llm):
    from docupilot.schemas import ResearchReport

    report = fake_llm.with_structured_output(ResearchReport).invoke("")
    assert render_fallback_pdf(report, [paper], "t — x").startswith(b"%PDF")
    assert r"\begin{document}" in render_latex(report, [paper], "t")
