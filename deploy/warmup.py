"""Run at image build time so the first review on a fresh container is fast.

* downloads the local embedding model into DOCUPILOT_DATA_DIR/models
* compiles a sample report once, so Tectonic fetches and caches the LaTeX packages it needs
"""

from docupilot.arxiv_client import Paper
from docupilot.config import get_settings
from docupilot.latex import compile_latex, find_latex_engine, render_latex
from docupilot.llm import LocalEmbeddings
from docupilot.schemas import ReportSection, ResearchReport

settings = get_settings()
LocalEmbeddings(settings.embedding_model, cache_dir=str(settings.data_dir / "models")).embed_query("warm up")
print("embedding model cached")

paper = Paper(arxiv_id="0000.00000", title="Sample", summary="Sample.", authors=["A. Author"],
              published="2024-01-01T00:00:00Z", categories=["cs.CL"], pdf_url="", abs_url="")
report = ResearchReport(
    title="Sample review", abstract="Abstract with $x^2$ math [author2024sample].",
    introduction="Introduction [author2024sample, p. 1].",
    sections=[ReportSection(heading="Methods", body="Body text.")],
    research_gaps=["Gap"], conclusion="Conclusion.",
)
if find_latex_engine():
    pdf = compile_latex(render_latex(report, [paper], "sample"), timeout=600)
    print("LaTeX packages cached" if pdf else "LaTeX warm-up failed; the app will use its built-in PDF writer")
