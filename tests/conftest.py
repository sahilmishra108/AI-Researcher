from __future__ import annotations

import pytest
from fpdf import FPDF
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda

from docupilot.arxiv_client import Paper
from docupilot.schemas import PaperSummary, ReportSection, ResearchReport, SearchPlan


class FakeLLM(FakeListChatModel):
    """Chat model stub: plain calls return canned text, structured calls return canned schema objects."""

    def with_structured_output(self, schema, **kwargs):
        def respond(_prompt):
            if schema is SearchPlan:
                return SearchPlan(queries=["transformer attention", "sequence transduction"])
            if schema is PaperSummary:
                return PaperSummary(arxiv_id="?", problem="P", method="M", key_findings=["F1", "F2"],
                                    limitations="L", relevance="R")
            if schema is ResearchReport:
                return ResearchReport(
                    title="A Review of Attention & Transformers",
                    abstract="We review 100% of $O(n^2)$ attention work [vaswani2017attention].",
                    introduction="Intro citing [vaswani2017attention] and [unknown2020key].",
                    sections=[ReportSection(heading="Methods", body="Para one [vaswani2017attention].\n\nPara two.")],
                    research_gaps=["Long context", "Efficiency_gap"],
                    conclusion="Done.",
                )
            raise AssertionError(schema)

        return RunnableLambda(respond)


@pytest.fixture
def paper() -> Paper:
    return Paper(
        arxiv_id="1706.03762v7",
        title="Attention Is All You Need",
        summary="The dominant sequence transduction models...",
        authors=["Ashish Vaswani", "Noam Shazeer"],
        published="2017-06-12T17:57:34Z",
        categories=["cs.CL"],
        pdf_url="https://arxiv.org/pdf/1706.03762v7",
        abs_url="https://arxiv.org/abs/1706.03762v7",
    )


@pytest.fixture
def pdf_bytes() -> bytes:
    pdf = FPDF()
    for page_text in ("The Transformer uses multi-head self attention.", "BLEU score of 28.4 on WMT 2014."):
        pdf.add_page()
        pdf.set_font("Helvetica", size=12)
        pdf.multi_cell(0, 6, page_text, new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM(responses=["Transformers rely on attention [vaswani2017attention]."])


@pytest.fixture
def fake_embeddings() -> DeterministicFakeEmbedding:
    return DeterministicFakeEmbedding(size=64)
