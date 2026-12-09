"""Structured outputs the LLM is asked to produce."""

from __future__ import annotations

from pydantic import BaseModel, Field


class SearchPlan(BaseModel):
    queries: list[str] = Field(description="2-3 short, distinct arXiv keyword queries (3-6 words each).")


class PaperSummary(BaseModel):
    arxiv_id: str = Field(description="The arXiv id of the paper being summarised.")
    problem: str = Field(description="The problem or research question the paper addresses (1-2 sentences).")
    method: str = Field(description="The approach, model or experimental method used (2-3 sentences).")
    key_findings: list[str] = Field(description="3-5 concrete results or contributions, with numbers if given.")
    limitations: str = Field(description="Stated or evident limitations (1-2 sentences).")
    relevance: str = Field(description="Why this paper matters for the user's research topic (1 sentence).")


class ReportSection(BaseModel):
    heading: str
    body: str = Field(
        description="2-4 paragraphs separated by blank lines. Cite papers inline as [cite_key]. "
        "Inline math may use $...$."
    )


class ResearchReport(BaseModel):
    title: str
    abstract: str = Field(description="A 120-180 word abstract of the literature review.")
    introduction: str = Field(description="Motivation and scope, with [cite_key] citations.")
    sections: list[ReportSection] = Field(description="3-5 thematic sections that compare and synthesise papers.")
    research_gaps: list[str] = Field(description="3-5 open problems or future directions.")
    conclusion: str
