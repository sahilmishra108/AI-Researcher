"""Structured outputs the LLM is asked to produce."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field, field_validator

# Typographic characters models like to emit, mapped to plain equivalents that every renderer handles.
_TYPOGRAPHY = {
    "‐": "-", "‑": "-", "‒": "-", "−": "-",  # hyphen variants and minus sign
    " ": " ", " ": " ", " ": " ", "​": "",  # non-breaking, thin and zero-width spaces
}
_TYPO_RE = re.compile("|".join(_TYPOGRAPHY))
# A double-escaped newline ("\\n" as two characters), not the start of a LaTeX command such as \nabla.
_LITERAL_NEWLINE = re.compile(r"\\n(?![a-zA-Z])")


def clean_text(value: str) -> str:
    value = value.replace("\\n\\n", "\n\n")  # paragraph break: never the start of a LaTeX command
    value = _LITERAL_NEWLINE.sub("\n", value)
    return _TYPO_RE.sub(lambda m: _TYPOGRAPHY[m.group()], value).strip()


class _Clean(BaseModel):
    @field_validator("*", mode="after")
    @classmethod
    def _clean(cls, value):
        if isinstance(value, str):
            return clean_text(value)
        if isinstance(value, list) and all(isinstance(v, str) for v in value):
            return [clean_text(v) for v in value if v.strip()]
        return value


class SearchPlan(_Clean):
    queries: list[str] = Field(description="2-3 short, distinct arXiv keyword queries (3-6 words each).")


class PaperSummary(_Clean):
    arxiv_id: str = Field(description="The arXiv id of the paper being summarised.")
    problem: str = Field(description="The problem or research question the paper addresses (1-2 sentences).")
    method: str = Field(description="The approach, model or experimental method used (2-3 sentences).")
    key_findings: list[str] = Field(description="3-5 concrete results or contributions, with numbers if given.")
    limitations: str = Field(description="Stated or evident limitations (1-2 sentences).")
    relevance: str = Field(description="Why this paper matters for the user's research topic (1 sentence).")


class ReportSection(_Clean):
    heading: str
    body: str = Field(
        description="2-4 paragraphs separated by blank lines. Cite papers inline as [cite_key]. "
        "Inline math may use $...$."
    )


class ResearchReport(_Clean):
    title: str
    abstract: str = Field(description="A 120-180 word abstract of the literature review.")
    introduction: str = Field(description="Motivation and scope, with [cite_key] citations.")
    sections: list[ReportSection] = Field(description="3-5 thematic sections that compare and synthesise papers.")
    research_gaps: list[str] = Field(description="3-5 open problems or future directions.")
    conclusion: str
