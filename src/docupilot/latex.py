"""Render a :class:`ResearchReport` to LaTeX and compile it to PDF."""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
import tempfile
from datetime import date
from pathlib import Path

from .arxiv_client import Paper
from .schemas import ResearchReport

logger = logging.getLogger(__name__)

_LATEX_SPECIALS = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}
_SPECIAL_RE = re.compile("|".join(re.escape(c) for c in _LATEX_SPECIALS))
_CITE_RE = re.compile(r"\[([^\[\]]{1,160})\]")  # any bracket; it is a citation if it names a known key
_KEY_RE = re.compile(r"[A-Za-z][\w:\-]*")
_CITE_PAGE_RE = re.compile(r"\bp(?:p|age)?\.?\s*(\d+(?:\s*[-–]\s*\d+)?)")
_UNICODE = {"–": "--", "—": "---", "‘": "`", "’": "'", "“": "``", "”": "''"}


def escape_latex(text: str) -> str:
    text = _SPECIAL_RE.sub(lambda m: _LATEX_SPECIALS[m.group()], text)
    for src, dst in _UNICODE.items():
        text = text.replace(src, dst)
    return text


def to_latex(text: str, cite_keys: set[str]) -> str:
    """Escape prose, keep balanced ``$...$`` math, and turn ``[key]`` into ``\\cite{key}``."""
    if text.count("$") % 2 == 0:
        pieces = re.split(r"(\$[^$]+\$)", text)
    else:  # Unbalanced dollars: treat everything as prose.
        pieces = [text]
    out: list[str] = []
    for piece in pieces:
        if len(piece) > 2 and piece.startswith("$") and piece.endswith("$"):
            out.append(piece)
            continue
        placeholders: list[str] = []

        def _cite(m: re.Match, placeholders: list[str] = placeholders) -> str:
            known = list(dict.fromkeys(k for k in _KEY_RE.findall(m.group(1)) if k in cite_keys))
            if not known:
                return m.group(0)
            page = _CITE_PAGE_RE.search(m.group(1))
            if page and len(known) == 1:  # [key, p. 6] -> \cite[p.~6]{key}
                placeholders.append(rf"\cite[p.~{page.group(1).replace(' ', '')}]{{{known[0]}}}")
            else:
                placeholders.append(r"\cite{" + ",".join(known) + "}")
            return f"@@CITE{len(placeholders) - 1}@@"

        piece = escape_latex(_CITE_RE.sub(_cite, piece))
        for i, cite in enumerate(placeholders):
            piece = piece.replace(f"@@CITE{i}@@", cite)
        out.append(piece)
    return "".join(out)


def _paragraphs(text: str, keys: set[str]) -> str:
    return "\n\n".join(to_latex(p.strip(), keys) for p in re.split(r"\n\s*\n", text) if p.strip())


def render_latex(report: ResearchReport, papers: list[Paper], topic: str) -> str:
    keys = {p.cite_key for p in papers}
    body: list[str] = [
        r"\documentclass[11pt]{article}",
        r"\usepackage[margin=1in]{geometry}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage{lmodern}",
        r"\usepackage{amsmath,amssymb}",
        r"\usepackage[hidelinks]{hyperref}",
        r"\usepackage{parskip}",
        rf"\title{{{escape_latex(report.title)}}}",
        rf"\author{{DocuPilot Literature Review\\\small Topic: {escape_latex(topic)}}}",
        rf"\date{{{date.today():%B %d, %Y}}}",
        r"\begin{document}",
        r"\maketitle",
        r"\begin{abstract}",
        _paragraphs(report.abstract, keys),
        r"\end{abstract}",
        r"\section{Introduction}",
        _paragraphs(report.introduction, keys),
    ]
    for section in report.sections:
        body += [rf"\section{{{escape_latex(section.heading)}}}", _paragraphs(section.body, keys)]
    body.append(r"\section{Research Gaps and Future Directions}")
    body.append(r"\begin{itemize}")
    body += [rf"  \item {to_latex(g, keys)}" for g in report.research_gaps]
    body.append(r"\end{itemize}")
    body += [r"\section{Conclusion}", _paragraphs(report.conclusion, keys)]
    body.append(r"\begin{thebibliography}{99}")
    for p in papers:
        authors = ", ".join(p.authors[:6]) + (" et al." if len(p.authors) > 6 else "")
        body.append(
            rf"\bibitem{{{p.cite_key}}} {escape_latex(authors)}. "
            rf"\textit{{{escape_latex(p.title)}}}. "
            rf"arXiv:{escape_latex(p.arxiv_id)}, {p.year}. \url{{{p.abs_url}}}"
        )
    body += [r"\end{thebibliography}", r"\end{document}", ""]
    return "\n".join(body)


def find_latex_engine() -> str | None:
    for engine in ("tectonic", "pdflatex", "xelatex"):
        if shutil.which(engine):
            return engine
    return None


def compile_latex(tex: str, timeout: int = 180) -> bytes | None:
    """Compile LaTeX source to PDF bytes. Returns ``None`` if no engine is installed or compilation fails."""
    engine = find_latex_engine()
    if engine is None:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "report.tex"
        src.write_text(tex, encoding="utf-8")
        if engine == "tectonic":
            cmds = [[engine, "--keep-logs", "report.tex"]]
        else:  # Run twice so citations and references resolve.
            cmds = [[engine, "-interaction=nonstopmode", "-halt-on-error", "report.tex"]] * 2
        try:
            for cmd in cmds:
                subprocess.run(cmd, cwd=tmp, check=True, capture_output=True, timeout=timeout)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            logger.error("LaTeX compilation with %s failed: %s", engine, exc)
            return None
        pdf = Path(tmp) / "report.pdf"
        return pdf.read_bytes() if pdf.exists() else None


def render_fallback_pdf(report: ResearchReport, papers: list[Paper], topic: str) -> bytes:
    """Pure-Python PDF used when no LaTeX engine is available (e.g. on Streamlit Cloud)."""
    from fpdf import FPDF

    plain = {"–": "-", "—": "-", "‘": "'", "’": "'", "“": '"', "”": '"'}

    def clean(text: str) -> str:
        for src, dst in plain.items():
            text = text.replace(src, dst)
        return text.encode("latin-1", "replace").decode("latin-1")

    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.set_margins(20, 18, 20)
    pdf.add_page()

    def line(h: float, text: str, **kw) -> None:
        # Return the cursor to the left margin after each block (fpdf2 defaults to the right edge).
        pdf.multi_cell(0, h, clean(text), new_x="LMARGIN", new_y="NEXT", **kw)

    def heading(text: str, size: int = 14) -> None:
        pdf.ln(3)
        pdf.set_font("Helvetica", "B", size)
        line(7, text)
        pdf.ln(1)

    def para(text: str) -> None:
        pdf.set_font("Helvetica", "", 11)
        for chunk in re.split(r"\n\s*\n", text):
            if chunk.strip():
                line(5.5, chunk.strip())
                pdf.ln(2)

    pdf.set_font("Helvetica", "B", 18)
    line(9, report.title, align="C")
    pdf.set_font("Helvetica", "I", 10)
    line(6, f"DocuPilot literature review - topic: {topic} - {date.today():%B %d, %Y}", align="C")
    heading("Abstract", 12)
    para(report.abstract)
    heading("1. Introduction")
    para(report.introduction)
    for i, section in enumerate(report.sections, start=2):
        heading(f"{i}. {section.heading}")
        para(section.body)
    n = len(report.sections) + 2
    heading(f"{n}. Research Gaps and Future Directions")
    para("\n\n".join(f"- {g}" for g in report.research_gaps))
    heading(f"{n + 1}. Conclusion")
    para(report.conclusion)
    heading("References")
    pdf.set_font("Helvetica", "", 9)
    for p in papers:
        line(5, f"[{p.cite_key}] {', '.join(p.authors[:6])}. {p.title}. arXiv:{p.arxiv_id}, {p.year}. {p.abs_url}")
        pdf.ln(1)
    return bytes(pdf.output())
