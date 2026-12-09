"""DocuPilot Streamlit app.  Run with:  streamlit run app.py"""

from __future__ import annotations

import dataclasses
import re

import streamlit as st

from docupilot import __version__
from docupilot.config import PROVIDERS, get_settings
from docupilot.latex import find_latex_engine
from docupilot.pdf_loader import chunk_paper, load_uploaded_pdf
from docupilot.pipeline import STEP_LABELS, ResearchPipeline

st.set_page_config(page_title="DocuPilot - AI Research Assistant", page_icon="📚", layout="wide")

# provider -> (label, model settings field, suggested models, key settings field, key label, where to get a key)
PROVIDER_UI = {
    "groq": (
        "⚡ Groq (free, open models)", "groq_chat_model",
        ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"],
        "groq_api_key", "Groq API key", "Free at console.groq.com/keys",
    ),
    "huggingface": (
        "🤗 Hugging Face (open models)", "hf_chat_model",
        ["meta-llama/Llama-3.3-70B-Instruct", "Qwen/Qwen2.5-72B-Instruct", "google/gemma-3-27b-it",
         "meta-llama/Llama-3.1-8B-Instruct"],
        "hf_token", "Hugging Face token", "From huggingface.co/settings/tokens",
    ),
    "gemini": (
        "Google Gemini", "gemini_chat_model", ["gemini-2.5-flash", "gemini-2.5-pro"],
        "google_api_key", "Gemini API key", "Free at aistudio.google.com/apikey",
    ),
}

EXAMPLES = [
    "Retrieval-augmented generation for question answering",
    "Diffusion models for medical image segmentation",
    "Graph neural networks for drug discovery",
    "Efficient fine-tuning of large language models",
]

# ---------------------------------------------------------------- sidebar


def sidebar():
    settings = get_settings()
    with st.sidebar:
        st.title("📚 DocuPilot")
        st.caption(f"AI research assistant · v{__version__}")
        provider = st.radio(
            "Model provider",
            PROVIDERS,
            index=PROVIDERS.index(settings.provider),
            format_func=lambda p: PROVIDER_UI[p][0],
        )
        _, model_field, models, key_field, key_label, key_help = PROVIDER_UI[provider]
        current = getattr(settings, model_field)
        options = models if current in models else [current, *models]
        model = st.selectbox("Model", options, index=options.index(current), accept_new_options=True)
        settings = dataclasses.replace(settings, provider=provider, **{model_field: model})
        if settings.api_key:
            st.success(f"{key_label} loaded from .env")
        else:
            key = st.text_input(key_label, type="password", help=key_help + ". Used only for this browser session.")
            settings = dataclasses.replace(settings, **{key_field: key.strip()})
        max_papers = st.slider("Papers to review", 2, 10, 4 if provider == "groq" else 5)
        engine = find_latex_engine()
        st.caption(f"LaTeX engine: **{engine or 'none (built-in PDF fallback)'}**")
        local = " (runs locally)" if provider != "gemini" else ""
        st.caption(f"Embeddings: `{settings.embedding_model}`{local}")
        if st.button("Reset session", use_container_width=True):
            for k in ("pipeline", "pipeline_key", "state", "chat", "uploaded"):
                st.session_state.pop(k, None)
            st.rerun()
    return settings, max_papers


def get_pipeline(settings) -> ResearchPipeline:
    from docupilot.llm import make_chat_model, make_embeddings

    key = (settings.provider, settings.chat_model)
    if st.session_state.get("pipeline_key") != key or "pipeline" not in st.session_state:
        st.session_state.pipeline = ResearchPipeline(make_chat_model(settings), make_embeddings(settings), settings)
        st.session_state.pipeline_key = key
    return st.session_state.pipeline


# ---------------------------------------------------------------- tabs


def research_tab(settings, max_papers):
    st.subheader("Turn a research topic into a cited literature review")
    cols = st.columns(len(EXAMPLES))
    for col, ex in zip(cols, EXAMPLES, strict=True):
        if col.button(ex, use_container_width=True):
            st.session_state.topic = ex
    topic = st.text_input("Research topic", key="topic", placeholder=EXAMPLES[0]).strip()
    run = st.button("🚀 Run research", type="primary", disabled=not topic)
    if not run:
        if "state" in st.session_state:
            st.success(f"Last run: **{st.session_state.state['topic']}**. See the other tabs.")
        else:
            st.info("Enter a topic or pick an example. DocuPilot will search arXiv, read the PDFs, build a RAG "
                    "index, summarise every paper and write a LaTeX report with citations.")
        return
    if not settings.api_key:
        st.warning("Add your API token in the sidebar to start.")
        return

    st.session_state.pop("pipeline", None)  # fresh knowledge base per research run
    st.session_state.chat = []
    pipeline = get_pipeline(settings)
    state: dict = {"topic": topic}
    with st.status(f"Researching **{topic}**", expanded=True) as status:
        try:
            for step, update in pipeline.stream(topic, max_papers):
                state.update(update)
                st.write(f"✅ {STEP_LABELS.get(step, step)}")
                if step == "plan_queries":
                    st.caption("Queries: " + " · ".join(update["queries"]))
                if step == "ingest":
                    st.caption(f"{pipeline.kb.chunk_count} chunks indexed from {len(pipeline.kb.papers)} papers")
            status.update(label="Research complete", state="complete", expanded=False)
        except Exception as exc:
            status.update(label="Research failed", state="error")
            st.error(f"{type(exc).__name__}: {exc}")
            return
    st.session_state.state = state
    for w in state.get("warnings", []):
        st.warning(w)
    st.success("Done! Open the **Report**, **Papers** and **Ask** tabs.")


def papers_tab():
    state = st.session_state.get("state")
    if not state:
        st.info("Run a research session first.")
        return
    summaries = {s.arxiv_id: s for s in state.get("summaries", [])}
    for p in state["papers"]:
        with st.expander(f"**{p.title}** · {p.year}", expanded=False):
            st.caption(f"{', '.join(p.authors[:5])}{' et al.' if len(p.authors) > 5 else ''} · "
                       f"[arXiv:{p.arxiv_id}]({p.abs_url}) · cite key `{p.cite_key}`")
            s = summaries.get(p.arxiv_id)
            if s:
                st.markdown(f"**Problem.** {s.problem}\n\n**Method.** {s.method}")
                st.markdown("**Key findings**\n" + "\n".join(f"- {f}" for f in s.key_findings))
                st.markdown(f"**Limitations.** {s.limitations}\n\n**Relevance.** {s.relevance}")
            else:
                st.write(p.summary)


def report_tab():
    state = st.session_state.get("state")
    if not state or "report" not in state:
        st.info("Run a research session first.")
        return
    report = state["report"]
    slug = re.sub(r"[^a-z0-9]+", "-", state["topic"].lower()).strip("-")[:50] or "report"
    c1, c2 = st.columns(2)
    c1.download_button("⬇️ Download PDF", state["pdf"], f"{slug}.pdf", "application/pdf", use_container_width=True)
    c2.download_button("⬇️ Download LaTeX (.tex)", state["latex"], f"{slug}.tex", "text/x-tex",
                       use_container_width=True)
    if state.get("pdf_engine") == "fallback":
        st.caption("PDF made with the built-in renderer. Install Tectonic for typeset LaTeX, "
                   "or upload the .tex file to Overleaf.")
    st.header(report.title)
    st.markdown(f"**Abstract.** {report.abstract}")
    st.markdown(f"### Introduction\n{report.introduction}")
    for section in report.sections:
        st.markdown(f"### {section.heading}\n{section.body}")
    st.markdown("### Research gaps\n" + "\n".join(f"- {g}" for g in report.research_gaps))
    st.markdown(f"### Conclusion\n{report.conclusion}")
    with st.expander("LaTeX source"):
        st.code(state["latex"], language="latex")


def ask_tab(settings):
    st.subheader("Ask questions grounded in the papers")
    uploads = st.file_uploader("Add your own PDFs to the knowledge base", type="pdf", accept_multiple_files=True)
    if uploads and settings.api_key:
        pipeline = get_pipeline(settings)
        added = st.session_state.setdefault("uploaded", set())
        for f in uploads:
            if f.name in added:
                continue
            with st.spinner(f"Indexing {f.name}..."):
                paper, pages = load_uploaded_pdf(f.name, f.getvalue(), settings.max_pages_per_paper)
                pipeline.kb.add(paper, chunk_paper(paper, pages, settings.chunk_size, settings.chunk_overlap))
            added.add(f.name)
            st.toast(f"Indexed {f.name}")

    pipeline = st.session_state.get("pipeline")
    if not pipeline or not pipeline.kb.chunk_count:
        st.info("Run a research session or upload a PDF to start asking questions.")
        return
    st.caption(f"Knowledge base: {len(pipeline.kb.papers)} documents · {pipeline.kb.chunk_count} chunks")
    chat = st.session_state.setdefault("chat", [])
    for msg in chat:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
    if question := st.chat_input("e.g. Which method performs best and why?"):
        chat.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Retrieving and reasoning..."):
                answer = pipeline.kb.ask(pipeline.llm, question)
            sources = sorted({f"`{d.metadata['cite_key']}` p.{d.metadata['page']}" for d in answer.sources})
            text = answer.text + ("\n\n**Sources:** " + ", ".join(sources) if sources else "")
            st.markdown(text)
        chat.append({"role": "assistant", "content": text})


def main():
    settings, max_papers = sidebar()
    tabs = st.tabs(["🔎 Research", "📄 Papers", "💬 Ask", "📝 Report"])
    with tabs[0]:
        research_tab(settings, max_papers)
    with tabs[1]:
        papers_tab()
    with tabs[2]:
        ask_tab(settings)
    with tabs[3]:
        report_tab()


main()
