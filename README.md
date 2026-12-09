# 📚 DocuPilot: AI Research Assistant

[![CI](https://github.com/sahilmishra108/Docupilot/actions/workflows/ci.yml/badge.svg)](https://github.com/sahilmishra108/Docupilot/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![LangGraph](https://img.shields.io/badge/LangGraph-agent-1C3C3C)
![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97-Hugging%20Face-FFD21E)
![Gemini](https://img.shields.io/badge/Google-Gemini-4285F4)
![License](https://img.shields.io/badge/license-MIT-green)

DocuPilot turns a research topic into a **cited literature review**. It searches arXiv, downloads and
parses the papers, builds a retrieval-augmented (RAG) index over their full text, summarises each paper
with grounded evidence and writes a structured **LaTeX report with a bibliography**. You can then chat
with the papers, and every answer cites its source.

> A literature review usually means 40 open tabs. DocuPilot turns them into one LaTeX report.

## Features

| | |
|---|---|
| 🤗 **Open or hosted models** | Open-weight LLMs (gpt-oss-120b, Qwen3, Llama, Gemma) via Groq's free tier or Hugging Face Inference Providers, or Google Gemini. |
| 🔎 **Smart arXiv search** | The LLM plans 2-3 complementary queries. Results are interleaved and de-duplicated. If arXiv rate-limits, search falls back to OpenAlex. |
| 📄 **Full-text PDF parsing** | PDFs are downloaded (and cached), cleaned and split into page-tagged chunks. |
| 🧠 **RAG knowledge base** | Local `bge-small-en-v1.5` embeddings (or Gemini) plus a vector index. Retrieval can be filtered to a single paper. |
| 🧾 **Grounded summaries** | Schema-validated JSON (problem, method, findings, limitations, relevance) built from retrieved passages, with automatic self-repair. |
| ✍️ **LaTeX literature review** | Thematic sections, research gaps, `\cite{}` citations and a bibliography, compiled to PDF. |
| 💬 **Chat with papers** | Q&A over the index with `[cite_key] p.N` sources. You can upload your own PDFs too. |
| 🖥️ **Two interfaces** | A Streamlit web app and a `docupilot` CLI. |

## Architecture

```mermaid
flowchart LR
    A[Topic] --> B[plan_queries<br/>LLM]
    B --> C[search<br/>arXiv API]
    C --> D[ingest<br/>PDF → chunks → embeddings]
    D --> E[summarize<br/>RAG per paper]
    E --> F[synthesize<br/>RAG across papers]
    F --> G[render<br/>LaTeX → PDF]
    D -.-> KB[(Vector index)]
    KB -.-> E & F & Q[Chat Q&A]
```

The workflow is a **LangGraph `StateGraph`** ([`pipeline.py`](src/docupilot/pipeline.py)). Each node is a
plain method, and the graph streams state updates, so the UI shows live progress.

```
src/docupilot/
├── arxiv_client.py   # typed arXiv Atom API client (retries, timeouts)
├── pdf_loader.py     # download/cache PDFs, extract + chunk text with citation metadata
├── rag.py            # KnowledgeBase: vector index, filtered retrieval, cited Q&A
├── schemas.py        # Pydantic structured-output schemas
├── pipeline.py       # LangGraph research workflow
├── latex.py          # safe LaTeX rendering, citations, Tectonic/pdflatex + pure-Python PDF fallback
├── llm.py            # Groq / HF / Gemini model factories, local embeddings, validated JSON output
├── config.py         # env-based settings
└── cli.py            # `docupilot` command
app.py                # Streamlit UI
```

## Quick start

```bash
git clone https://github.com/sahilmishra108/Docupilot.git
cd Docupilot
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env                                 # then set GROQ_API_KEY (or another provider's key)
```

Pick a model provider in `.env` (or in the app's sidebar):

| Provider | What runs where | Key |
|---|---|---|
| `groq` (default) | Open LLM (`openai/gpt-oss-120b`) on Groq's free tier; embeddings run locally | [Groq API key](https://console.groq.com/keys), free with no card |
| `huggingface` | Open LLM via [HF Inference Providers](https://huggingface.co/docs/inference-providers); embeddings run locally | [HF token](https://huggingface.co/settings/tokens) with *Inference Providers* permission. Free accounts get a small monthly credit. |
| `gemini` | Gemini chat and embeddings | [Gemini API key](https://aistudio.google.com/apikey) (free tier available) |

### Web app

```bash
streamlit run app.py
```

If no key is set in `.env`, you can paste one into the sidebar. It is kept only for that browser session.

### CLI

```bash
docupilot search "retrieval augmented generation"          # no API key needed
docupilot research "diffusion models for medical imaging" --max-papers 5 --chat
```

Reports are written to `.docupilot/reports/<topic>.tex` and `.pdf`.

### LaTeX output

If [Tectonic](https://tectonic-typesetting.github.io/) (recommended), `pdflatex` or `xelatex` is on your
PATH, the report is typeset with LaTeX. Otherwise DocuPilot renders a clean PDF in pure Python, and the
`.tex` file is still available (for example, for Overleaf).

### Docker

```bash
docker build -t docupilot .
docker run -p 8501:8501 --env-file .env docupilot
```

The image includes Tectonic, so PDFs are always LaTeX-typeset.

## Configuration

| Variable | Default |
|---|---|
| `DOCUPILOT_PROVIDER` | `groq` (or `huggingface`, `gemini`) |
| `GROQ_API_KEY` | *(required for the Groq provider)* |
| `DOCUPILOT_GROQ_CHAT_MODEL` | `openai/gpt-oss-120b` |
| `HF_TOKEN` | *(required for the Hugging Face provider)* |
| `DOCUPILOT_HF_CHAT_MODEL` | `meta-llama/Llama-3.3-70B-Instruct` |
| `DOCUPILOT_HF_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` (local, via FastEmbed) |
| `GOOGLE_API_KEY` | *(required for the Gemini provider)* |
| `DOCUPILOT_GEMINI_CHAT_MODEL` | `gemini-2.5-flash` |
| `DOCUPILOT_GEMINI_EMBEDDING_MODEL` | `models/gemini-embedding-001` |
| `DOCUPILOT_MAX_PAGES` | `20` pages read per paper |
| `DOCUPILOT_DATA_DIR` | `.docupilot` (PDF cache and reports) |

## Testing

```bash
pytest -q      # runs offline: the LLM, embeddings, arXiv and PDF downloads are faked
ruff check .
```

## Roadmap

- Persistent vector store (Chroma/FAISS) shared across sessions
- Semantic Scholar and PubMed sources
- BibTeX export and citation-graph exploration

## License

MIT. See [LICENSE](LICENSE).
