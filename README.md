# 📚 DocuPilot: AI Research Assistant

[![CI](https://github.com/sahilmishra108/Docupilot/actions/workflows/ci.yml/badge.svg)](https://github.com/sahilmishra108/Docupilot/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-web%20app-009688)
![LangGraph](https://img.shields.io/badge/LangGraph-agent-1C3C3C)
![Groq](https://img.shields.io/badge/Groq-LLM-F55036)
![License](https://img.shields.io/badge/license-MIT-green)

DocuPilot turns a research question into a **cited literature review**. It searches arXiv, reads the
papers' full text, builds a retrieval-augmented (RAG) index, summarises every paper from its own text and
writes a structured review with citations, downloadable as **PDF and LaTeX**. Then you can ask the papers
questions, and every answer comes with page-level sources.

> A literature review usually means 40 open tabs. DocuPilot turns them into one report.

## Features

| | |
|---|---|
| 🖥️ **Web app** | A custom web interface with live step-by-step progress, a typeset report with clickable citations, paper cards and a chat. |
| 🔎 **Smart search** | The LLM plans 2-3 complementary arXiv queries; results are merged and de-duplicated. If arXiv rate-limits, search falls back to OpenAlex. |
| 📄 **Full-text reading** | PDFs are downloaded (and cached), cleaned and split into page-tagged passages. |
| 🧠 **RAG knowledge base** | Local `bge-small-en-v1.5` embeddings (free, no key) plus a vector index; retrieval can be filtered to a single paper. |
| 🧾 **Grounded summaries** | Schema-validated JSON (problem, method, findings, limitations) built from retrieved passages, with automatic self-repair. |
| ✍️ **LaTeX report** | Thematic sections, research gaps, `\cite{}` citations and a bibliography, compiled to PDF. |
| 💬 **Ask the papers** | Cited Q&A over the index. Upload your own PDFs to add them to the knowledge base. |
| 🔒 **Secrets stay server-side** | The Groq key and model name never reach the browser, not even inside error messages. |

## Architecture

```mermaid
flowchart LR
    UI[Web app<br/>HTML/CSS/JS] <-->|REST + Server-Sent Events| API[FastAPI server]
    API --> P
    subgraph P[LangGraph research pipeline]
        direction LR
        B[plan queries] --> C[search arXiv] --> D[read PDFs<br/>chunk + embed] --> E[summarise<br/>RAG per paper] --> F[synthesise<br/>RAG across papers] --> G[render<br/>LaTeX → PDF]
    end
    D -.-> KB[(Vector index)]
    KB -.-> E & F & Q[Ask the papers]
    P -->|Groq API| LLM[(gpt-oss-120b)]
```

Each research run is a background job. The server streams each finished step to the browser over
Server-Sent Events, so the progress timeline updates live.

```
src/docupilot/
├── server.py         # FastAPI: jobs, live progress (SSE), Q&A, uploads, downloads, static web app
├── web/              # the web app: index.html, styles.css, app.js (no build step)
├── pipeline.py       # LangGraph research workflow
├── rag.py            # KnowledgeBase: vector index, filtered retrieval, cited Q&A
├── llm.py            # Groq chat model, local embeddings, schema-validated JSON output
├── arxiv_client.py   # arXiv client with rate limiting, OpenAlex fallback and caching
├── pdf_loader.py     # download/cache PDFs, extract + chunk text with citation metadata
├── latex.py          # safe LaTeX rendering, citations, Tectonic/pdflatex + pure-Python PDF fallback
├── schemas.py        # Pydantic output schemas
├── config.py         # server-side settings from .env
└── cli.py            # `docupilot serve | research | search`
```

## Quick start

```bash
git clone https://github.com/sahilmishra108/Docupilot.git
cd Docupilot
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env                                 # then set GROQ_API_KEY
docupilot serve --open
```

This opens <http://localhost:8000>. Get a free Groq API key at <https://console.groq.com/keys>.

The server listens only on your machine by default. Use `--host 0.0.0.0` to share it on your network.
Reviews are kept in memory until the server restarts.

### CLI

```bash
docupilot search "retrieval augmented generation"          # no API key needed
docupilot research "diffusion models for medical imaging" --max-papers 4 --chat
```

### LaTeX output

If [Tectonic](https://tectonic-typesetting.github.io/) (recommended), `pdflatex` or `xelatex` is on your
PATH, the report is typeset with LaTeX. Otherwise DocuPilot renders a clean PDF in pure Python, and the
`.tex` file is still available (for example, for Overleaf).

### Docker

```bash
docker build -t docupilot .
docker run -p 7860:7860 --env-file .env docupilot
```

The image includes Tectonic, so PDFs are always LaTeX-typeset, and the embedding model and LaTeX packages
are downloaded at build time. The key is passed in at runtime and is never baked into the image. The image
runs in **public mode** (`DOCUPILOT_PUBLIC=1`): each visitor gets a usage budget and sees only their own
reviews in "Recent".

### Deploy to Render (free)

The repo includes a [Render Blueprint](render.yaml) for a free web service:

1. In the Render dashboard choose **New → Blueprint** and select this GitHub repository.
2. When asked, paste your Groq key as `GROQ_API_KEY`, then click **Apply**.

The free plan has 512 MB of memory and 0.1 CPU, too little for the local embedding model, so the Blueprint
sets `DOCUPILOT_EMBEDDINGS=none` (keyword-only BM25 retrieval, about 150 MB) and runs one review at a time.
Run locally or on a larger host for full hybrid retrieval. Free services sleep after 15 minutes
without traffic and take about a minute to wake.

### Deploy to Hugging Face Spaces (PRO)

Free Spaces now only offer ZeroGPU hardware, which requires a GPU function; with PRO, use CPU basic.

1. Create a Space at <https://huggingface.co/new-space> with the **Gradio** SDK, template **Blank**,
   hardware **CPU basic**.
2. In the Space's **Settings → Variables and secrets**, add a *secret* named `GROQ_API_KEY`.
3. Deploy the current commit (paste a Hugging Face *write* token when asked, or set `HF_TOKEN`):

   ```bash
   python deploy/push_to_hf.py <username>/<space-name>
   ```

The script adds an `app.py` that starts DocuPilot's own FastAPI server on port 7860 (the Gradio UI is not
used) and a `requirements.txt` generated from `pyproject.toml`. Without a LaTeX engine on the Space,
PDFs use the built-in writer; the `.tex` download is unchanged. Re-run step 3 to deploy new commits.

## API

Interactive docs are at `/api/docs` while the server is running.

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/jobs` | Start a review: `{"topic": "...", "max_papers": 4}` |
| `GET` | `/api/jobs/{id}/events` | Live progress (Server-Sent Events) |
| `GET` | `/api/jobs/{id}` | Status, papers, analyses and report |
| `POST` | `/api/jobs/{id}/ask` | Cited Q&A: `{"question": "..."}` |
| `POST` | `/api/jobs/{id}/documents` | Add your own PDF (multipart) |
| `GET` | `/api/jobs/{id}/report.pdf` · `.tex` | Downloads |

## Configuration (`.env`, server only)

| Variable | Default |
|---|---|
| `GROQ_API_KEY` | *(required)* |
| `DOCUPILOT_MODEL` | `openai/gpt-oss-120b` |
| `DOCUPILOT_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` (runs locally) |
| `DOCUPILOT_MAX_PAGES` | `20` pages read per paper |
| `DOCUPILOT_DATA_DIR` | `.docupilot` (PDF, search and model caches) |
| `DOCUPILOT_PUBLIC` | off locally, on in Docker: per-visitor limits and private "Recent" lists |
| `DOCUPILOT_REVIEWS_PER_HOUR` · `_PER_DAY` | `3` per visitor · `40` in total (public mode) |
| `DOCUPILOT_QUESTIONS_PER_HOUR` · `DOCUPILOT_UPLOADS_PER_HOUR` | `40` · `5` per visitor (public mode) |
| `DOCUPILOT_EMBEDDINGS` | unset = hybrid retrieval; `none` = keyword-only, for hosts with ~512 MB |
| `DOCUPILOT_MAX_RUNNING` | `2` reviews at once (`1` on small hosts) |
| `DOCUPILOT_EMBED_BATCH` · `DOCUPILOT_EMBED_THREADS` | `16` · all cores (`4` · `1` to fit in 512 MB) |

## Testing

```bash
pytest -q      # runs offline: the LLM, embeddings, arXiv and PDF downloads are faked
ruff check .
```

## Roadmap

- Persistent storage for reviews and a shared vector store
- Semantic Scholar and PubMed sources
- BibTeX export and citation-graph exploration

## License

MIT. See [LICENSE](LICENSE).
