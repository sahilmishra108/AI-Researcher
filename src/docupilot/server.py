"""DocuPilot web server: a JSON API plus the static web app.  Run with ``docupilot serve``.

The Groq API key and model name stay on the server. Nothing the browser receives contains them,
including error messages, which are mapped to safe, user-facing text.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__
from .config import get_settings
from .pdf_loader import chunk_paper, load_uploaded_pdf
from .pipeline import STEP_LABELS, ModelServiceError, ResearchPipeline, raise_if_fatal

logger = logging.getLogger(__name__)

WEB_DIR = Path(__file__).parent / "web"
MIN_PAPERS, MAX_PAPERS, DEFAULT_PAPERS = 2, 8, 4
MAX_JOBS = 30  # finished jobs kept in memory
# Concurrent research runs: Groq's free tier is rate-limited, and small hosts (512 MB) should use 1.
MAX_RUNNING = max(1, int(os.environ.get("DOCUPILOT_MAX_RUNNING", "2") or 2))
MAX_UPLOAD_BYTES = 25 * 1024 * 1024

PipelineFactory = Callable[[], ResearchPipeline]


# ---- public deployments -------------------------------------------------------------------
# With DOCUPILOT_PUBLIC=1 (set in the Dockerfile) each visitor gets a usage budget, so a public link
# can't drain the server's Groq quota, and the "Recent" list shows only the visitor's own reviews.


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Limits:
    reviews_per_hour: int = 3
    reviews_per_day_total: int = 40
    questions_per_hour: int = 40
    uploads_per_hour: int = 5

    @classmethod
    def from_env(cls) -> Limits:
        return cls(
            reviews_per_hour=_env_int("DOCUPILOT_REVIEWS_PER_HOUR", cls.reviews_per_hour),
            reviews_per_day_total=_env_int("DOCUPILOT_REVIEWS_PER_DAY", cls.reviews_per_day_total),
            questions_per_hour=_env_int("DOCUPILOT_QUESTIONS_PER_HOUR", cls.questions_per_hour),
            uploads_per_hour=_env_int("DOCUPILOT_UPLOADS_PER_HOUR", cls.uploads_per_hour),
        )


class RateLimiter:
    """Sliding-window counters, kept in memory (one server process)."""

    def __init__(self, clock: Callable[[], float] = time.time):
        self._hits: dict[tuple[str, str], deque[float]] = {}
        self._lock = threading.Lock()
        self._clock = clock

    def hit(self, action: str, key: str, limit: int, window: float) -> bool:
        """Record one use; False (and nothing recorded) if the limit is already reached."""
        now = self._clock()
        with self._lock:
            hits = self._hits.setdefault((action, key), deque())
            while hits and hits[0] <= now - window:
                hits.popleft()
            if len(hits) >= limit:
                return False
            hits.append(now)
            return True


def is_public() -> bool:
    return os.environ.get("DOCUPILOT_PUBLIC", "").lower() in ("1", "true", "yes")


def visitor_id(request: Request) -> str:
    """The visitor's address. Behind a hosting proxy (Hugging Face, Render, ...) it is the first
    X-Forwarded-For entry; the daily total cap still bounds usage if that header is forged."""
    forwarded = request.headers.get("x-forwarded-for", "")
    ip = forwarded.split(",")[0].strip() if forwarded else (request.client.host if request.client else "")
    return hashlib.sha256(ip.encode()).hexdigest()[:16]  # never keep raw IPs


class ResearchRequest(BaseModel):
    topic: str = Field(min_length=3, max_length=200)
    max_papers: int = Field(DEFAULT_PAPERS, ge=MIN_PAPERS, le=MAX_PAPERS)


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    text: str = Field(max_length=8000)


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    history: list[ChatTurn] = Field(default_factory=list, max_length=20)


@dataclass
class Job:
    id: str
    topic: str
    max_papers: int
    pipeline: ResearchPipeline
    owner: str = ""  # hashed visitor id (public mode)
    status: str = "queued"  # queued | running | done | error
    error: str | None = None
    created: float = field(default_factory=time.time)
    finished: float | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    state: dict[str, Any] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)  # guards the knowledge base

    def emit(self, event: dict[str, Any]) -> None:
        self.events.append(event)


def public_error(exc: Exception) -> str:
    """A message that is safe and useful to show in the browser."""
    try:
        raise_if_fatal(exc)
    except ModelServiceError as fatal:
        return str(fatal)
    if isinstance(exc, ModelServiceError):
        return str(exc)
    if type(exc) in (RuntimeError, ValueError):  # our own messages, e.g. "No arXiv papers found ..."
        return str(exc)
    return "Something went wrong while generating the review. Please try again."


def _step_detail(step: str, update: dict, job: Job) -> str:
    if step == "plan_queries":
        return " · ".join(update.get("queries", []))
    if step == "search":
        return f"{len(update.get('papers', []))} papers selected"
    if step == "ingest":
        kb = job.pipeline.kb
        return f"{kb.chunk_count} passages indexed from {len(kb.papers)} papers"
    if step == "summarize":
        return f"{len(update.get('summaries', []))} papers analysed"
    if step == "synthesize":
        report = update.get("report")
        return report.title if report else ""
    if step == "render":
        return "PDF and LaTeX ready"
    return ""


def _paper_json(paper, summary=None, index: int | None = None) -> dict:
    return {
        "id": paper.arxiv_id,
        "number": index,
        "cite_key": paper.cite_key,
        "title": paper.title,
        "authors": paper.authors,
        "year": paper.year if paper.year.isdigit() else None,
        "abstract": paper.summary,
        "url": paper.abs_url if paper.abs_url.startswith("http") else None,
        "pdf_url": paper.pdf_url or None,
        "analysis": summary.model_dump(exclude={"arxiv_id"}) if summary else None,
    }


def job_json(job: Job) -> dict:
    s = job.state
    summaries = {x.arxiv_id: x for x in s.get("summaries", [])}
    papers = s.get("papers", [])
    research_ids = {p.arxiv_id for p in papers}
    uploads = [p for pid, p in job.pipeline.kb.papers.items() if pid not in research_ids]
    return {
        "id": job.id,
        "topic": job.topic,
        "max_papers": job.max_papers,
        "status": job.status,
        "error": job.error,
        "created": job.created,
        "finished": job.finished,
        "completed_steps": [e["step"] for e in job.events if e["type"] == "step"],
        "queries": s.get("queries", []),
        "warnings": s.get("warnings", []),
        "papers": [_paper_json(p, summaries.get(p.arxiv_id), i) for i, p in enumerate(papers, start=1)],
        "documents": [_paper_json(p) for p in uploads],
        "chunks": job.pipeline.kb.chunk_count,
        "report": s["report"].model_dump() if "report" in s else None,
        "has_pdf": "pdf" in s,
        "typeset_with_latex": s.get("pdf_engine") == "latex",
    }


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60] or "report"


def default_pipeline_factory() -> PipelineFactory:
    """Share one chat client and one embedding model across jobs; each job gets its own index."""
    from .llm import make_chat_model, make_embeddings

    shared: dict[str, Any] = {}
    lock = threading.Lock()

    def factory() -> ResearchPipeline:
        settings = get_settings()
        with lock:
            if "llm" not in shared:
                shared["llm"] = make_chat_model(settings)
                shared["embeddings"] = make_embeddings(settings)
        return ResearchPipeline(shared["llm"], shared["embeddings"], settings)

    return factory


def create_app(pipeline_factory: PipelineFactory | None = None, public: bool | None = None,
               limits: Limits | None = None) -> FastAPI:
    factory = pipeline_factory or default_pipeline_factory()
    public = is_public() if public is None else public
    limits = limits or Limits.from_env()
    limiter = RateLimiter()
    jobs: dict[str, Job] = {}
    jobs_lock = threading.Lock()

    def check_limit(action: str, request: Request, limit: int, message: str) -> str:
        who = visitor_id(request)
        if public and not limiter.hit(action, who, limit, 3600):
            raise HTTPException(429, message)
        return who

    app = FastAPI(title="DocuPilot", version=__version__, docs_url="/api/docs", redoc_url=None)

    def get_job(job_id: str) -> Job:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "This review no longer exists. Reviews are kept until the server restarts.")
        return job

    def run_job(job: Job) -> None:
        job.status = "running"
        job.emit({"type": "status", "status": "running"})
        try:
            for step, update in job.pipeline.stream(job.topic, job.max_papers):
                job.state.update(update)
                job.emit({"type": "step", "step": step, "label": STEP_LABELS.get(step, step),
                          "detail": _step_detail(step, update, job)})
            job.status = "done"
            job.emit({"type": "done"})
        except Exception as exc:
            logger.exception("Research job %s failed", job.id)
            job.status, job.error = "error", public_error(exc)
            job.emit({"type": "error", "message": job.error})
        finally:
            job.finished = time.time()

    # ---- API ------------------------------------------------------------------------------

    @app.get("/api/config")
    def config() -> dict:
        return {
            "version": __version__,
            "ready": bool(get_settings().groq_api_key),
            "public": public,
            "limits": {"reviews_per_hour": limits.reviews_per_hour} if public else None,
            "papers": {"min": MIN_PAPERS, "max": MAX_PAPERS, "default": DEFAULT_PAPERS},
            "steps": [{"id": k, "label": v} for k, v in STEP_LABELS.items()],
        }

    @app.get("/api/jobs")
    def list_jobs(request: Request) -> list[dict]:
        mine = visitor_id(request)
        recent = sorted((j for j in jobs.values() if not public or j.owner == mine),
                        key=lambda j: j.created, reverse=True)
        return [{"id": j.id, "topic": j.topic, "status": j.status, "created": j.created,
                 "papers": len(j.state.get("papers", []))} for j in recent]

    @app.post("/api/jobs", status_code=201)
    def create_job(req: ResearchRequest, request: Request) -> dict:
        topic = " ".join(req.topic.split())
        with jobs_lock:
            if sum(j.status in ("queued", "running") for j in jobs.values()) >= MAX_RUNNING:
                raise HTTPException(429, "The server is busy with another review. Please try again in a few minutes.")
            owner = check_limit("review", request, limits.reviews_per_hour,
                                f"This demo allows {limits.reviews_per_hour} reviews per hour per visitor. "
                                "Please try again later.")
            if public and not limiter.hit("review-total", "all", limits.reviews_per_day_total, 86400):
                raise HTTPException(429, "This demo has reached its daily limit of reviews. Please try again tomorrow.")
            try:
                pipeline = factory()
            except RuntimeError as exc:
                logger.error("Cannot start research: %s", exc)
                raise HTTPException(503, "The server isn't configured with an AI service key yet.") from exc
            job = Job(id=uuid.uuid4().hex[:12], topic=topic, max_papers=req.max_papers, pipeline=pipeline,
                      owner=owner)
            jobs[job.id] = job
            finished = sorted((j for j in jobs.values() if j.status in ("done", "error")), key=lambda j: j.created)
            for old in finished[: max(0, len(finished) - MAX_JOBS)]:
                jobs.pop(old.id, None)
        threading.Thread(target=run_job, args=(job,), daemon=True, name=f"job-{job.id}").start()
        return job_json(job)

    @app.get("/api/jobs/{job_id}")
    def read_job(job_id: str) -> dict:
        return job_json(get_job(job_id))

    @app.get("/api/jobs/{job_id}/events")
    async def job_events(job_id: str) -> StreamingResponse:
        job = get_job(job_id)

        async def stream():
            sent, last_write = 0, time.monotonic()
            while True:
                while sent < len(job.events):
                    event = job.events[sent]
                    sent += 1
                    last_write = time.monotonic()
                    yield f"data: {json.dumps(event)}\n\n"
                    if event["type"] in ("done", "error"):
                        return
                if time.monotonic() - last_write > 15:
                    last_write = time.monotonic()
                    yield ": keep-alive\n\n"
                await asyncio.sleep(0.25)

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/api/jobs/{job_id}/ask")
    def ask(job_id: str, req: AskRequest, request: Request) -> dict:
        job = get_job(job_id)
        if job.status != "done":
            raise HTTPException(409, "The review is still being generated.")
        check_limit("ask", request, limits.questions_per_hour,
                    "You've reached this demo's limit of questions per hour. Please try again later.")
        with job.lock:
            try:
                history = [t.model_dump() for t in req.history]
                answer = job.pipeline.kb.ask(job.pipeline.llm, req.question.strip(), history=history)
            except Exception as exc:
                logger.exception("Question failed for job %s", job.id)
                raise HTTPException(502, public_error(exc)) from exc
        seen, sources = set(), []
        for doc in answer.sources:
            key = (doc.metadata.get("arxiv_id"), doc.metadata.get("page"))
            if key in seen:
                continue
            seen.add(key)
            sources.append({
                "id": doc.metadata.get("arxiv_id"),
                "cite_key": doc.metadata.get("cite_key"),
                "title": doc.metadata.get("title"),
                "page": doc.metadata.get("page"),
                "url": doc.metadata.get("source") if str(doc.metadata.get("source", "")).startswith("http")
                else None,
                "snippet": doc.page_content[:280],
            })
        return {"answer": answer.text, "sources": sources, "grounded": answer.grounded}

    @app.post("/api/jobs/{job_id}/documents", status_code=201)
    def upload(job_id: str, request: Request, file: UploadFile = File(...)) -> dict:  # noqa: B008
        job = get_job(job_id)
        if job.status != "done":
            raise HTTPException(409, "Wait for the review to finish before adding documents.")
        check_limit("upload", request, limits.uploads_per_hour,
                    "You've reached this demo's limit of PDF uploads per hour. Please try again later.")
        data = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "PDFs up to 25 MB are supported.")
        if not data.startswith(b"%PDF"):
            raise HTTPException(415, "Only PDF files are supported.")
        settings = job.pipeline.settings
        try:
            paper, pages = load_uploaded_pdf(file.filename or "document.pdf", data, settings.max_pages_per_paper)
        except Exception as exc:
            raise HTTPException(422, "This PDF couldn't be read.") from exc
        chunks = chunk_paper(paper, pages, settings.chunk_size, settings.chunk_overlap)
        with job.lock:
            job.pipeline.kb.add(paper, chunks)
        return {"document": _paper_json(paper), "chunks": len(chunks)}

    @app.get("/api/jobs/{job_id}/report.pdf")
    def report_pdf(job_id: str) -> Response:
        job = get_job(job_id)
        if "pdf" not in job.state:
            raise HTTPException(404, "The report isn't ready yet.")
        return Response(job.state["pdf"], media_type="application/pdf",
                        headers={"Content-Disposition": f'attachment; filename="{_slug(job.topic)}.pdf"'})

    @app.get("/api/jobs/{job_id}/report.tex")
    def report_tex(job_id: str) -> Response:
        job = get_job(job_id)
        if "latex" not in job.state:
            raise HTTPException(404, "The report isn't ready yet.")
        return Response(job.state["latex"], media_type="application/x-tex; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="{_slug(job.topic)}.tex"'})

    # ---- web app --------------------------------------------------------------------------

    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    return app


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    import uvicorn

    # proxy_headers lets uvicorn honour X-Forwarded-Proto behind a hosting proxy.
    uvicorn.run(create_app(), host=host, port=port, log_level="info", proxy_headers=True,
                forwarded_allow_ips="*")
