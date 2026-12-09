"""Command-line interface: ``docupilot serve``, ``docupilot research "topic"``, ``docupilot search "query"``."""

from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path

from .arxiv_client import search_papers
from .config import get_settings
from .pipeline import STEP_LABELS, ResearchPipeline


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60] or "report"


def cmd_search(args: argparse.Namespace) -> int:
    papers = search_papers(args.query, max_results=args.max, cache_dir=get_settings().data_dir / "search_cache")
    for i, p in enumerate(papers, start=1):
        print(f"{i}. {p.title} ({p.year})\n   {', '.join(p.authors[:3])}\n   {p.abs_url}\n")
    return 0


def cmd_research(args: argparse.Namespace) -> int:
    from .llm import make_chat_model, make_embeddings

    settings = get_settings()
    pipeline = ResearchPipeline(make_chat_model(settings), make_embeddings(settings), settings)
    state: dict = {}
    for step, update in pipeline.stream(args.topic, args.max_papers):
        state.update(update)
        print(f"[done] {STEP_LABELS.get(step, step)}")
        if step == "search":
            for p in update["papers"]:
                print(f"       - {p.title} ({p.arxiv_id})")
    for w in state.get("warnings", []):
        print(f"[warn] {w}", file=sys.stderr)

    out_dir = Path(args.out or settings.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / _slug(args.topic)
    stem.with_suffix(".tex").write_text(state["latex"], encoding="utf-8")
    stem.with_suffix(".pdf").write_bytes(state["pdf"])
    print(f"\nReport: {stem.with_suffix('.pdf')}\nLaTeX:  {stem.with_suffix('.tex')}")
    if state.get("pdf_engine") == "fallback":
        print("(No LaTeX engine found; PDF rendered with the built-in fallback. Install Tectonic for LaTeX output.)")

    if args.chat:
        llm = pipeline.llm
        print("\nAsk questions about these papers (empty line to quit).")
        while (q := input("> ").strip()):
            ans = pipeline.kb.ask(llm, q)
            print(ans.text + "\n")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from .server import serve

    url = f"http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{args.port}"
    print(f"DocuPilot is running at {url}  (Ctrl+C to stop)")
    if args.open:
        import threading
        import webbrowser

        threading.Timer(1.5, webbrowser.open, args=(url,)).start()
    serve(host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="docupilot", description="AI research assistant for arXiv literature.")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    w = sub.add_parser("serve", help="Start the DocuPilot web app.")
    w.add_argument("--host", default="127.0.0.1", help="Use 0.0.0.0 to allow other devices (default: local only)")
    w.add_argument("--port", type=int, default=8000)
    w.add_argument("--open", action="store_true", help="Open the app in your browser.")
    w.set_defaults(func=cmd_serve)

    s = sub.add_parser("search", help="Search arXiv (no API key needed).")
    s.add_argument("query")
    s.add_argument("--max", type=int, default=5)
    s.set_defaults(func=cmd_search)

    r = sub.add_parser("research", help="Run the full pipeline and produce a LaTeX/PDF literature review.")
    r.add_argument("topic")
    r.add_argument("--max-papers", type=int, default=4)
    r.add_argument("--out", help="Output directory (default: .docupilot/reports)")
    r.add_argument("--chat", action="store_true", help="Ask follow-up questions after the report is generated.")
    r.set_defaults(func=cmd_research)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    try:
        return args.func(args)
    except (RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
