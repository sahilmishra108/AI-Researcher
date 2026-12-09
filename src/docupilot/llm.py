"""Groq chat model, local embeddings, and schema-validated structured output."""

from __future__ import annotations

import json
import logging
import os
import re
from typing import TypeVar

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel, ValidationError

from .config import GROQ_BASE_URL, Settings, get_settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


# ---------------------------------------------------------------- chat model


def make_chat_model(settings: Settings | None = None) -> BaseChatModel:
    """Groq's OpenAI-compatible API. Its free tier has tight per-minute token limits, so replies are
    capped and retries (which honour Groq's retry-after header) are generous."""
    from langchain_openai import ChatOpenAI

    settings = settings or get_settings()
    return ChatOpenAI(
        model=settings.chat_model,
        base_url=GROQ_BASE_URL,
        api_key=settings.require_api_key(),
        temperature=0.2,
        max_tokens=3072,
        timeout=180,
        max_retries=6,
    )


# ---------------------------------------------------------------- embeddings


class LocalEmbeddings(Embeddings):
    """Runs an open sentence-embedding model (from the Hugging Face Hub) locally on CPU via FastEmbed
    (ONNX, no PyTorch), so embeddings cost nothing and need no API key."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", cache_dir: str | None = None,
                 batch_size: int | None = None, threads: int | None = None):
        # Windows without Developer Mode can't symlink; the HF cache still works, so skip the warning.
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        from fastembed import TextEmbedding

        # Small batches and few threads keep peak memory low enough for 512 MB hosts (e.g. Render's free
        # tier); set DOCUPILOT_EMBED_BATCH / DOCUPILOT_EMBED_THREADS higher on bigger machines.
        self.batch_size = batch_size or int(os.environ.get("DOCUPILOT_EMBED_BATCH", "16"))
        threads = threads or int(os.environ.get("DOCUPILOT_EMBED_THREADS", "0")) or None
        self.model_name = model_name
        # Without onnxruntime's memory arena, memory used while embedding is returned afterwards
        # instead of staying reserved for the life of the process.
        self._model = TextEmbedding(model_name=model_name, cache_dir=cache_dir, threads=threads,
                                    enable_cpu_mem_arena=False)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.embed(texts, batch_size=self.batch_size)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed(text))).tolist()


def make_embeddings(settings: Settings | None = None) -> Embeddings | None:
    """The local embedding model, or ``None`` when DOCUPILOT_EMBEDDINGS=none selects keyword-only retrieval
    (for hosts with about 512 MB of memory, where the model and its runtime don't fit)."""
    settings = settings or get_settings()
    if os.environ.get("DOCUPILOT_EMBEDDINGS", "").strip().lower() in ("none", "off", "bm25"):
        return None
    return LocalEmbeddings(settings.embedding_model, cache_dir=str(settings.data_dir / "models"))


# ---------------------------------------------------------------- structured output


def message_text(content) -> str:
    """Flatten a chat message's content (a string or a list of parts) to plain text."""
    if isinstance(content, str):
        return content
    parts = []
    for part in content:
        if isinstance(part, str):
            parts.append(part)
        elif isinstance(part, dict) and part.get("type") == "text":
            parts.append(part.get("text", ""))
    return "".join(parts)


def extract_json(text: str) -> str:
    """Pull the JSON object out of a model reply that may include fences or prose."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.S)
    if fenced:
        return fenced.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("No JSON object found in model output.")
    return text[start : end + 1]


def _json_structured(llm: BaseChatModel, schema: type[T], attempts: int = 3) -> Runnable:
    instructions = (
        "Reply with ONLY one JSON object (no markdown, no commentary) that validates against this JSON schema:\n"
        + json.dumps(schema.model_json_schema())
    )

    def run(prompt) -> T:
        messages = [SystemMessage(instructions), HumanMessage(prompt if isinstance(prompt, str) else str(prompt))]
        error: Exception | None = None
        for _ in range(attempts):
            reply = llm.invoke(messages)
            text = message_text(reply.content)
            try:
                return schema.model_validate_json(extract_json(text))
            except (ValueError, ValidationError) as exc:
                error = exc
                logger.info("Model returned invalid JSON for %s, asking it to fix: %s", schema.__name__, exc)
                messages += [AIMessage(text), HumanMessage(f"That was not valid. Error: {exc}. Reply with the "
                                                           "corrected JSON object only.")]
        raise RuntimeError(f"Model could not produce a valid {schema.__name__}: {error}")

    return RunnableLambda(run)


def structured(llm: BaseChatModel, schema: type[T]) -> Runnable:
    """A runnable returning ``schema`` instances: schema-guided JSON with validation and self-repair,
    which works on any open model regardless of its tool-calling support. Other chat models (e.g. test
    doubles) use their own ``with_structured_output``."""
    from langchain_openai import ChatOpenAI

    if isinstance(llm, ChatOpenAI):
        return _json_structured(llm, schema)
    return llm.with_structured_output(schema)
