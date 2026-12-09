"""Model factories (Hugging Face or Gemini) and provider-independent structured output."""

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

from .config import Settings, get_settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

# Providers that serve open models behind an OpenAI-compatible API: (base URL, max output tokens, retries).
# Groq's free tier has tight per-minute token limits, so it gets smaller replies and more patient retries.
OPENAI_COMPATIBLE = {
    "groq": ("https://api.groq.com/openai/v1", 3072, 6),
    "huggingface": ("https://router.huggingface.co/v1", 4096, 3),
}


# ---------------------------------------------------------------- chat models


def make_chat_model(settings: Settings | None = None) -> BaseChatModel:
    settings = settings or get_settings()
    key = settings.require_api_key()
    if settings.provider in OPENAI_COMPATIBLE:
        from langchain_openai import ChatOpenAI

        base_url, max_tokens, retries = OPENAI_COMPATIBLE[settings.provider]
        return ChatOpenAI(
            model=settings.chat_model,
            base_url=base_url,
            api_key=key,
            temperature=0.2,
            max_tokens=max_tokens,
            timeout=180,
            max_retries=retries,
        )
    from langchain_google_genai import ChatGoogleGenerativeAI

    # Gemini 2.5+ models use fixed sampling defaults, so no temperature is passed.
    return ChatGoogleGenerativeAI(model=settings.gemini_chat_model, google_api_key=key, max_retries=3)


# ---------------------------------------------------------------- embeddings


class LocalEmbeddings(Embeddings):
    """Runs a Hugging Face sentence-embedding model locally on CPU via FastEmbed (ONNX, no PyTorch)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", cache_dir: str | None = None):
        # Windows without Developer Mode can't symlink; the HF cache still works, so skip the warning.
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        from fastembed import TextEmbedding

        self.model_name = model_name
        self._model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed(text))).tolist()


def make_embeddings(settings: Settings | None = None) -> Embeddings:
    settings = settings or get_settings()
    if settings.provider != "gemini":
        return LocalEmbeddings(settings.hf_embedding_model, cache_dir=str(settings.data_dir / "models"))
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    return GoogleGenerativeAIEmbeddings(
        model=settings.gemini_embedding_model, google_api_key=settings.require_api_key()
    )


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
    """A runnable returning ``schema`` instances. Uses native tool calling for Gemini and
    schema-guided JSON with validation and self-repair for open models, which vary in tool support."""
    try:
        from langchain_openai import ChatOpenAI

        if isinstance(llm, ChatOpenAI):
            return _json_structured(llm, schema)
    except ImportError:
        pass
    return llm.with_structured_output(schema)
