"""Factories for the Gemini chat model and embedding model."""

from __future__ import annotations

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from .config import Settings, get_settings


def make_chat_model(settings: Settings | None = None) -> BaseChatModel:
    from langchain_google_genai import ChatGoogleGenerativeAI

    settings = settings or get_settings()
    # Gemini 2.5+ models use fixed sampling defaults, so no temperature is passed.
    return ChatGoogleGenerativeAI(model=settings.chat_model, google_api_key=settings.require_api_key(), max_retries=3)


def make_embeddings(settings: Settings | None = None) -> Embeddings:
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    settings = settings or get_settings()
    return GoogleGenerativeAIEmbeddings(model=settings.embedding_model, google_api_key=settings.require_api_key())
