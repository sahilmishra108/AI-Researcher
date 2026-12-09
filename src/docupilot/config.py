"""Runtime settings, read from environment variables (and a local .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROVIDERS = ("groq", "huggingface", "gemini")


def _env(name: str, default: str = "") -> str:
    value = os.getenv(name)
    return value.strip() if value and value.strip() else default


_KEY_VARS = {"groq": "GROQ_API_KEY", "huggingface": "HF_TOKEN", "gemini": "GOOGLE_API_KEY"}


def _default_provider() -> str:
    explicit = _env("DOCUPILOT_PROVIDER").lower()
    if explicit in PROVIDERS:
        return explicit
    return next((p for p in PROVIDERS if _env(_KEY_VARS[p])), "groq")


@dataclass(frozen=True)
class Settings:
    provider: str = field(default_factory=_default_provider)
    # Groq (default): open-weight models (gpt-oss-120b, Qwen3, ...) on a free API tier + local embeddings.
    groq_api_key: str = field(default_factory=lambda: _env("GROQ_API_KEY"))
    groq_chat_model: str = field(default_factory=lambda: _env("DOCUPILOT_GROQ_CHAT_MODEL", "openai/gpt-oss-120b"))
    # Hugging Face: open models via the HF Inference Providers router + local embeddings.
    hf_token: str = field(default_factory=lambda: _env("HF_TOKEN", _env("HUGGINGFACEHUB_API_TOKEN")))
    hf_chat_model: str = field(
        default_factory=lambda: _env("DOCUPILOT_HF_CHAT_MODEL", "meta-llama/Llama-3.3-70B-Instruct")
    )
    hf_embedding_model: str = field(
        default_factory=lambda: _env("DOCUPILOT_HF_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    )
    # Google Gemini (optional).
    google_api_key: str = field(default_factory=lambda: _env("GOOGLE_API_KEY"))
    gemini_chat_model: str = field(default_factory=lambda: _env("DOCUPILOT_GEMINI_CHAT_MODEL", "gemini-2.5-flash"))
    gemini_embedding_model: str = field(
        default_factory=lambda: _env("DOCUPILOT_GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001")
    )

    data_dir: Path = field(default_factory=lambda: Path(_env("DOCUPILOT_DATA_DIR", ".docupilot")))
    chunk_size: int = field(default_factory=lambda: int(_env("DOCUPILOT_CHUNK_SIZE", "1500")))
    chunk_overlap: int = field(default_factory=lambda: int(_env("DOCUPILOT_CHUNK_OVERLAP", "200")))
    max_pages_per_paper: int = field(default_factory=lambda: int(_env("DOCUPILOT_MAX_PAGES", "20")))

    @property
    def pdf_cache_dir(self) -> Path:
        return self.data_dir / "pdfs"

    @property
    def output_dir(self) -> Path:
        return self.data_dir / "reports"

    @property
    def chat_model(self) -> str:
        return {"groq": self.groq_chat_model, "huggingface": self.hf_chat_model}.get(
            self.provider, self.gemini_chat_model
        )

    @property
    def api_key(self) -> str:
        return {"groq": self.groq_api_key, "huggingface": self.hf_token}.get(self.provider, self.google_api_key)

    @property
    def embedding_model(self) -> str:
        return self.gemini_embedding_model if self.provider == "gemini" else self.hf_embedding_model

    def require_api_key(self) -> str:
        if self.api_key:
            return self.api_key
        where = {
            "groq": "Create a free key at https://console.groq.com/keys",
            "huggingface": "Create a token at https://huggingface.co/settings/tokens "
            "(enable 'Make calls to Inference Providers')",
            "gemini": "Get a free key at https://aistudio.google.com/apikey",
        }[self.provider]
        raise RuntimeError(f"{_KEY_VARS[self.provider]} is not set. {where} and put it in .env.")


def get_settings() -> Settings:
    return Settings()
