"""Runtime settings, read from environment variables (and a local .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROVIDERS = ("huggingface", "gemini")


def _env(name: str, default: str = "") -> str:
    value = os.getenv(name)
    return value.strip() if value and value.strip() else default


def _default_provider() -> str:
    explicit = _env("DOCUPILOT_PROVIDER").lower()
    if explicit in PROVIDERS:
        return explicit
    if not _env("HF_TOKEN") and _env("GOOGLE_API_KEY"):
        return "gemini"
    return "huggingface"


@dataclass(frozen=True)
class Settings:
    provider: str = field(default_factory=_default_provider)
    # Hugging Face (default): open models via the HF Inference Providers router + local embeddings.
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
        return self.hf_chat_model if self.provider == "huggingface" else self.gemini_chat_model

    @property
    def api_key(self) -> str:
        return self.hf_token if self.provider == "huggingface" else self.google_api_key

    def require_api_key(self) -> str:
        if self.api_key:
            return self.api_key
        if self.provider == "huggingface":
            raise RuntimeError(
                "HF_TOKEN is not set. Create a free token at https://huggingface.co/settings/tokens "
                "(enable 'Make calls to Inference Providers') and put it in .env."
            )
        raise RuntimeError(
            "GOOGLE_API_KEY is not set. Get a free key at https://aistudio.google.com/apikey and put it in .env."
        )


def get_settings() -> Settings:
    return Settings()
