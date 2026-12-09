"""Server-side settings, read from environment variables (and a local .env file).

The Groq API key and model name live only here; they are never sent to the browser.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

GROQ_BASE_URL = "https://api.groq.com/openai/v1"


def _env(name: str, default: str = "") -> str:
    value = os.getenv(name)
    return value.strip() if value and value.strip() else default


@dataclass(frozen=True)
class Settings:
    groq_api_key: str = field(default_factory=lambda: _env("GROQ_API_KEY"))
    chat_model: str = field(default_factory=lambda: _env("DOCUPILOT_MODEL", "openai/gpt-oss-120b"))
    embedding_model: str = field(default_factory=lambda: _env("DOCUPILOT_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"))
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

    def require_api_key(self) -> str:
        if not self.groq_api_key:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Create a free key at https://console.groq.com/keys and put it in .env."
            )
        return self.groq_api_key


def get_settings() -> Settings:
    return Settings()
