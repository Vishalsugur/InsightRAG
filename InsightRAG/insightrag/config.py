"""Settings, read from environment variables (and a .env file if present)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

HOME = Path(os.getenv("INSIGHTRAG_HOME", ".insightrag"))


def _env(name: str, default: str) -> str:
    value = os.getenv(name, "").strip()
    return value or default


@dataclass
class Settings:
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "groq"))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "openai/gpt-oss-120b"))
    llm_temperature: float = field(default_factory=lambda: float(_env("LLM_TEMPERATURE", "0")))
    database_url: str = field(default_factory=lambda: _env("DATABASE_URL", f"sqlite:///{HOME / 'insightrag.db'}"))
    embedding_model: str = field(default_factory=lambda: _env("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"))
    reranker_model: str = field(default_factory=lambda: _env("RERANKER_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2"))
    home: Path = HOME
    max_agent_steps: int = field(default_factory=lambda: int(_env("MAX_AGENT_STEPS", "8")))
    sql_row_limit: int = 200

    @property
    def is_postgres(self) -> bool:
        return self.database_url.startswith("postgres")

    @property
    def use_reranker(self) -> bool:
        return self.reranker_model.lower() not in {"", "none", "off", "false"}


def get_settings() -> Settings:
    settings = Settings()
    settings.home.mkdir(parents=True, exist_ok=True)
    return settings
