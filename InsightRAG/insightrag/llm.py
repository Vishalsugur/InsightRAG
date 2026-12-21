"""Chat model factory. Any LangChain provider works; switch with LLM_PROVIDER / LLM_MODEL."""
from __future__ import annotations

import os

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from .config import Settings, get_settings


def get_chat_model(settings: Settings | None = None) -> BaseChatModel:
    s = settings or get_settings()
    needs_key = {"groq": "GROQ_API_KEY", "google_genai": "GOOGLE_API_KEY"}.get(s.llm_provider)
    if needs_key and not os.getenv(needs_key):
        raise RuntimeError(
            f"{needs_key} is not set. Add it to your .env file "
            "(free Groq key: https://console.groq.com/keys), or use a local model with LLM_PROVIDER=ollama."
        )
    kwargs = {"temperature": s.llm_temperature}
    if s.llm_provider == "ollama":
        kwargs["num_ctx"] = 16384  # room for the schema + retrieved passages
    return init_chat_model(model=s.llm_model, model_provider=s.llm_provider, **kwargs)
