"""
clients.py: shared model clients, lazily created on first use (never at import time) and closed on shutdown.

RETURNS
  groq_client    lazy proxy -> groq.AsyncGroq         chat model (GROQ_LLM_MODEL) for answers
  GROQ_EXTRA     dict                                 extra create() arguments for the model in use
  embed_model    lazy proxy -> VoyageEmbedding        Voyage AI voyage-4, EMBED_DIM-dim vectors
  close_clients  async cleanup helper called from FastAPI lifespan shutdown
"""

from __future__ import annotations

from typing import Any

from app.core import config

# gpt-oss models think before answering, and the thinking counts against max_completion_tokens;
# "low" keeps it short so the answer isn't cut off. Other models don't accept this argument.
GROQ_EXTRA = {"reasoning_effort": "low"} if "gpt-oss" in config.GROQ_LLM_MODEL else {}


class _LazyGroqClient:
    """Delays AsyncGroq instantiation until first use so importing the app never fails without keys."""

    def __init__(self) -> None:
        self._client: Any = None

    def get(self) -> Any:
        if self._client is None:
            from groq import AsyncGroq

            if not config.GROQ_LLM_MODEL_API_KEY:
                raise RuntimeError("GROQ_API_KEY is not set.")
            self._client = AsyncGroq(api_key=config.GROQ_LLM_MODEL_API_KEY)
        return self._client

    def __getattr__(self, name: str) -> Any:
        return getattr(self.get(), name)

    async def close(self) -> None:
        if self._client is not None:
            close_fn = getattr(self._client, "close", None)
            if close_fn is not None:
                res = close_fn()
                if hasattr(res, "__await__"):
                    await res
            self._client = None


class _LazyVoyageEmbedding:
    """Delays VoyageEmbedding instantiation until first use."""

    def __init__(self) -> None:
        self._model: Any = None

    def get(self) -> Any:
        if self._model is None:
            from llama_index.embeddings.voyageai import VoyageEmbedding

            if not config.VOYAGE_API_KEY:
                raise RuntimeError("VOYAGE_API_KEY is not set.")
            self._model = VoyageEmbedding(
                model_name=config.VOYAGE_MODEL,
                voyage_api_key=config.VOYAGE_API_KEY,
                output_dimension=config.EMBED_DIM,
            )
        return self._model

    def __getattr__(self, name: str) -> Any:
        return getattr(self.get(), name)

    def reset(self) -> None:
        self._model = None


groq_client = _LazyGroqClient()
embed_model = _LazyVoyageEmbedding()


async def close_clients() -> None:
    """Close shared LLM/embedding clients during application shutdown."""
    await groq_client.close()
    embed_model.reset()
