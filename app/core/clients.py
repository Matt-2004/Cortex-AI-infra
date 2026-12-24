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


class _DirectVoyageEmbedding:
    """Direct async Voyage AI embedding client (bypasses LlamaIndex's Hugging Face tokenizer download)."""

    def __init__(
        self,
        *,
        model_name: str,
        api_key: str,
        output_dimension: int,
        batch_size: int = 64,
        max_batch_chars: int = 200_000,
        client: Any | None = None,
    ) -> None:
        self.model_name = model_name
        self.output_dimension = output_dimension
        self.batch_size = max(1, batch_size)
        self.max_batch_chars = max(1_000, max_batch_chars)
        if client is not None:
            self._aclient = client
        else:
            import voyageai

            self._aclient = voyageai.AsyncClient(api_key=api_key, max_retries=2)

    def _iter_batches(self, texts: list[str]):
        batch: list[str] = []
        chars = 0
        for text in texts:
            t_len = len(text)
            if batch and (len(batch) >= self.batch_size or chars + t_len > self.max_batch_chars):
                yield batch
                batch = []
                chars = 0
            batch.append(text)
            chars += t_len
        if batch:
            yield batch

    async def _aembed(self, texts: list[str], input_type: str | None = None) -> list[list[float]]:
        if not texts:
            return []
        embeddings: list[list[float]] = []
        for batch in self._iter_batches(texts):
            resp = await self._aclient.embed(
                batch,
                model=self.model_name,
                input_type=input_type,
                truncation=True,
                output_dimension=self.output_dimension,
            )
            embeddings.extend(resp.embeddings)
        return embeddings

    async def aget_query_embedding(self, query: str) -> list[float]:
        return (await self._aembed([query], input_type="query"))[0]

    async def aget_text_embedding(self, text: str) -> list[float]:
        return (await self._aembed([text], input_type="document"))[0]

    async def aget_text_embedding_batch(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        return await self._aembed(texts, input_type="document")


class _LazyVoyageEmbedding:
    """Delays direct Voyage AI embedding client instantiation until first use."""

    def __init__(self) -> None:
        self._model: Any = None

    def get(self) -> Any:
        if self._model is None:
            if not config.VOYAGE_API_KEY:
                raise RuntimeError("VOYAGE_API_KEY is not set.")
            self._model = _DirectVoyageEmbedding(
                model_name=config.VOYAGE_MODEL,
                api_key=config.VOYAGE_API_KEY,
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
