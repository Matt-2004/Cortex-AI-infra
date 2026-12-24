"""Unit test verifying direct Voyage AI client bypasses Hugging Face tokenizer downloads."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from app.core.clients import _DirectVoyageEmbedding


class _FakeVoyageAsyncClient:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def embed(self, texts: list[str], **kwargs: Any) -> Any:
        self.calls.append({"texts": list(texts), **kwargs})
        return SimpleNamespace(embeddings=[[0.1, 0.2, 0.3, 0.4] for _ in texts])


@pytest.mark.asyncio
async def test_direct_voyage_embedding_batches_without_hf_tokenizer() -> None:
    fake = _FakeVoyageAsyncClient()
    client = _DirectVoyageEmbedding(
        model_name="voyage-4",
        api_key="test-key",
        output_dimension=512,
        batch_size=2,
        client=fake,
    )

    q_vec = await client.aget_query_embedding("What is the return policy?")
    assert q_vec == [0.1, 0.2, 0.3, 0.4]
    assert fake.calls[0]["input_type"] == "query"
    assert fake.calls[0]["model"] == "voyage-4"
    assert fake.calls[0]["output_dimension"] == 512

    doc_vecs = await client.aget_text_embedding_batch(["chunk 1", "chunk 2", "chunk 3"])
    assert len(doc_vecs) == 3
    # Split into 2 batches (size 2 + size 1) without calling any tokenizer
    assert len(fake.calls) == 3
    assert fake.calls[1]["texts"] == ["chunk 1", "chunk 2"]
    assert fake.calls[1]["input_type"] == "document"
    assert fake.calls[2]["texts"] == ["chunk 3"]
