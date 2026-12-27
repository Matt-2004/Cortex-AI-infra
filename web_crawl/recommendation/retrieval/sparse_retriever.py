"""Multilingual BM25 sparse keyword retriever with optional PostgreSQL FTS delegation."""

from __future__ import annotations

import math
import re

try:
    from rank_bm25 import BM25Okapi
except ImportError:  # Lightweight pure-Python Okapi BM25 fallback when rank-bm25 is absent

    class BM25Okapi:  # type: ignore[no-redef]
        def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
            self.k1 = k1
            self.b = b
            self.corpus_size = len(corpus)
            self.doc_freqs: list[dict[str, int]] = []
            self.doc_len: list[int] = []
            df: dict[str, int] = {}
            for doc in corpus:
                self.doc_len.append(len(doc))
                freqs: dict[str, int] = {}
                for tok in doc:
                    freqs[tok] = freqs.get(tok, 0) + 1
                self.doc_freqs.append(freqs)
                for tok in freqs:
                    df[tok] = df.get(tok, 0) + 1
            self.avgdl = (sum(self.doc_len) / self.corpus_size) if self.corpus_size else 0.0
            self.idf = {
                tok: math.log(self.corpus_size - freq + 0.5) - math.log(freq + 0.5)
                for tok, freq in df.items()
            }

        def get_scores(self, query: list[str]) -> list[float]:
            scores = [0.0] * self.corpus_size
            if self.corpus_size == 0 or self.avgdl == 0.0:
                return scores
            for idx, freqs in enumerate(self.doc_freqs):
                dl = self.doc_len[idx]
                s = 0.0
                for tok in query:
                    if tok not in freqs:
                        continue
                    tf = freqs[tok]
                    idf = max(0.0, self.idf.get(tok, 0.0))
                    denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                    s += idf * (tf * (self.k1 + 1.0)) / max(denom, 1e-9)
                scores[idx] = s
            return scores

from web_crawl.recommendation.schemas.entity import UniversalEntity
from web_crawl.recommendation.storage.repository import BaseRecommendationRepository, PostgresRepository

_TOKEN_RE = re.compile(
    r"[a-zA-Z0-9]+|[\u0E00-\u0E7F]+|[\u4E00-\u9FFF]|[\u3040-\u30FF]+|[\uAC00-\uD7AF]+|[\u0400-\u04FF]+|[\u0600-\u06FF]+"
)

# Common English stop words / filler words that must not create false keyword matches
_QUERY_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "to", "of", "for", "in", "on", "at", "by", "with", "from",
        "is", "are", "was", "were", "be", "been", "am", "do", "does", "did",
        "can", "could", "would", "should", "will", "may", "might",
        "i", "me", "my", "you", "your", "we", "our", "it", "its",
        "this", "that", "these", "those", "some", "any", "and", "or", "but", "not", "so", "if",
        "about", "into", "how", "what", "which", "where", "who",
        "give", "get", "make", "want", "need", "find", "show", "tell", "please",
        "recommend", "suggest",
    }
)


def tokenize_multilingual(text: str, *, drop_stopwords: bool = False) -> list[str]:
    """Tokenize Latin, Thai, CJK, Cyrillic, Arabic, and numeric keywords."""
    raw_tokens = _TOKEN_RE.findall((text or "").lower())
    out: list[str] = []
    for tok in raw_tokens:
        if drop_stopwords and tok in _QUERY_STOPWORDS:
            continue
        out.append(tok)
        # Add Thai/long-script 3-gram subwords so compound Thai phrases match cleanly
        if not tok.isascii() and len(tok) >= 4:
            for i in range(len(tok) - 2):
                out.append(tok[i : i + 3])
    return out


class SparseRetriever:
    """BM25Okapi sparse retriever (and PostgreSQL FTS delegation for very large catalogs)."""

    def __init__(self, repository: BaseRecommendationRepository | None = None) -> None:
        self.repository = repository

    def retrieve(
        self,
        query_text: str,
        *,
        candidates: list[UniversalEntity],
        website_id: str | None = None,
        top_k: int = 50,
    ) -> list[tuple[str, float]]:
        if not query_text.strip() or not candidates:
            return []

        # Strip stop words so filler phrases ("give me ... to make a ...") never falsely match catalog text
        query_tokens = tokenize_multilingual(query_text, drop_stopwords=True)
        if not query_tokens:
            return []

        # Only hit Postgres FTS for very large catalogs (> 2000); for smaller catalogs already in memory,
        # in-memory BM25 avoids an extra DB round-trip and respects stop-word filtering.
        if isinstance(self.repository, PostgresRepository) and len(candidates) > 2000:
            allowed_ids = {c.id for c in candidates}
            pg_hits = self.repository.fts_search(
                " ".join(query_tokens),
                allowed_ids=allowed_ids,
                website_id=website_id,
                top_k=top_k,
            )
            if pg_hits:
                return pg_hits

        corpus_tokens: list[list[str]] = []
        for ent in candidates:
            # Boost exact name, category, and tags gently by repeating title/category tokens
            doc_text = " ".join(
                filter(
                    None,
                    [
                        ent.name,
                        ent.name,
                        ent.category or "",
                        " ".join(ent.tags),
                        ent.semantic_text,
                    ],
                )
            )
            corpus_tokens.append(tokenize_multilingual(doc_text))

        bm25 = BM25Okapi(corpus_tokens)
        scores = bm25.get_scores(query_tokens)

        q_set = set(query_tokens)
        scored_pairs: list[tuple[str, float]] = []
        for idx, score in enumerate(scores):
            val = float(score)
            # Guard against BM25Okapi zero-IDF collapse on small filtered pools (N <= 2)
            if val <= 0.0 and len(candidates) <= 3:
                doc_set = set(corpus_tokens[idx])
                overlap = len(q_set & doc_set)
                if overlap > 0:
                    val = overlap / len(q_set)
            if val > 0.0:
                scored_pairs.append((candidates[idx].id, val))

        scored_pairs.sort(key=lambda x: x[1], reverse=True)
        return scored_pairs[:top_k]
