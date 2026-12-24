"""Hybrid retrieval components: strict metadata filter, dense, sparse BM25, and RRF fusion."""

from web_crawl.recommendation.retrieval.dense_retriever import DenseRetriever
from web_crawl.recommendation.retrieval.fusion import FusedCandidate, reciprocal_rank_fusion
from web_crawl.recommendation.retrieval.metadata_filter import apply_hard_filters, entity_matches_filter
from web_crawl.recommendation.retrieval.sparse_retriever import SparseRetriever

__all__ = [
    "DenseRetriever",
    "FusedCandidate",
    "SparseRetriever",
    "apply_hard_filters",
    "entity_matches_filter",
    "reciprocal_rank_fusion",
]
