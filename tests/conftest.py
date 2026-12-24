"""Shared test fixtures, full-featured async FakeRedisClient, stubs, and test app builder."""

from __future__ import annotations

import fnmatch
import time
from pathlib import Path
from typing import Any

import numpy as np

from intent_classification import DEFAULT_LABELS, IntentClassifierConfig, IntentClassifierPipeline


class _FakePipeline:
    def __init__(self, client: FakeRedisClient) -> None:
        self._client = client
        self._ops: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    def get(self, key: str) -> _FakePipeline:
        self._ops.append(("get", (key,), {}))
        return self

    def ttl(self, key: str) -> _FakePipeline:
        self._ops.append(("ttl", (key,), {}))
        return self

    def set(self, key: str, value: Any, **kwargs: Any) -> _FakePipeline:
        self._ops.append(("set", (key, value), kwargs))
        return self

    async def execute(self) -> list[Any]:
        results = []
        for method, args, kwargs in self._ops:
            fn = getattr(self._client, method)
            results.append(await fn(*args, **kwargs))
        self._ops.clear()
        return results

    async def __aenter__(self) -> _FakePipeline:
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        return None


class FakeRedisClient:
    """In-memory async Redis double supporting TTL expiration, NX/PX/EX, MGET, SCAN, pipeline, Lua eval, and fault injection."""

    def __init__(self, *, fail_all: bool = False, latency_s: float = 0.0) -> None:
        self.store: dict[str, Any] = {}
        self.expires_at: dict[str, float | None] = {}
        self.fail_all = fail_all
        self.latency_s = latency_s
        self.closed = False
        self.command_log: list[str] = []

    def _check_fail(self) -> None:
        if self.fail_all:
            raise ConnectionError("Simulated Redis outage")

    def _purge_if_expired(self, key: str) -> None:
        exp = self.expires_at.get(key)
        if exp is not None and time.monotonic() >= exp:
            self.store.pop(key, None)
            self.expires_at.pop(key, None)

    async def _delay(self) -> None:
        if self.latency_s > 0:
            import asyncio

            await asyncio.sleep(self.latency_s)

    def pipeline(self, transaction: bool = False) -> _FakePipeline:
        return _FakePipeline(self)

    async def ping(self) -> bool:
        self.command_log.append("PING")
        await self._delay()
        self._check_fail()
        return True

    async def get(self, key: str) -> Any:
        self.command_log.append("GET")
        await self._delay()
        self._check_fail()
        self._purge_if_expired(key)
        return self.store.get(key)

    async def mget(self, keys: list[str]) -> list[Any]:
        self.command_log.append("MGET")
        await self._delay()
        self._check_fail()
        out = []
        for k in keys:
            self._purge_if_expired(k)
            out.append(self.store.get(k))
        return out

    async def set(
        self,
        key: str,
        value: Any,
        *,
        ex: int | None = None,
        px: int | None = None,
        nx: bool = False,
    ) -> bool:
        self.command_log.append("SET")
        await self._delay()
        self._check_fail()
        self._purge_if_expired(key)
        if nx and key in self.store:
            return False
        self.store[key] = value
        if px is not None:
            self.expires_at[key] = time.monotonic() + (px / 1000.0)
        elif ex is not None:
            self.expires_at[key] = time.monotonic() + float(ex)
        else:
            self.expires_at[key] = None
        return True

    async def pexpire(self, key: str, ttl_ms: int) -> int:
        self.command_log.append("PEXPIRE")
        await self._delay()
        self._check_fail()
        self._purge_if_expired(key)
        if key not in self.store:
            return 0
        self.expires_at[key] = time.monotonic() + (ttl_ms / 1000.0)
        return 1

    async def ttl(self, key: str) -> int:
        self.command_log.append("TTL")
        await self._delay()
        self._check_fail()
        self._purge_if_expired(key)
        if key not in self.store:
            return -2
        exp = self.expires_at.get(key)
        if exp is None:
            return -1
        return max(0, int(round(exp - time.monotonic())))

    async def exists(self, key: str) -> int:
        self.command_log.append("EXISTS")
        await self._delay()
        self._check_fail()
        self._purge_if_expired(key)
        return 1 if key in self.store else 0

    async def delete(self, *keys: str) -> int:
        self.command_log.append("DEL")
        await self._delay()
        self._check_fail()
        removed = 0
        for key in keys:
            self._purge_if_expired(key)
            if key in self.store:
                self.store.pop(key, None)
                self.expires_at.pop(key, None)
                removed += 1
        return removed

    async def unlink(self, *keys: str) -> int:
        self.command_log.append("UNLINK")
        return await self.delete(*keys)

    async def scan(self, cursor: int = 0, match: str | None = None, count: int = 100) -> tuple[int, list[str]]:
        self.command_log.append("SCAN")
        await self._delay()
        self._check_fail()
        for k in list(self.store.keys()):
            self._purge_if_expired(k)
        matched = [
            k for k in self.store.keys()
            if match is None or fnmatch.fnmatchcase(k, match)
        ]
        return 0, matched

    async def scan_iter(self, match: str | None = None, count: int = 100):
        self.command_log.append("SCAN")
        await self._delay()
        self._check_fail()
        for k in list(self.store.keys()):
            self._purge_if_expired(k)
        for k in list(self.store.keys()):
            if match is None or fnmatch.fnmatchcase(k, match):
                yield k

    async def eval(self, script: str, numkeys: int, *keys_and_args: Any) -> int:
        """Emulate atomic Lua lock release & extend scripts."""
        self.command_log.append("EVAL")
        await self._delay()
        self._check_fail()
        key = keys_and_args[0]
        token = keys_and_args[1]
        self._purge_if_expired(key)
        current = self.store.get(key)
        if isinstance(current, bytes):
            current = current.decode("utf-8", errors="ignore")
        if current != token:
            return 0
        if "DEL" in script:
            self.store.pop(key, None)
            self.expires_at.pop(key, None)
            return 1
        if "PEXPIRE" in script:
            ttl_ms = int(keys_and_args[2])
            self.expires_at[key] = time.monotonic() + (ttl_ms / 1000.0)
            return 1
        return 0

    async def info(self, section: str | None = None) -> dict[str, Any]:
        self._check_fail()
        approx_bytes = sum(
            len(k.encode("utf-8")) + (len(v) if isinstance(v, (bytes, bytearray)) else len(str(v).encode("utf-8")))
            for k, v in self.store.items()
        )
        return {
            "used_memory": approx_bytes,
            "used_memory_human": f"{approx_bytes / 1024:.2f}K",
            "maxmemory": 536870912,
            "evicted_keys": 0,
            "keyspace_hits": 0,
            "keyspace_misses": 0,
        }

    async def aclose(self) -> None:
        self.closed = True


class StubIntentModel:
    """Deterministic stub for KerasIntentModel preserving exact trained label mapping."""

    def __init__(
        self,
        *,
        probs_by_substring: dict[str, list[float]] | None = None,
        default_probs: list[float] | None = None,
        fail_on_load: bool = False,
        fail_on_predict: bool = False,
        predict_delay_s: float = 0.0,
    ) -> None:
        self.labels = list(DEFAULT_LABELS)
        self.probs_by_substring = probs_by_substring or {}
        self.default_probs = default_probs or [0.92, 0.04, 0.04]
        self.fail_on_load = fail_on_load
        self.fail_on_predict = fail_on_predict
        self.predict_delay_s = predict_delay_s
        self.is_loaded = False
        self.load_calls = 0
        self.predict_calls = 0
        self.unloaded = False

    def load(self) -> None:
        self.load_calls += 1
        if self.fail_on_load:
            raise RuntimeError("Simulated Keras load failure")
        self.is_loaded = True

    def predict_probs(self, text: str) -> tuple[np.ndarray, float]:
        self.predict_calls += 1
        if self.predict_delay_s > 0:
            time.sleep(self.predict_delay_s)
        if self.fail_on_predict:
            raise RuntimeError("Simulated TF inference crash")
        low = text.lower()
        for needle, probs in self.probs_by_substring.items():
            if needle in low:
                return np.array(probs, dtype=np.float32), 0.95
        return np.array(self.default_probs, dtype=np.float32), 0.95

    def extract_penultimate(self, texts: list[str]) -> np.ndarray:
        return np.ones((len(texts), 8), dtype=np.float32) / np.sqrt(8.0)

    def unload(self) -> None:
        self.is_loaded = False
        self.unloaded = True


class StubSemanticMatcher:
    def __init__(
        self,
        *,
        probs_by_substring: dict[str, list[float]] | None = None,
        default_probs: list[float] | None = None,
        max_sim: float = 0.85,
    ) -> None:
        self.labels = list(DEFAULT_LABELS)
        self.probs_by_substring = probs_by_substring or {}
        self.default_probs = default_probs or [0.93, 0.04, 0.03]
        self.max_sim = max_sim
        self.using_voyage = True
        self.initialized = False
        self.closed = False

    def initialize(self) -> None:
        self.initialized = True

    def score(self, text: str) -> tuple[np.ndarray, float]:
        low = text.lower()
        for needle, probs in self.probs_by_substring.items():
            if needle in low:
                return np.array(probs, dtype=np.float32), self.max_sim
        return np.array(self.default_probs, dtype=np.float32), self.max_sim

    def close(self) -> None:
        self.closed = True


class StubLLMFallback:
    def __init__(
        self,
        *,
        response: dict[str, Any] | None = None,
        configured: bool = True,
    ) -> None:
        self.labels = list(DEFAULT_LABELS)
        self.is_configured = configured
        self.calls = 0
        self.response = response or {
            "can_solve": True,
            "intent": "recommendation system",
            "confidence": 0.91,
            "guidance_message": None,
        }

    def resolve(self, ctx: dict[str, Any], fusion_res: dict[str, Any]) -> dict[str, Any]:
        self.calls += 1
        return dict(self.response)


def build_test_app(
    *,
    intent_pipeline: IntentClassifierPipeline | None = None,
    crawl_pipeline_factory: Any = None,
    website_crawler: Any = None,
    fake_redis: FakeRedisClient | None = None,
    allow_private_networks: bool = False,
    resolve_dns: bool = False,
    ai_handlers: dict[str, Any] | None = None,
    preload_intent: bool = True,
    preload_recommendation: bool = True,
    preload_website_ingestion: bool = True,
):
    from app.lifespan import AppContainer
    from app.main import create_app
    from app.repositories.cache import build_cache_service
    from app.services.ai_service import AIService
    from app.services.crawl_service import CrawlService
    from app.services.intent_service import IntentService
    from app.services.recommendation_service import RecommendationService
    from app.services.website_ingestion_service import WebsiteIngestionService
    from web_crawl.recommendation.config import EmbeddingConfig, RecommendationConfig, RerankerConfig
    from web_crawl.recommendation.pipeline import RecommendationPipeline
    from website_ingestion import InMemoryIngestionStore, SharedEmbeddingService

    cache = (
        build_cache_service(redis_client=fake_redis, environment="test", jitter_ratio=0.0)
        if fake_redis is not None
        else build_cache_service(enabled=False, redis_url="", environment="test")
    )
    if intent_pipeline is None:
        model = StubIntentModel()
        sem = StubSemanticMatcher()
        llm = StubLLMFallback()
        intent_pipeline = IntentClassifierPipeline(
            IntentClassifierConfig(confidence_threshold=0.80, model_version="intent-v1"),
            model=model,
            semantic_matcher=sem,
            llm_fallback=llm,
        )
    if preload_intent and not intent_pipeline.is_loaded:
        intent_pipeline.load()

    intent_service = IntentService(pipeline=intent_pipeline, cache=cache)

    shared_crawler = object() if crawl_pipeline_factory is not None else None
    crawl_service = CrawlService(
        cache=cache,
        allow_private_networks=allow_private_networks,
        pipeline_factory=crawl_pipeline_factory,
        shared_crawler=shared_crawler,
    )

    rec_cfg = RecommendationConfig(
        embedding=EmbeddingConfig(backend="hash", cache_path=None),
        reranker=RerankerConfig(backend="lexical"),
    )
    rec_pipeline = RecommendationPipeline(rec_cfg) if preload_recommendation else None
    recommendation_service = RecommendationService(
        pipeline=rec_pipeline,
        rec_config=rec_cfg,
        cache=cache,
        bootstrap_data_path=None,
    )

    ingestion_embeddings = SharedEmbeddingService(
        backend="hash",
        dimension=rec_cfg.embedding.output_dimension,
        cache=cache,
    )
    if preload_website_ingestion:
        ingestion_embeddings.load()
    website_ingestion_service = WebsiteIngestionService(
        recommendation_service=recommendation_service,
        cache=cache,
        store=InMemoryIngestionStore(),
        embedding_service=ingestion_embeddings,
        crawler=website_crawler,
        allow_private_networks=allow_private_networks,
        resolve_dns=resolve_dns,
    )
    if preload_website_ingestion:
        website_ingestion_service._ready = True

    ai_service = AIService(
        intent_service=intent_service,
        crawl_service=crawl_service,
        recommendation_service=recommendation_service,
        website_ingestion_service=website_ingestion_service,
        handlers=ai_handlers,
    )
    container = AppContainer(
        cache=cache,
        intent_service=intent_service,
        crawl_service=crawl_service,
        recommendation_service=recommendation_service,
        website_ingestion_service=website_ingestion_service,
        ai_service=ai_service,
    )
    return create_app(container=container), container


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent
