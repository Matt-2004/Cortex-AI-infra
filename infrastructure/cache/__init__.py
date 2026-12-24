"""Centralized, reusable asynchronous Redis caching infrastructure for Cortex AI."""

from .client import RedisClientConfig, RedisConnectionManager
from .keys import CacheKeyBuilder, compute_fingerprint
from .locks import DistributedLock, SingleFlight
from .metrics import CacheMetrics, get_request_id, log_cache_event, reset_request_id, set_request_id
from .policies import (
    DEFAULT_CACHE_POLICIES,
    CachePolicy,
    CachePolicyRegistry,
    apply_ttl_jitter,
    validate_redis_settings,
)
from .serializers import (
    CACHE_MISS,
    CacheSerializer,
    CompressedBinarySerializer,
    DeserializedEnvelope,
    JsonEnvelopeSerializer,
    PayloadTooLargeError,
    SerializationError,
)
from .service import CacheEntry, CacheService, ComputeResult

__all__ = [
    "CACHE_MISS",
    "DEFAULT_CACHE_POLICIES",
    "CacheEntry",
    "CacheKeyBuilder",
    "CacheMetrics",
    "CachePolicy",
    "CachePolicyRegistry",
    "CacheSerializer",
    "CacheService",
    "CompressedBinarySerializer",
    "ComputeResult",
    "DeserializedEnvelope",
    "DistributedLock",
    "JsonEnvelopeSerializer",
    "PayloadTooLargeError",
    "RedisClientConfig",
    "RedisConnectionManager",
    "SerializationError",
    "SingleFlight",
    "apply_ttl_jitter",
    "compute_fingerprint",
    "get_request_id",
    "log_cache_event",
    "reset_request_id",
    "set_request_id",
    "validate_redis_settings",
]
