"""Serialization utilities for Redis cache payloads (JSON default + optional binary)."""

from __future__ import annotations

import json
import zlib
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Protocol


class _CacheMissType:
    """Unique sentinel distinguishing a cache miss from cached None/False/0/[]."""

    def __repr__(self) -> str:
        return "CACHE_MISS"


CACHE_MISS = _CacheMissType()


class SerializationError(ValueError):
    """Raised when a value cannot be serialized or deserialized safely."""


class PayloadTooLargeError(ValueError):
    """Raised when a serialized cache payload exceeds the configured byte cap."""


@dataclass(slots=True)
class DeserializedEnvelope:
    value: Any
    cached_at: str | None = None


class CacheSerializer(Protocol):
    """Serializer interface for CacheService values."""

    is_binary: bool

    def dumps(self, value: Any, *, cached_at: str | None = None) -> bytes | str: ...

    def loads(self, raw: bytes | str) -> DeserializedEnvelope: ...


class JsonEnvelopeSerializer:
    """Default UTF-8 JSON serializer wrapping values in a compact envelope with `cached_at`."""

    is_binary: bool = False

    def dumps(self, value: Any, *, cached_at: str | None = None) -> str:
        ts = cached_at or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        try:
            return json.dumps(
                {"__cortex_cache__": 1, "ts": ts, "v": value},
                ensure_ascii=False,
                separators=(",", ":"),
            )
        except (TypeError, ValueError) as exc:
            raise SerializationError(f"JSON serialization failed: {exc}") from exc

    def loads(self, raw: bytes | str) -> DeserializedEnvelope:
        try:
            text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)
            parsed = json.loads(text)
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError) as exc:
            raise SerializationError(f"JSON deserialization failed: {exc}") from exc

        if isinstance(parsed, dict) and parsed.get("__cortex_cache__") == 1 and "v" in parsed:
            return DeserializedEnvelope(value=parsed["v"], cached_at=parsed.get("ts"))
        return DeserializedEnvelope(value=parsed, cached_at=None)


class CompressedBinarySerializer:
    """Optional zlib-compressed JSON/bytes binary serializer for compact payloads."""

    is_binary: bool = True
    _MAGIC_JSON = b"CXJ1"
    _MAGIC_RAW = b"CXB1"

    def __init__(self, *, compression_level: int = 6) -> None:
        self.compression_level = compression_level

    def dumps(self, value: Any, *, cached_at: str | None = None) -> bytes:
        ts = (cached_at or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")).encode("ascii")
        try:
            if isinstance(value, (bytes, bytearray)):
                header = len(ts).to_bytes(2, "big") + ts
                body = zlib.compress(bytes(value), level=self.compression_level)
                return self._MAGIC_RAW + header + body
            encoded = json.dumps(
                {"__cortex_cache__": 1, "ts": ts.decode("ascii"), "v": value},
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
            return self._MAGIC_JSON + zlib.compress(encoded, level=self.compression_level)
        except Exception as exc:
            raise SerializationError(f"Binary serialization failed: {exc}") from exc

    def loads(self, raw: bytes | str) -> DeserializedEnvelope:
        if isinstance(raw, str):
            raw_bytes = raw.encode("latin-1")
        else:
            raw_bytes = bytes(raw)

        try:
            if raw_bytes.startswith(self._MAGIC_RAW):
                ts_len = int.from_bytes(raw_bytes[4:6], "big")
                ts = raw_bytes[6 : 6 + ts_len].decode("ascii")
                payload = zlib.decompress(raw_bytes[6 + ts_len :])
                return DeserializedEnvelope(value=payload, cached_at=ts)
            if raw_bytes.startswith(self._MAGIC_JSON):
                decompressed = zlib.decompress(raw_bytes[4:]).decode("utf-8")
                parsed = json.loads(decompressed)
                if isinstance(parsed, dict) and parsed.get("__cortex_cache__") == 1 and "v" in parsed:
                    return DeserializedEnvelope(value=parsed["v"], cached_at=parsed.get("ts"))
                return DeserializedEnvelope(value=parsed, cached_at=None)
            raise SerializationError("Unrecognized binary cache payload header.")
        except SerializationError:
            raise
        except Exception as exc:
            raise SerializationError(f"Binary deserialization failed: {exc}") from exc


def encoded_byte_size(encoded: bytes | str) -> int:
    if isinstance(encoded, (bytes, bytearray)):
        return len(encoded)
    return len(encoded.encode("utf-8"))
