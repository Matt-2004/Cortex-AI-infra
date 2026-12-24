"""In-memory and SQLite-backed embedding cache keyed by (model, version, content_hash)."""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

import numpy as np


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class EmbeddingCache:
    """Two-tier cache (RAM + optional SQLite) preventing redundant embedding generation."""

    def __init__(self, db_path: Path | None = None) -> None:
        self._mem: dict[tuple[str, str, str], np.ndarray] = {}
        self._db_path = db_path
        if self._db_path is not None:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            self._init_db()

    def _init_db(self) -> None:
        assert self._db_path is not None
        with sqlite3.connect(self._db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS embedding_cache (
                    model_name TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    vector BLOB NOT NULL,
                    PRIMARY KEY (model_name, model_version, content_hash)
                )
                """
            )

    def get(self, model_name: str, model_version: str, content_hash: str) -> np.ndarray | None:
        key = (model_name, model_version, content_hash)
        if key in self._mem:
            return self._mem[key]
        if self._db_path is None:
            return None
        with sqlite3.connect(self._db_path) as conn:
            row = conn.execute(
                """
                SELECT dim, vector FROM embedding_cache
                WHERE model_name = ? AND model_version = ? AND content_hash = ?
                """,
                key,
            ).fetchone()
        if row is None:
            return None
        dim, blob = row
        vec = np.frombuffer(blob, dtype=np.float32).copy()
        if vec.shape[0] != dim:
            return None
        self._mem[key] = vec
        return vec

    def set_many(
        self,
        model_name: str,
        model_version: str,
        items: list[tuple[str, np.ndarray]],
    ) -> None:
        if not items:
            return
        rows = []
        for content_hash, vec in items:
            arr = np.asarray(vec, dtype=np.float32)
            self._mem[(model_name, model_version, content_hash)] = arr
            rows.append((model_name, model_version, content_hash, int(arr.shape[0]), arr.tobytes()))
        if self._db_path is not None:
            with sqlite3.connect(self._db_path) as conn:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO embedding_cache
                    (model_name, model_version, content_hash, dim, vector)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    rows,
                )

    def clear(self) -> None:
        self._mem.clear()
        if self._db_path is not None and self._db_path.exists():
            with sqlite3.connect(self._db_path) as conn:
                conn.execute("DELETE FROM embedding_cache")
