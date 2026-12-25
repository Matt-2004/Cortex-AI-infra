"""Unit tests for pure-Python pg8000 Postgres helper (SQL splitting and pgvector formatting)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from web_crawl.recommendation.storage.pg_driver import (
    _PgConnectionPool,
    format_pgvector,
    split_sql_statements,
)


def test_format_pgvector_handles_numpy_list_and_none() -> None:
    assert format_pgvector(None) is None
    assert format_pgvector(np.array([0.25, -0.5, 1.0], dtype=np.float32)) == "[0.250000,-0.500000,1.000000]"
    assert format_pgvector([1, 2]) == "[1.000000,2.000000]"


def test_split_sql_statements_preserves_dollar_quoted_do_blocks() -> None:
    root = Path(__file__).resolve().parents[2]
    for rel in (
        "web_crawl/recommendation/storage/migrations/001_initial_recommendation_schema.sql",
        "website_ingestion/migrations/002_universal_ingestion_schema.sql",
    ):
        sql = (root / rel).read_text(encoding="utf-8")
        stmts = split_sql_statements(sql)
        assert len(stmts) >= 5
        # First statement must keep the entire DO $$ ... $$ block intact
        assert stmts[0].startswith("DO $$")
        assert stmts[0].endswith("$$")
        assert "CREATE EXTENSION vector;" in stmts[0]
        # Remaining statements should be individual CREATE TABLE / CREATE INDEX statements
        assert all(not s.startswith("--") for s in stmts)


def test_pg_connection_pool_reuses_connections_and_discards_broken() -> None:
    created: list[object] = []

    class _FakeCursor:
        def __init__(self, conn) -> None:
            self.conn = conn
            self.rowcount = 1

        def execute(self, sql, params=None) -> None:
            self.conn.executed.append(sql)

        def fetchone(self):
            return (1,)

        def fetchall(self):
            return [(1,)]

        def close(self) -> None:
            return None

    class _FakeConn:
        def __init__(self, idx: int) -> None:
            self.idx = idx
            self.executed: list[str] = []
            self.commits = 0
            self.rollbacks = 0
            self.closed = False

        def cursor(self):
            return _FakeCursor(self)

        def commit(self) -> None:
            self.commits += 1

        def rollback(self) -> None:
            self.rollbacks += 1

        def close(self) -> None:
            self.closed = True

    def _make():
        c = _FakeConn(len(created))
        created.append(c)
        return c

    pool = _PgConnectionPool("postgresql://test", max_size=2, connector=_make)
    try:
        # 1. Sequential read-only calls reuse the EXACT same underlying connection (1 connect total)
        with pool.acquire() as c1:
            with c1.cursor() as cur:
                cur.execute("SELECT 1")
            raw_1 = c1._conn
        assert raw_1.rollbacks == 1  # cleaned up read tx so never idle-in-transaction

        with pool.acquire() as c2:
            with c2.cursor() as cur:
                cur.execute("SELECT 2")
            c2.commit()
            raw_2 = c2._conn
        assert raw_2 is raw_1
        assert len(created) == 1
        assert raw_2.rollbacks == 1  # commit already closed tx, so no extra rollback

        # 2. Broken connection on socket error is closed and NOT returned to the pool
        try:
            with pool.acquire() as c3:
                raise ConnectionResetError("socket dropped")
        except ConnectionResetError:
            pass
        assert raw_1.closed is True

        # 3. Next acquire transparently opens a fresh connection
        with pool.acquire() as c4:
            assert c4._conn is not raw_1
        assert len(created) == 2
    finally:
        pool.close()
        assert created[1].closed is True
