"""Pure-Python PostgreSQL connection pool using `pg8000` (zero C `libpq` dependency).

Why pg8000 instead of psycopg/libpq:
On Linux x86_64 containers running TensorFlow (which links BoringSSL internally),
loading libpq (either `psycopg-binary` or system `libpq5`) and opening a TLS Postgres
connection causes OpenSSL/BoringSSL allocator corruption (`free(): invalid pointer` / SIGABRT).
`pg8000` speaks the PostgreSQL wire protocol in pure Python over CPython's built-in `ssl`
module, completely eliminating any C-library conflict.

Connection reuse:
`connect_pg(dsn)` checks out a persistent TLS connection from a bounded per-DSN thread-safe
pool and returns it on context exit, avoiding repeated 300-500ms TCP + TLS handshakes on
every query.
"""

from __future__ import annotations

import logging
import ssl
import threading
import time
from collections import deque
from typing import Any, Callable
from urllib.parse import parse_qs, unquote, urlsplit

logger = logging.getLogger("cortex.pg_driver")


class _PgCursorWrapper:
    """Thin DB-API cursor wrapper supporting `with conn.cursor() as cur:`."""

    def __init__(self, cursor: Any, on_execute: Callable[[], None] | None = None) -> None:
        self._cur = cursor
        self._on_execute = on_execute

    def __enter__(self) -> _PgCursorWrapper:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def execute(self, sql: str, params: Any = None) -> _PgCursorWrapper:
        if self._on_execute is not None:
            self._on_execute()
        if params is None:
            self._cur.execute(sql)
        else:
            self._cur.execute(sql, params)
        return self

    def fetchone(self) -> Any:
        return self._cur.fetchone()

    def fetchall(self) -> list[Any]:
        return list(self._cur.fetchall())

    @property
    def rowcount(self) -> int:
        return int(self._cur.rowcount or 0)

    def close(self) -> None:
        try:
            self._cur.close()
        except Exception:
            pass


class _PgConnectionWrapper:
    """Pooled DB-API connection handle that returns its raw socket to the pool on exit."""

    def __init__(self, conn: Any, pool: _PgConnectionPool | None = None) -> None:
        self._conn = conn
        self._pool = pool
        self._dirty = False
        self._broken = False
        self._released = False

    def _mark_dirty(self) -> None:
        self._dirty = True

    def __enter__(self) -> _PgConnectionWrapper:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            self._broken = True
            is_transport_err = issubclass(exc_type, (OSError, TimeoutError, EOFError)) or any(
                tok in exc_type.__name__.lower()
                for tok in ("interface", "operational", "socket", "ssl", "eof", "broken", "timeout", "connection")
            )
            try:
                self._conn.rollback()
                if not is_transport_err:
                    self._broken = False
                    self._dirty = False
            except Exception:
                self._broken = True
        self.close()

    def cursor(self) -> _PgCursorWrapper:
        return _PgCursorWrapper(self._conn.cursor(), on_execute=self._mark_dirty)

    def commit(self) -> None:
        try:
            self._conn.commit()
            self._dirty = False
        except Exception:
            self._broken = True
            raise

    def rollback(self) -> None:
        try:
            self._conn.rollback()
            self._dirty = False
        except Exception:
            self._broken = True
            raise

    def close(self) -> None:
        if self._released:
            return
        self._released = True

        # Ensure pooled connections never stay `idle in transaction`
        if not self._broken and self._dirty:
            try:
                self._conn.rollback()
                self._dirty = False
            except Exception:
                self._broken = True

        if self._pool is not None:
            self._pool.release(self._conn, broken=self._broken)
        else:
            _safe_close(self._conn)


def _safe_close(conn: Any) -> None:
    try:
        conn.close()
    except Exception:
        pass


def _build_ssl_context(sslmode: str) -> ssl.SSLContext | None:
    mode = (sslmode or "prefer").strip().lower()
    if mode in ("disable", "off", "false", "0"):
        return None
    if mode in ("verify-full", "verify-ca"):
        ctx = ssl.create_default_context()
        if mode == "verify-ca":
            ctx.check_hostname = False
        return ctx
    # Postgres `require` / `prefer` / `allow`: encrypt TLS without failing on managed DB CA chains
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


def _open_raw_pg8000(dsn: str, *, timeout: float = 15.0) -> Any:
    import pg8000.dbapi as pg8000

    parsed = urlsplit(dsn)
    query = parse_qs(parsed.query)
    sslmode = (query.get("sslmode") or ["prefer"])[0]
    ssl_context = _build_ssl_context(sslmode)

    return pg8000.connect(
        user=unquote(parsed.username or ""),
        password=unquote(parsed.password or ""),
        host=parsed.hostname or "localhost",
        port=int(parsed.port or 5432),
        database=unquote((parsed.path or "").lstrip("/")),
        ssl_context=ssl_context,
        timeout=timeout,
    )


class _PgConnectionPool:
    """Thread-safe bounded pool of persistent pg8000 connections for a single DSN."""

    def __init__(
        self,
        dsn: str,
        *,
        max_size: int = 6,
        max_idle_seconds: float = 240.0,
        ping_after_idle_seconds: float = 45.0,
        timeout: float = 15.0,
        connector: Callable[[], Any] | None = None,
    ) -> None:
        self.dsn = dsn
        self.max_size = max(1, int(max_size))
        self.max_idle_seconds = max(10.0, float(max_idle_seconds))
        self.ping_after_idle_seconds = max(5.0, float(ping_after_idle_seconds))
        self.timeout = float(timeout)
        self._connector = connector or (lambda: _open_raw_pg8000(dsn, timeout=timeout))

        self._cond = threading.Condition(threading.Lock())
        self._idle: deque[tuple[Any, float]] = deque()
        self._in_use: int = 0
        self._closed: bool = False

    def _ping(self, conn: Any) -> bool:
        try:
            cur = conn.cursor()
            try:
                cur.execute("SELECT 1")
                cur.fetchone()
            finally:
                cur.close()
            conn.rollback()
            return True
        except Exception:
            return False

    def acquire(self) -> _PgConnectionWrapper:
        deadline = time.monotonic() + self.timeout
        while True:
            candidate: tuple[Any, float] | None = None
            should_create = False

            with self._cond:
                if self._closed:
                    raise RuntimeError("PostgreSQL connection pool is closed.")

                now = time.monotonic()
                while self._idle:
                    conn, last_used = self._idle.pop()  # LIFO keeps hottest connection active
                    if (now - last_used) > self.max_idle_seconds:
                        _safe_close(conn)
                        continue
                    candidate = (conn, last_used)
                    self._in_use += 1
                    break

                if candidate is None:
                    if self._in_use < self.max_size:
                        self._in_use += 1
                        should_create = True
                    else:
                        remaining = deadline - now
                        if remaining <= 0:
                            raise TimeoutError("Timed out waiting for an available PostgreSQL connection.")
                        self._cond.wait(timeout=remaining)
                        continue

            if candidate is not None:
                conn, last_used = candidate
                # Only validate liveness if connection sat idle for a while (0 RTT on hot back-to-back calls)
                if (time.monotonic() - last_used) >= self.ping_after_idle_seconds:
                    if not self._ping(conn):
                        _safe_close(conn)
                        try:
                            conn = self._connector()
                        except Exception:
                            with self._cond:
                                self._in_use = max(0, self._in_use - 1)
                                self._cond.notify()
                            raise
                return _PgConnectionWrapper(conn, pool=self)

            if should_create:
                try:
                    conn = self._connector()
                except Exception:
                    with self._cond:
                        self._in_use = max(0, self._in_use - 1)
                        self._cond.notify()
                    raise
                return _PgConnectionWrapper(conn, pool=self)

    def release(self, conn: Any, *, broken: bool = False) -> None:
        with self._cond:
            self._in_use = max(0, self._in_use - 1)
            if broken or self._closed or len(self._idle) >= self.max_size:
                _safe_close(conn)
            else:
                self._idle.append((conn, time.monotonic()))
            self._cond.notify()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            while self._idle:
                conn, _ = self._idle.popleft()
                _safe_close(conn)
            self._cond.notify_all()


_POOLS_LOCK = threading.Lock()
_POOLS: dict[str, _PgConnectionPool] = {}


def _get_pool(dsn: str, *, timeout: float = 15.0) -> _PgConnectionPool:
    with _POOLS_LOCK:
        pool = _POOLS.get(dsn)
        if pool is None or pool._closed:
            pool = _PgConnectionPool(dsn, timeout=timeout)
            _POOLS[dsn] = pool
        return pool


def connect_pg(dsn: str, *, timeout: float = 15.0) -> _PgConnectionWrapper:
    """Check out a reusable pure-Python PostgreSQL connection for `dsn`."""
    return _get_pool(dsn, timeout=timeout).acquire()


def close_all_pg_pools() -> None:
    """Close all pooled pg8000 connections cleanly (called during FastAPI lifespan shutdown)."""
    with _POOLS_LOCK:
        pools = list(_POOLS.values())
        _POOLS.clear()
    for pool in pools:
        pool.close()


def format_pgvector(vec: Any) -> str | None:
    """Serialize a vector (`np.ndarray` or list of floats) to pgvector text literal `'[...]'`."""
    if vec is None:
        return None
    if isinstance(vec, str):
        return vec
    vals = vec.tolist() if hasattr(vec, "tolist") else list(vec)
    return "[" + ",".join(f"{float(x):.6f}" for x in vals) + "]"


def split_sql_statements(sql: str) -> list[str]:
    """Split a migration SQL script into individual statements while preserving `$$ ... $$` blocks."""
    statements: list[str] = []
    buf: list[str] = []
    in_single_quote = False
    in_dollar_block = False
    i = 0
    n = len(sql)

    while i < n:
        ch = sql[i]

        # Skip `-- ...` line comments outside quotes
        if not in_single_quote and not in_dollar_block and ch == "-" and i + 1 < n and sql[i + 1] == "-":
            newline = sql.find("\n", i)
            if newline == -1:
                break
            i = newline + 1
            continue

        # Toggle $$ dollar-quoted blocks (e.g. DO $$ BEGIN ... END $$;)
        if not in_single_quote and ch == "$" and i + 1 < n and sql[i + 1] == "$":
            in_dollar_block = not in_dollar_block
            buf.append("$$")
            i += 2
            continue

        # Toggle single-quoted strings
        if not in_dollar_block and ch == "'":
            buf.append(ch)
            if in_single_quote and i + 1 < n and sql[i + 1] == "'":
                buf.append("'")
                i += 2
                continue
            in_single_quote = not in_single_quote
            i += 1
            continue

        if not in_single_quote and not in_dollar_block and ch == ";":
            stmt = "".join(buf).strip()
            if stmt:
                statements.append(stmt)
            buf = []
            i += 1
            continue

        buf.append(ch)
        i += 1

    tail = "".join(buf).strip()
    if tail:
        statements.append(tail)
    return statements
