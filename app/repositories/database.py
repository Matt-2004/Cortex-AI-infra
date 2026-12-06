"""
database.py: the Postgres connection pool, created once and shared by the repositories.

The database is the Render Postgres in CORTEX_AI_DATABASE_URL, shared with the backend. pgvector values are
read and written as lists / numpy arrays (pgvector's asyncpg codec, set on every connection).

RETURNS
  pool()    asyncpg.Pool
  close()   closes the pool on shutdown
"""

import asyncpg
from pgvector.asyncpg import register_vector

from app.core import config

_pool: asyncpg.Pool | None = None


async def pool() -> asyncpg.Pool:
    global _pool
    if _pool is None:
        if not config.PG_DSN:
            raise RuntimeError("CORTEX_AI_DATABASE_URL is not set.")
        _pool = await asyncpg.create_pool(
            config.PG_DSN, min_size=1, max_size=5,
            init=register_vector,
            # a hosted database drops idle connections; don't keep them around long
            max_inactive_connection_lifetime=60,
        )
    return _pool


async def close() -> None:
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None
