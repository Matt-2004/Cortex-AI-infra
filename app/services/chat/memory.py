"""
memory.py: organization-scoped in-memory conversation store for query rewriting and follow-up answers.

RECEIVES  organization_id, optional session_id, and user/assistant turns
RETURNS
  get_context(org, session_id, fallback_history, limit)  [{"role", "content"}, ...] oldest first
  save_turn(org, question, answer, session_id, ...)      stores the latest exchange (bounded + TTL)
  clear(org, session_id)                                 clears one session, one org, or all memory
"""

from collections import OrderedDict
import time

from app.core.config import MEMORY_MAX_SESSIONS, MEMORY_MAX_TURNS, MEMORY_TTL_SECONDS

# Keyed by (organization_id, session_key) so conversation memory is strictly isolated per tenant.
_sessions: OrderedDict[tuple[str, str], dict] = OrderedDict()


def _key(organization_id: str, session_id: str | None) -> tuple[str, str]:
    clean_session = (session_id or "").strip() or "default"
    return (str(organization_id), clean_session)


def _normalize_turns(history: list | None) -> list[dict]:
    if not history:
        return []
    turns = []
    for turn in history:
        role = turn.get("role") if isinstance(turn, dict) else getattr(turn, "role", None)
        content = turn.get("content") if isinstance(turn, dict) else getattr(turn, "content", None)
        if role in ("user", "assistant") and content and str(content).strip():
            turns.append({"role": role, "content": str(content).strip()[:4000]})
    return turns


def _prune(now: float) -> None:
    if MEMORY_TTL_SECONDS > 0:
        expired = [k for k, v in _sessions.items() if now - v["updated_at"] > MEMORY_TTL_SECONDS]
        for k in expired:
            _sessions.pop(k, None)
    while len(_sessions) > MEMORY_MAX_SESSIONS:
        _sessions.popitem(last=False)


def get_context(
    organization_id: str,
    session_id: str | None = None,
    fallback_history: list | None = None,
    limit: int = 6,
) -> list[dict]:
    now = time.monotonic()
    _prune(now)
    fallback = _normalize_turns(fallback_history)

    # If the caller did not specify a session_id but explicitly passed conversation history,
    # respect that request's history so separate stateless tabs don't collide or duplicate turns.
    if not (session_id or "").strip() and fallback:
        return fallback[-limit:] if limit > 0 else []

    key = _key(organization_id, session_id)
    entry = _sessions.get(key)
    if entry and entry["turns"]:
        _sessions.move_to_end(key)
        return list(entry["turns"][-limit:]) if limit > 0 else []

    return fallback[-limit:] if (fallback and limit > 0) else []


def save_turn(
    organization_id: str,
    question: str,
    answer: str,
    session_id: str | None = None,
    seed_history: list | None = None,
) -> None:
    q = (question or "").strip()
    a = (answer or "").strip()
    if not q or not a:
        return

    now = time.monotonic()
    _prune(now)
    key = _key(organization_id, session_id)
    entry = _sessions.get(key)
    if entry is None:
        turns = _normalize_turns(seed_history)
        entry = {"turns": turns, "updated_at": now}
        _sessions[key] = entry

    entry["turns"].append({"role": "user", "content": q[:4000]})
    entry["turns"].append({"role": "assistant", "content": a[:4000]})
    if MEMORY_MAX_TURNS > 0 and len(entry["turns"]) > MEMORY_MAX_TURNS:
        entry["turns"] = entry["turns"][-MEMORY_MAX_TURNS:]
    entry["updated_at"] = now
    _sessions.move_to_end(key)
    _prune(now)


def clear(organization_id: str | None = None, session_id: str | None = None) -> None:
    if organization_id is None:
        _sessions.clear()
        return
    if session_id is not None:
        _sessions.pop(_key(organization_id, session_id), None)
        return
    org = str(organization_id)
    for k in [k for k in _sessions if k[0] == org]:
        _sessions.pop(k, None)
