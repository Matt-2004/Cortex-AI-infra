"""Storage utilities separating raw crawl artifacts from processed business JSON output."""

from __future__ import annotations

import base64
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def to_jsonable(value: Any) -> Any:
    """Safely convert Crawl4AI/Pydantic/bytes objects to JSON-serializable Python types."""
    if value is None:
        return None
    if hasattr(value, "model_dump"):
        return to_jsonable(value.model_dump(mode="python"))
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, bytes):
        return base64.b64encode(value).decode("ascii")
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(v) for v in value]
    return str(value)


def serialize_raw_crawl_result(result: Any) -> dict[str, Any]:
    """Serialize a full Crawl4AI CrawlResult for optional raw debugging output."""
    data = to_jsonable(result)
    if not isinstance(data, dict):
        data = {"raw": data}
    data["markdown"] = to_jsonable(getattr(result, "markdown", None))
    data["fit_markdown"] = getattr(result, "fit_markdown", None)
    data["crawled_at"] = datetime.now(timezone.utc).isoformat()
    return data


def save_json(
    data: Any,
    path: Path | str,
    *,
    compact: bool = False,
) -> tuple[Path, int]:
    """Write validated UTF-8 JSON to disk and return (resolved_path, byte_size)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if compact:
        serialized = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    else:
        serialized = json.dumps(data, indent=2, ensure_ascii=False)
    out_path.write_text(serialized + "\n", encoding="utf-8")
    return out_path.resolve(), len(serialized.encode("utf-8"))


def save_processed_output(
    processed_data: dict[str, Any],
    path: Path | str,
    *,
    compact: bool = False,
) -> tuple[Path, int]:
    """Persist processed, LLM-ready business data JSON."""
    return save_json(processed_data, path, compact=compact)


def save_raw_output(
    raw_data: Any,
    path: Path | str,
) -> tuple[Path, int]:
    """Persist raw crawl output separately from processed business data."""
    return save_json(raw_data, path, compact=False)
