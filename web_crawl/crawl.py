"""Backwards-compatible entrypoint delegating to main.py."""

from __future__ import annotations

from .main import main

if __name__ == "__main__":
    raise SystemExit(main())
