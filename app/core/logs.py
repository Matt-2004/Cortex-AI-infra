"""
logs.py: the "cortex" logger. It has its own handler, so the app's INFO lines show next to
uvicorn's without turning on every library's INFO logging (httpx logs each request).
"""

import logging

from app.core.config import LOG_LEVEL

log = logging.getLogger("cortex")
if not log.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(levelname)s:     %(name)s  %(message)s"))
    log.addHandler(_handler)
    log.setLevel(getattr(logging, LOG_LEVEL, logging.INFO))
    log.propagate = False
