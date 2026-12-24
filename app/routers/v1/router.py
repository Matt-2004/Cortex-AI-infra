"""Aggregates all /api/v1 routers."""

from __future__ import annotations

from fastapi import APIRouter

from app.routers.v1 import ai, crawl, intent, jobs, recommendations, websites

router = APIRouter(prefix="/api/v1")
router.include_router(intent.router)
router.include_router(crawl.router)
router.include_router(websites.router)
router.include_router(jobs.router)
router.include_router(recommendations.router)
router.include_router(ai.router)
