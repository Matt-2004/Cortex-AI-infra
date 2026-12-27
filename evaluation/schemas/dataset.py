"""Versioned evaluation dataset schemas, loader, deduplication, and leakage validation."""

from __future__ import annotations

import hashlib
import json
import re
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class EvalComponent(StrEnum):
    INTENT = "intent"
    CRAWLING = "crawling"
    RETRIEVAL = "retrieval"
    RAG = "rag"
    RECOMMENDATION = "recommendation"
    AGENTIC = "agentic"
    END_TO_END = "end_to_end"
    CACHE = "cache"
    PERFORMANCE = "performance"


class CaseSource(StrEnum):
    HUMAN_REVIEWED = "human_reviewed"
    SYNTHETIC = "synthetic"
    PRODUCTION_REDACTED = "production_redacted"
    FIXTURE = "fixture"


class CaseMetadata(BaseModel):
    """Provenance and slicing metadata for every evaluation example."""

    difficulty: str = "medium"
    source: CaseSource = CaseSource.SYNTHETIC
    dataset_version: str = "1.0.0"
    category: str | None = None
    language: str = "en"
    tags: list[str] = Field(default_factory=list)
    notes: str | None = None


class EvalCase(BaseModel):
    """Standardized evaluation case supporting all Cortex AI components."""

    id: str = Field(..., min_length=1, max_length=128)
    component: EvalComponent
    input: dict[str, Any] = Field(default_factory=dict)
    expected: dict[str, Any] = Field(default_factory=dict)
    metadata: CaseMetadata = Field(default_factory=CaseMetadata)

    def input_fingerprint(self) -> str:
        canonical = json.dumps(
            {"component": self.component.value, "input": self.input},
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


class DatasetManifest(BaseModel):
    """Versioned dataset wrapper separating human-verified ground truth from synthetic cases."""

    name: str
    component: EvalComponent
    version: str = "1.0.0"
    description: str = ""
    cases: list[EvalCase] = Field(default_factory=list)

    @property
    def source_breakdown(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for c in self.cases:
            k = c.metadata.source.value
            counts[k] = counts.get(k, 0) + 1
        return counts


class DatasetValidationResult(BaseModel):
    """Validation report catching schema errors, duplicates, and train/eval leakage."""

    valid: bool
    dataset_name: str
    dataset_version: str
    total_cases: int
    duplicate_ids: list[str] = Field(default_factory=list)
    duplicate_inputs: list[str] = Field(default_factory=list)
    leaked_case_ids: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def load_dataset(path: Path) -> DatasetManifest:
    """Load a `.json` manifest or `.jsonl` case stream into a validated `DatasetManifest`."""
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation dataset not found: {path}")

    if path.suffix.lower() == ".jsonl":
        cases: list[EvalCase] = []
        for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            stripped = line.strip()
            if not stripped:
                continue
            raw = json.loads(stripped)
            cases.append(EvalCase.model_validate(raw))
        component = cases[0].component if cases else EvalComponent.INTENT
        version = cases[0].metadata.dataset_version if cases else "1.0.0"
        return DatasetManifest(name=path.stem, component=component, version=version, cases=cases)

    raw_data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw_data, list):
        cases = [EvalCase.model_validate(item) for item in raw_data]
        component = cases[0].component if cases else EvalComponent.INTENT
        version = cases[0].metadata.dataset_version if cases else "1.0.0"
        return DatasetManifest(name=path.stem, component=component, version=version, cases=cases)
    return DatasetManifest.model_validate(raw_data)


def validate_dataset(
    manifest: DatasetManifest,
    *,
    training_texts: set[str] | None = None,
) -> DatasetValidationResult:
    """Validate dataset integrity: unique IDs, unique inputs, component consistency, and leakage check."""
    seen_ids: set[str] = set()
    seen_fps: dict[str, str] = {}
    dup_ids: list[str] = []
    dup_inputs: list[str] = []
    leaked_ids: list[str] = []
    errors: list[str] = []
    warnings: list[str] = []

    norm_training = {_normalize_text(t) for t in (training_texts or set()) if t and t.strip()}

    if not manifest.cases:
        errors.append("Dataset contains zero evaluation cases.")

    for case in manifest.cases:
        if case.id in seen_ids:
            dup_ids.append(case.id)
        seen_ids.add(case.id)

        if case.component != manifest.component:
            errors.append(
                f"Case '{case.id}' has component '{case.component.value}', expected '{manifest.component.value}'."
            )

        fp = case.input_fingerprint()
        if fp in seen_fps:
            dup_inputs.append(f"{case.id}=={seen_fps[fp]}")
        else:
            seen_fps[fp] = case.id

        # Check text leakage against training corpus (e.g., Intent_classifier/training_data.csv)
        query_text = str(case.input.get("query") or case.input.get("message") or "").strip()
        if norm_training and query_text and _normalize_text(query_text) in norm_training:
            leaked_ids.append(case.id)

    if dup_ids:
        errors.append(f"Duplicate case IDs detected: {dup_ids}")
    if dup_inputs:
        warnings.append(f"Duplicate input payloads detected: {dup_inputs}")
    if leaked_ids:
        errors.append(f"Data leakage detected against training set for cases: {leaked_ids}")

    sources = manifest.source_breakdown
    if sources.get(CaseSource.SYNTHETIC.value, 0) > 0 and sources.get(CaseSource.HUMAN_REVIEWED.value, 0) == 0:
        warnings.append(
            "Dataset contains synthetic starter cases only; add human_reviewed cases before production sign-off."
        )

    return DatasetValidationResult(
        valid=len(errors) == 0,
        dataset_name=manifest.name,
        dataset_version=manifest.version,
        total_cases=len(manifest.cases),
        duplicate_ids=dup_ids,
        duplicate_inputs=dup_inputs,
        leaked_case_ids=leaked_ids,
        warnings=warnings,
        errors=errors,
    )
