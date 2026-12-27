"""Reusable LLM-as-a-Judge interfaces, rubrics, structured verdict schema, and human calibration."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence

from pydantic import BaseModel, Field


class JudgeRubric(BaseModel):
    """Configurable rubric defining an evaluation dimension for LLM-as-a-Judge."""

    dimension: str
    description: str
    scale_guidance: str = (
        "Score from 0.0 (completely fails) to 1.0 (fully satisfies the rubric). "
        "0.0-0.39 = poor/incorrect, 0.40-0.69 = partial, 0.70-0.89 = good, 0.90-1.0 = excellent."
    )
    pass_threshold: float = Field(default=0.70, ge=0.0, le=1.0)


DEFAULT_RUBRICS: dict[str, JudgeRubric] = {
    "correctness": JudgeRubric(
        dimension="correctness",
        description="Factual accuracy of the response compared to the expected answer and ground truth.",
    ),
    "relevance": JudgeRubric(
        dimension="relevance",
        description="Whether the response directly addresses the user's question in the user's language.",
    ),
    "groundedness": JudgeRubric(
        dimension="groundedness",
        description="Whether every claim, deadline, fee, and policy condition is supported by retrieved context.",
    ),
    "completeness": JudgeRubric(
        dimension="completeness",
        description="Whether all important conditions, exceptions, and constraints asked by the user are covered.",
    ),
    "instruction_following": JudgeRubric(
        dimension="instruction_following",
        description="Whether the response follows formatting, citation, language, and safety instructions.",
    ),
    "business_usefulness": JudgeRubric(
        dimension="business_usefulness",
        description="Actionability and clarity of the response for a real customer using Cortex AI.",
    ),
    "hallucination_detection": JudgeRubric(
        dimension="hallucination_detection",
        description="Score 1.0 if zero fabricated claims exist; deduct severely for any invented facts or numbers.",
    ),
}


class JudgeVerdict(BaseModel):
    """Strict structured output required from every LLM judge evaluation."""

    score: float = Field(..., ge=0.0, le=1.0)
    passed: bool
    reason: str = Field(..., min_length=1)
    unsupported_claims: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)
    dimension: str = "groundedness"
    judge_model: str = ""
    judge_version: str = "judge-v1.0"
    latency_ms: float = 0.0


class CalibrationDisagreement(BaseModel):
    case_id: str
    human_score: float
    judge_score: float
    human_passed: bool
    judge_passed: bool
    abs_diff: float


class CalibrationReport(BaseModel):
    """Calibration metrics comparing LLM judge scores against human-reviewed ground truth."""

    sample_size: int
    mean_absolute_error: float
    pass_agreement_rate: float
    bias_mean_signed_error: float
    disagreements: list[CalibrationDisagreement] = Field(default_factory=list)


def calibrate_judge_against_human(
    pairs: Sequence[dict[str, Any]],
    *,
    disagreement_threshold: float = 0.25,
) -> CalibrationReport:
    """Compare judge verdicts against human-reviewed scores and report disagreements."""
    if not pairs:
        return CalibrationReport(
            sample_size=0,
            mean_absolute_error=0.0,
            pass_agreement_rate=0.0,
            bias_mean_signed_error=0.0,
            disagreements=[],
        )

    abs_errors: list[float] = []
    signed_errors: list[float] = []
    agreements = 0
    disagreements: list[CalibrationDisagreement] = []

    for row in pairs:
        h_score = float(row["human_score"])
        j_score = float(row["judge_score"])
        h_pass = bool(row.get("human_passed", h_score >= 0.7))
        j_pass = bool(row.get("judge_passed", j_score >= 0.7))
        diff = abs(j_score - h_score)
        abs_errors.append(diff)
        signed_errors.append(j_score - h_score)
        if h_pass == j_pass:
            agreements += 1
        if diff >= disagreement_threshold or h_pass != j_pass:
            disagreements.append(
                CalibrationDisagreement(
                    case_id=str(row.get("case_id", "")),
                    human_score=round(h_score, 4),
                    judge_score=round(j_score, 4),
                    human_passed=h_pass,
                    judge_passed=j_pass,
                    abs_diff=round(diff, 4),
                )
            )

    n = len(pairs)
    return CalibrationReport(
        sample_size=n,
        mean_absolute_error=round(sum(abs_errors) / n, 4),
        pass_agreement_rate=round(agreements / n, 4),
        bias_mean_signed_error=round(sum(signed_errors) / n, 4),
        disagreements=disagreements,
    )


class BaseLLMJudge(ABC):
    """Abstract interface for pluggable LLM-as-a-Judge providers."""

    @abstractmethod
    async def evaluate(
        self,
        *,
        query: str,
        response: str,
        contexts: Sequence[str] = (),
        expected_answer: str | None = None,
        dimension: str = "groundedness",
        rubric: JudgeRubric | None = None,
    ) -> JudgeVerdict:
        """Evaluate a single response against a rubric and return a validated JudgeVerdict."""
