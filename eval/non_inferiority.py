"""One-sided statistical non-inferiority test gating cheap-path deployment."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, Field

_Z_95_ONE_SIDED = 1.6448536269514722


class NonInferiorityResult(BaseModel):
    """Result of a one-sided non-inferiority test between cheap/router and expensive path."""

    group: str
    n: int = Field(ge=0)
    candidate_name: str
    reference_name: str
    candidate_accuracy: float = Field(ge=0.0, le=1.0)
    reference_accuracy: float = Field(ge=0.0, le=1.0)
    diff: float
    margin_delta: float = Field(gt=0.0)
    ci_lower_95: float
    z_score: float
    p_value: float = Field(ge=0.0, le=1.0)
    passed: bool
    verdict: Literal["APPROVED", "REJECTED"]


def _normal_sf(z: float) -> float:
    """Survival function (1 - Phi(z)) for the standard normal distribution."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def run_non_inferiority_test(
    *,
    group: str,
    candidate_correct: int,
    reference_correct: int,
    n: int,
    margin_delta: float = 0.02,
    min_n: int = 10,
    candidate_name: str = "cheap_path",
    reference_name: str = "expensive_path",
) -> NonInferiorityResult:
    """Run one-sided non-inferiority test: H0: p_cand - p_ref <= -delta vs H1: > -delta.

    A candidate path is APPROVED only when sample size ``n >= min_n`` and the
    95% one-sided lower confidence bound of ``(p_cand - p_ref)`` strictly exceeds ``-delta``.
    """
    if n <= 0:
        return NonInferiorityResult(
            group=group,
            n=0,
            candidate_name=candidate_name,
            reference_name=reference_name,
            candidate_accuracy=0.0,
            reference_accuracy=0.0,
            diff=0.0,
            margin_delta=margin_delta,
            ci_lower_95=-1.0,
            z_score=0.0,
            p_value=1.0,
            passed=False,
            verdict="REJECTED",
        )

    p_cand = max(0.0, min(1.0, candidate_correct / n))
    p_ref = max(0.0, min(1.0, reference_correct / n))
    diff = p_cand - p_ref

    # Agresti-Caffo continuity-stabilized standard error for proportions
    se = math.sqrt((p_cand * (1.0 - p_cand) + p_ref * (1.0 - p_ref)) / n)
    if se == 0.0:
        ci_lower = diff
        if diff > -margin_delta:
            z_score = 99.0
            p_value = 0.0
        else:
            z_score = -99.0
            p_value = 1.0
    else:
        ci_lower = diff - _Z_95_ONE_SIDED * se
        z_score = (diff + margin_delta) / se
        p_value = _normal_sf(z_score)

    passed = (n >= min_n) and (ci_lower > -margin_delta)
    return NonInferiorityResult(
        group=group,
        n=n,
        candidate_name=candidate_name,
        reference_name=reference_name,
        candidate_accuracy=round(p_cand, 4),
        reference_accuracy=round(p_ref, 4),
        diff=round(diff, 4),
        margin_delta=margin_delta,
        ci_lower_95=round(ci_lower, 4),
        z_score=round(z_score, 4),
        p_value=round(p_value, 6),
        passed=passed,
        verdict="APPROVED" if passed else "REJECTED",
    )
