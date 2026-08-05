"""Pure classification logic: Dref x score_ratio -> ClassificationLabel,
plus borderline detection for the stats.xlsx "uncertain cases" sheet.

Kept dependency-free (no torch/PIL) so it's trivially unit-testable.
"""

from __future__ import annotations

from pathlib import Path

from wwr.config.schema import ThresholdConfig
from wwr.domain.models import ClassificationLabel, ClassificationRecord


def _is_low_score(score_ratio: float, thresholds: ThresholdConfig, exact_score: float | None) -> bool:
    override = thresholds.exact_score_override
    if not override.enabled:
        return score_ratio < thresholds.score_ratio_confusing_max

    if exact_score is None:
        raise ValueError("thresholds.exact_score_override is enabled but no exact_score was provided")
    return exact_score != override.good_score


def classify(
    dref: float,
    score_ratio: float,
    thresholds: ThresholdConfig,
    exact_score: float | None = None,
) -> ClassificationLabel:
    low_score = _is_low_score(score_ratio, thresholds, exact_score)
    high_score = not low_score

    is_close = dref < thresholds.dref_confusing_max
    is_far = dref >= thresholds.dref_robust_min

    if is_close and low_score:
        return ClassificationLabel.CONFUSING
    if is_far and high_score:
        return ClassificationLabel.ROBUST_TO_NOISE
    return ClassificationLabel.NEITHER


def is_borderline(dref: float, score_ratio: float, thresholds: ThresholdConfig) -> bool:
    """Flags images near either threshold boundary -- these are the least
    confidently classified and the ones most worth a human's attention.
    """
    eps = thresholds.borderline_epsilon
    near_dref = (
        abs(dref - thresholds.dref_confusing_max) <= eps
        or abs(dref - thresholds.dref_robust_min) <= eps
    )
    near_score = (
        abs(score_ratio - thresholds.score_ratio_confusing_max) <= eps
        or abs(score_ratio - thresholds.score_ratio_robust_min) <= eps
    )
    return near_dref or near_score


def classify_image(
    image_path: str | Path,
    image_hash: str,
    dref: float,
    score_ratio: float,
    thresholds: ThresholdConfig,
    exact_score: float | None = None,
) -> ClassificationRecord:
    return ClassificationRecord(
        image_path=Path(image_path),
        image_hash=image_hash,
        dref=dref,
        score_ratio=score_ratio,
        label=classify(dref, score_ratio, thresholds, exact_score),
        borderline=is_borderline(dref, score_ratio, thresholds),
    )
