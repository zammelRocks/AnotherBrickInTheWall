import pytest

from wwr.classification.edge_cases import classify, classify_image, is_borderline
from wwr.config.schema import ExactScoreOverride, ThresholdConfig
from wwr.domain.models import ClassificationLabel

DEFAULT_THRESHOLDS = ThresholdConfig()


@pytest.mark.parametrize(
    "dref,score_ratio,expected",
    [
        (0.10, 0.30, ClassificationLabel.CONFUSING),  # close + low score
        (0.24, 0.59, ClassificationLabel.CONFUSING),
        (0.40, 0.90, ClassificationLabel.ROBUST_TO_NOISE),  # far + high score
        (0.25, 0.60, ClassificationLabel.ROBUST_TO_NOISE),  # exactly at boundary counts as far/high
        (0.10, 0.90, ClassificationLabel.NEITHER),  # close + high score
        (0.40, 0.30, ClassificationLabel.NEITHER),  # far + low score
    ],
)
def test_classify_quadrants(dref, score_ratio, expected):
    assert classify(dref, score_ratio, DEFAULT_THRESHOLDS) == expected


def test_classify_exact_score_override_good_score_is_never_confusing():
    thresholds = ThresholdConfig(
        exact_score_override=ExactScoreOverride(enabled=True, good_score=4, bad_score=0)
    )
    # visually close (would normally be "confusing" by dref alone) but exact score matches good_score
    label = classify(dref=0.1, score_ratio=0.99, thresholds=thresholds, exact_score=4)
    assert label != ClassificationLabel.CONFUSING


def test_classify_exact_score_override_any_non_good_score_is_low():
    thresholds = ThresholdConfig(
        exact_score_override=ExactScoreOverride(enabled=True, good_score=4, bad_score=0)
    )
    label = classify(dref=0.1, score_ratio=0.99, thresholds=thresholds, exact_score=2)
    assert label == ClassificationLabel.CONFUSING


def test_classify_exact_score_override_requires_exact_score_argument():
    thresholds = ThresholdConfig(
        exact_score_override=ExactScoreOverride(enabled=True, good_score=4)
    )
    with pytest.raises(ValueError):
        classify(dref=0.1, score_ratio=0.5, thresholds=thresholds)


@pytest.mark.parametrize(
    "dref,score_ratio,expected",
    [
        (0.25, 0.60, True),  # exactly on both boundaries
        (0.21, 0.60, True),  # within epsilon of dref boundary (0.05)
        (0.25, 0.56, True),  # within epsilon of score boundary
        (0.05, 0.90, False),  # far from both boundaries
        (0.90, 0.05, False),
    ],
)
def test_is_borderline(dref, score_ratio, expected):
    assert is_borderline(dref, score_ratio, DEFAULT_THRESHOLDS) is expected


def test_classify_image_returns_full_record():
    record = classify_image(
        image_path="round_0/img_0000.png",
        image_hash="sha256:abc",
        dref=0.1,
        score_ratio=0.3,
        thresholds=DEFAULT_THRESHOLDS,
    )
    assert record.label == ClassificationLabel.CONFUSING
    assert record.image_hash == "sha256:abc"
    assert str(record.image_path) in ("round_0/img_0000.png", "round_0\\img_0000.png")
