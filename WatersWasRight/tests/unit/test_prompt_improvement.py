import asyncio
from pathlib import Path

import pytest

from wwr.grading.azure_client import AzureGraderClient
from wwr.grading.prompt_improvement import (
    build_improved_prompt,
    regrade_with_improved_prompt,
    summarize_prompt_improvement,
)

from _fakes import FakeAzureClient


def test_build_improved_prompt_includes_numbered_checklist():
    rubric = {
        "max_score": 10,
        "rules": [
            {"id": "forward", "points": 3, "quantity": "f", "relation": "gt", "expected": 0.1},
            {"id": "parking", "points": 4, "quantity": "f", "relation": "eq", "expected": 0},
        ],
    }
    prompt = build_improved_prompt("Draw a graph.", rubric, "f = velocity")
    assert "1. Rule 'forward'" in prompt
    assert "2. Rule 'parking'" in prompt
    assert "f = velocity" in prompt
    assert '"max_score": 10' in prompt


def _run(coro):
    return asyncio.run(coro)


def test_regrade_with_improved_prompt_returns_paired_results():
    fake = FakeAzureClient(
        responses=[
            '{"total_score": 8, "max_score": 10, "rules": [{"rule_id": "forward"}]}',
            '{"total_score": 9, "max_score": 10, "rules": [{"rule_id": "forward"}]}',
        ]
    )
    client = AzureGraderClient(deployment="gpt-5.1", client=fake, base_backoff_s=0)

    images = [
        (Path("img0.png"), b"image bytes 0", 0.5),
        (Path("img1.png"), b"image bytes 1", 0.6),
    ]
    results = _run(
        regrade_with_improved_prompt(
            "ex1", images, "instruction", {"max_score": 10, "rules": []}, "hint", client
        )
    )

    assert len(results) == 2
    ratios = sorted(r.improved_ratio for r in results)
    assert ratios == [0.8, 0.9]
    assert all(r.original_ratio in (0.5, 0.6) for r in results)
    assert all(r.criteria == ("forward",) for r in results)


def test_summarize_prompt_improvement_computes_paired_ttest():
    from wwr.domain.models import PromptImprovementResult

    results = [
        PromptImprovementResult(exercise_id="ex1", image_path=Path("a.png"), original_ratio=0.5, improved_ratio=0.7),
        PromptImprovementResult(exercise_id="ex1", image_path=Path("b.png"), original_ratio=0.4, improved_ratio=0.6),
        PromptImprovementResult(exercise_id="ex1", image_path=Path("c.png"), original_ratio=0.6, improved_ratio=0.8),
    ]
    summary = summarize_prompt_improvement("ex1", results)

    assert summary.exercise_id == "ex1"
    assert summary.n_pairs == 3
    assert summary.mean_original == pytest.approx(0.5)
    assert summary.mean_improved == pytest.approx(0.7)
    assert summary.mean_delta == pytest.approx(0.2)
    assert summary.p_value <= 1.0


def test_summarize_prompt_improvement_requires_at_least_two_pairs():
    from wwr.domain.models import PromptImprovementResult

    results = [
        PromptImprovementResult(exercise_id="ex1", image_path=Path("a.png"), original_ratio=0.5, improved_ratio=0.7),
    ]
    with pytest.raises(ValueError):
        summarize_prompt_improvement("ex1", results)
