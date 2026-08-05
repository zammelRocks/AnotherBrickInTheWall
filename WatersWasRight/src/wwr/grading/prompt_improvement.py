"""Prompt improvement: rewrites the grading prompt with an explicit,
numbered rubric checklist and stricter evaluation guidance, then re-grades
a sample of already-graded images to measure whether the change helps.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path

from wwr.domain.models import PromptImprovementResult
from wwr.grading.azure_client import AzureGraderClient
from wwr.grading.parsing import parse_grading_response


def build_improved_prompt(instruction: str, rubric: dict, interpretation_hint: str) -> str:
    rules = rubric.get("rules", [])
    checklist = "\n".join(
        f"{i + 1}. Rule '{rule['id']}': {rule['quantity']} must be {rule['relation']} "
        f"{rule['expected']} ({rule['points']} points)"
        for i, rule in enumerate(rules)
    )
    max_score = rubric.get("max_score")

    return f"""You MUST output ONLY valid JSON.

Instruction:
{instruction}

Interpretation guidance (authoritative -- follow exactly):
{interpretation_hint}

Grading checklist (evaluate each item independently, all-or-nothing per item):
{checklist}

IMPORTANT:
- Judge visual correctness of the underlying physical relationship, not handwriting neatness, line thickness, or background artifacts.
- Do not award points for a criterion unless it is clearly and unambiguously satisfied.
- State units and axis meaning explicitly in each explanation.

Output format:
{{
  "total_score": number,
  "max_score": {max_score},
  "rules": [
    {{"rule_id": "...", "satisfied": true/false, "points_awarded": number, "max_points": number, "explanation": "..."}}
  ]
}}
"""


async def regrade_with_improved_prompt(
    exercise_id: str,
    images: list[tuple[Path, bytes, float]],
    instruction: str,
    rubric: dict,
    interpretation_hint: str,
    client: AzureGraderClient,
    concurrency: int = 8,
    temperature: float = 0.0,
) -> list[PromptImprovementResult]:
    """images: (image_path, image_bytes, original_score_ratio) triples."""
    prompt_text = build_improved_prompt(instruction, rubric, interpretation_hint)
    semaphore = asyncio.Semaphore(concurrency)

    async def _run_one(image_path: Path, image_bytes: bytes, original_ratio: float) -> PromptImprovementResult:
        async with semaphore:
            response_text = await client.grade_image(image_bytes, prompt_text, temperature=temperature)
        try:
            total_score, max_score, rules_raw = parse_grading_response(response_text)
            improved_ratio = (total_score / max_score) if max_score else original_ratio
            criteria = tuple(str(rule.get("rule_id", "")) for rule in rules_raw)
        except Exception:  # noqa: BLE001
            improved_ratio = original_ratio
            criteria = ()

        return PromptImprovementResult(
            exercise_id=exercise_id,
            image_path=image_path,
            original_ratio=original_ratio,
            improved_ratio=improved_ratio,
            criteria=criteria,
        )

    return list(await asyncio.gather(*(_run_one(p, b, r) for p, b, r in images)))


@dataclass(frozen=True)
class PromptImprovementSummary:
    exercise_id: str
    n_pairs: int
    mean_original: float
    mean_improved: float
    mean_delta: float
    t_statistic: float
    p_value: float


def summarize_prompt_improvement(
    exercise_id: str, results: list[PromptImprovementResult]
) -> PromptImprovementSummary:
    import numpy as np
    from scipy.stats import ttest_rel

    if len(results) < 2:
        raise ValueError("paired t-test requires at least 2 image results")

    original = np.array([r.original_ratio for r in results])
    improved = np.array([r.improved_ratio for r in results])

    t_stat, p_value = ttest_rel(improved, original)

    return PromptImprovementSummary(
        exercise_id=exercise_id,
        n_pairs=len(results),
        mean_original=float(original.mean()),
        mean_improved=float(improved.mean()),
        mean_delta=float((improved - original).mean()),
        t_statistic=float(t_stat),
        p_value=float(p_value),
    )
