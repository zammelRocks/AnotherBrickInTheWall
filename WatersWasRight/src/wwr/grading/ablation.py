"""Prompt ablation: re-grade a selection of images with rubric/instruction
stripped out (4 variants), to test whether the grader's decision was driven
by the rubric, the instruction, or purely visual content.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from wwr.domain.models import AblationResult
from wwr.grading.azure_client import AzureGraderClient
from wwr.grading.parsing import parse_grading_response
from wwr.grading.prompt_builder import build_ablation_prompts

RUBRIC_DELTA_THRESHOLD = 0.10


def _interpret(variant_ratios: dict[str, float | None]) -> str:
    full_ratio = variant_ratios.get("full")
    no_rubric_ratio = variant_ratios.get("no_rubric")
    if full_ratio is None or no_rubric_ratio is None:
        return "insufficient data to interpret"

    delta_rubric = no_rubric_ratio - full_ratio
    if delta_rubric > RUBRIC_DELTA_THRESHOLD:
        return f"rubric constrained the grade (delta={delta_rubric:+.2f})"
    return "visual content drove the score"


async def run_ablation_batch(
    exercise_id: str,
    images: list[tuple[Path, bytes, float]],
    instruction: str,
    rubric: dict,
    max_score: float,
    client: AzureGraderClient,
    concurrency: int = 8,
    temperature: float = 0.0,
) -> list[AblationResult]:
    """images: (image_path, image_bytes, original_score_ratio) triples,
    typically the lowest-scoring Confusing-Image candidates for an exercise.
    """
    prompts = build_ablation_prompts(instruction, rubric, max_score)
    semaphore = asyncio.Semaphore(concurrency)

    async def _bounded_grade(image_bytes: bytes, prompt_text: str) -> str:
        async with semaphore:
            return await client.grade_image(image_bytes, prompt_text, temperature=temperature)

    async def _run_one(image_path: Path, image_bytes: bytes, original_ratio: float) -> AblationResult:
        variant_ratios: dict[str, float | None] = {}
        for variant_name, prompt_text in prompts.items():
            try:
                response_text = await _bounded_grade(image_bytes, prompt_text)
                total_score, variant_max_score, _ = parse_grading_response(response_text)
                variant_ratios[variant_name] = (
                    total_score / variant_max_score if variant_max_score else None
                )
            except Exception:  # noqa: BLE001
                variant_ratios[variant_name] = None

        return AblationResult(
            exercise_id=exercise_id,
            image_path=image_path,
            original_ratio=original_ratio,
            variant_ratios=variant_ratios,
            interpretation=_interpret(variant_ratios),
        )

    return list(await asyncio.gather(*(_run_one(p, b, r) for p, b, r in images)))
