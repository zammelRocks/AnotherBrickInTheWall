"""Individual pipeline stages as free functions over plain data (paths,
configs, cache handles) so each is testable in isolation and the generator/
grading client can be swapped for fakes in tests without touching this
module.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from wwr.caching.generation_cache import GenerationCache
from wwr.caching.grading_cache import GradingCache
from wwr.classification.edge_cases import classify_image
from wwr.config.schema import ExerciseConfig, ThresholdConfig
from wwr.domain.ids import prompt_version_hash
from wwr.domain.models import (
    ClassificationRecord,
    GeneratedImage,
    GenerationParams,
    GradingResult,
    OptimizerSource,
)
from wwr.embeddings.service import EmbeddingService
from wwr.grading.azure_client import AzureGraderClient
from wwr.grading.prompt_builder import build_grader_prompt
from wwr.generation.prompt_builder import build_sd_prompt
from wwr.workers.grading_concurrency import GradingJob, grade_many


class ImageGenerator(Protocol):
    def generate_bytes(self, reference_image_bytes: bytes, prompt: str, params: GenerationParams) -> bytes: ...


def generate_round(
    exercise_id: str,
    reference_bytes: bytes,
    rubric: dict,
    generator: ImageGenerator,
    generation_cache: GenerationCache,
    params_list: list[GenerationParams],
    round_index: int,
    optimizer_source: OptimizerSource,
    round_output_dir: Path,
) -> list[GeneratedImage]:
    prompt = build_sd_prompt(rubric)
    round_output_dir.mkdir(parents=True, exist_ok=True)

    images: list[GeneratedImage] = []
    for i, params in enumerate(params_list):
        mirror_to = round_output_dir / f"img_{i:04d}.png"
        cached = generation_cache.get_or_none(exercise_id, params, round_index, i)
        if cached is None:
            image_bytes = generator.generate_bytes(reference_bytes, prompt, params)
            cached = generation_cache.put(
                exercise_id, params, round_index, i, image_bytes, metadata={}, mirror_to=mirror_to
            )
        elif not mirror_to.exists():
            mirror_to.parent.mkdir(parents=True, exist_ok=True)
            mirror_to.write_bytes(cached.image_bytes)

        images.append(
            GeneratedImage(
                exercise_id=exercise_id,
                round_index=round_index,
                sample_index=i,
                optimizer_source=optimizer_source,
                params=params,
                image_path=mirror_to,
                image_hash=cached.image_hash,
                generated_at="",
            )
        )
    return images


def build_full_grading_prompt_and_version(exercise: ExerciseConfig) -> tuple[str, str]:
    rubric_dict = exercise.rubric.model_dump()
    prompt_text = build_grader_prompt(
        exercise.instruction, rubric_dict, exercise.interpretation_hint, exercise.rubric.max_score
    )
    version = prompt_version_hash(
        rubric_dict, exercise.instruction, exercise.interpretation_hint, exercise.grading.prompt_template_version
    )
    return prompt_text, version


async def grade_round(
    images: list[GeneratedImage],
    client: AzureGraderClient,
    grading_cache: GradingCache,
    exercise: ExerciseConfig,
    concurrency: int,
) -> dict[str, GradingResult]:
    prompt_text, version = build_full_grading_prompt_and_version(exercise)

    jobs = [
        GradingJob(
            image_path=img.image_path,
            image_bytes=img.image_path.read_bytes(),
            prompt_text=prompt_text,
            prompt_variant="full",
        )
        for img in images
    ]
    results = await grade_many(
        jobs,
        client,
        grading_cache,
        prompt_version=version,
        model_deployment=client.deployment,
        concurrency=concurrency,
        temperature=exercise.grading.temperature,
        max_tokens=exercise.grading.max_tokens,
    )
    return {r.result.image_hash: r.result for r in results if r.result is not None}


def classify_round(
    images: list[GeneratedImage],
    grading_results: dict[str, GradingResult],
    embedding_service: EmbeddingService,
    reference_bytes: bytes,
    thresholds: ThresholdConfig,
) -> list[ClassificationRecord]:
    ref_embedding = embedding_service.embed_bytes(reference_bytes)

    records: list[ClassificationRecord] = []
    for img in images:
        grading = grading_results.get(img.image_hash)
        if grading is None:
            continue
        img_embedding = embedding_service.embed_bytes(img.image_path.read_bytes())
        dref = EmbeddingService.cosine_distance(img_embedding, ref_embedding)
        records.append(
            classify_image(img.image_path, img.image_hash, dref, grading.score_ratio, thresholds)
        )
    return records
