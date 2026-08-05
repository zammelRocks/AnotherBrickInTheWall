"""Surrogate training + XAI + ablation + prompt-improvement for one
exercise, split out of run_exercise.py to keep that module focused on the
generate/grade/optimize/classify loop.
"""

from __future__ import annotations

import asyncio
import hashlib
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from wwr.config.schema import ExerciseConfig
from wwr.domain.models import ClassificationLabel, ClassificationRecord, GeneratedImage, GradingResult
from wwr.embeddings.service import EmbeddingService
from wwr.grading.ablation import run_ablation_batch
from wwr.grading.azure_client import AzureGraderClient
from wwr.grading.prompt_improvement import (
    PromptImprovementSummary,
    regrade_with_improved_prompt,
    summarize_prompt_improvement,
)
from wwr.reporting.xai_folder_builder import xai_output_path
from wwr.surrogate.registry import SurrogateRegistry
from wwr.surrogate.training import FitMetrics, evaluate_fit, predict_from_embeddings, train_proxy_head
from wwr.xai.gradcam import gradcam_map
from wwr.xai.lime_explainer import lime_attribution
from wwr.xai.render import render_ablation_bar_chart, render_lime_panel, render_saliency_panel
from wwr.xai.saliency import integrated_gradients_smoothgrad

_CATEGORY_NAMES = {
    ClassificationLabel.CONFUSING: "confusing",
    ClassificationLabel.ROBUST_TO_NOISE: "robust_to_noise",
}


@dataclass(frozen=True)
class XAIStageResult:
    fit_metrics: FitMetrics | None
    surrogate_version: str | None
    ablation_results: list
    prompt_improvement_summary: PromptImprovementSummary | None


def _training_data_hash(image_hashes: list[str]) -> str:
    joined = "|".join(sorted(image_hashes))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def train_surrogate_for_run(
    all_images: list[GeneratedImage],
    all_grading: dict[str, GradingResult],
    embedding_service: EmbeddingService,
    cache_root: str,
):
    embeddings = []
    score_ratios = []
    image_hashes = []
    for img in all_images:
        grading = all_grading.get(img.image_hash)
        if grading is None:
            continue
        embeddings.append(embedding_service.embed_bytes(img.image_path.read_bytes()))
        score_ratios.append(grading.score_ratio)
        image_hashes.append(img.image_hash)

    if len(embeddings) < 2:
        return None, None, None

    embeddings_array = np.array(embeddings, dtype=np.float32)
    score_ratios_array = np.array(score_ratios, dtype=np.float32)

    proxy = train_proxy_head(embeddings_array, score_ratios_array)
    predictions = predict_from_embeddings(proxy, embeddings_array)
    fit_metrics = evaluate_fit(predictions, score_ratios_array)

    registry = SurrogateRegistry(cache_root)
    version = registry.save(
        proxy, metrics=fit_metrics.__dict__, training_data_hash=_training_data_hash(image_hashes)
    )
    return proxy, fit_metrics, version


def _to_pil(image_bytes: bytes, size: int = 224) -> Image.Image:
    return Image.open(BytesIO(image_bytes)).convert("RGB").resize((size, size))


def run_xai_for_selection(
    proxy,
    reference_bytes: bytes,
    records: list[ClassificationRecord],
    images_by_hash: dict[str, GeneratedImage],
    xai_dir: Path,
    n_images_per_category: int,
    lime_n_samples: int = 200,
) -> None:
    if proxy is None:
        return

    reference_image = _to_pil(reference_bytes)

    for label, category_name in _CATEGORY_NAMES.items():
        selected = [r for r in records if r.label == label][:n_images_per_category]
        for record in selected:
            img = images_by_hash.get(record.image_hash)
            if img is None:
                continue
            image_bytes = img.image_path.read_bytes()
            student_image = _to_pil(image_bytes)
            image_stem = img.image_path.stem

            ig_map = integrated_gradients_smoothgrad(student_image, proxy)
            gc_map = gradcam_map(student_image, proxy)
            render_saliency_panel(
                reference_image, student_image, ig_map, gc_map,
                xai_output_path(xai_dir, category_name, "saliency", image_stem),
            )

            lime_result = lime_attribution(student_image, proxy, n_samples=lime_n_samples)
            render_lime_panel(
                lime_result.image_array, lime_result.overlay,
                xai_output_path(xai_dir, category_name, "lime", image_stem),
            )


def _selected_images_for_ablation_and_improvement(
    records: list[ClassificationRecord],
    images_by_hash: dict[str, GeneratedImage],
    n_images_per_category: int,
) -> list[tuple[Path, bytes, float]]:
    selection: list[tuple[Path, bytes, float]] = []
    for label in _CATEGORY_NAMES:
        for record in [r for r in records if r.label == label][:n_images_per_category]:
            img = images_by_hash.get(record.image_hash)
            if img is not None:
                selection.append((img.image_path, img.image_path.read_bytes(), record.score_ratio))
    return selection


def run_ablation_for_confusing(
    exercise: ExerciseConfig,
    records: list[ClassificationRecord],
    images_by_hash: dict[str, GeneratedImage],
    grading_client: AzureGraderClient,
    xai_dir: Path,
) -> list:
    if not exercise.xai.run_ablation:
        return []

    confusing = [r for r in records if r.label == ClassificationLabel.CONFUSING][: exercise.xai.n_images_per_category]
    selection = [
        (images_by_hash[r.image_hash].image_path, images_by_hash[r.image_hash].image_path.read_bytes(), r.score_ratio)
        for r in confusing
        if r.image_hash in images_by_hash
    ]
    if not selection:
        return []

    rubric_dict = exercise.rubric.model_dump()
    results = asyncio.run(
        run_ablation_batch(
            exercise.exercise_id, selection, exercise.instruction, rubric_dict, exercise.rubric.max_score, grading_client
        )
    )
    for result in results:
        image_stem = Path(result.image_path).stem
        render_ablation_bar_chart(
            result.original_ratio, result.variant_ratios,
            xai_output_path(xai_dir, "confusing", "ablation", image_stem),
        )
    return results


def run_prompt_improvement_for_run(
    exercise: ExerciseConfig,
    records: list[ClassificationRecord],
    images_by_hash: dict[str, GeneratedImage],
    grading_client: AzureGraderClient,
) -> PromptImprovementSummary | None:
    if not exercise.xai.run_prompt_improvement:
        return None

    selection = _selected_images_for_ablation_and_improvement(
        records, images_by_hash, exercise.xai.n_images_per_category
    )
    if len(selection) < 2:
        return None

    rubric_dict = exercise.rubric.model_dump()
    results = asyncio.run(
        regrade_with_improved_prompt(
            exercise.exercise_id, selection, exercise.instruction, rubric_dict,
            exercise.interpretation_hint, grading_client,
        )
    )
    if len(results) < 2:
        return None
    return summarize_prompt_improvement(exercise.exercise_id, results)
