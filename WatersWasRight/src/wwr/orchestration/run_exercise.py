"""Top-level per-exercise orchestration: generate (warm-start) -> grade ->
optimize (BO round for Confusing-hunting + Optuna round for
Robust-to-Noise-hunting) -> classify -> train surrogate -> XAI/ablation/
prompt-improvement -> report. Produces all four deliverables: the
synthetic-data folder, grading JSON, XAI folder, and stats.xlsx.
"""

from __future__ import annotations

import asyncio
import json
import random
from pathlib import Path

from wwr.caching.embedding_cache import EmbeddingCache
from wwr.caching.generation_cache import GenerationCache
from wwr.caching.grading_cache import GradingCache
from wwr.config.schema import ExerciseConfig, RunConfig
from wwr.domain.models import GenerationParams, GradingResult, OptimizerSource
from wwr.embeddings.service import EmbeddingService
from wwr.generation.params import warm_start_params
from wwr.grading.azure_client import AzureGraderClient
from wwr.optimization.base import stress
from wwr.optimization.bayesian import GPOptimizer
from wwr.optimization.optuna_opt import OptunaOptimizer, peaked_objective
from wwr.orchestration.artifacts import RunArtifacts
from wwr.orchestration.pipeline_stages import ImageGenerator, classify_round, generate_round, grade_round
from wwr.orchestration.xai_stage import (
    run_ablation_for_confusing,
    run_prompt_improvement_for_run,
    run_xai_for_selection,
    train_surrogate_for_run,
)
from wwr.reporting.stats_builder import build_stats_workbook


def _observe_from_images(images, graded: dict[str, GradingResult], objective_fn):
    strengths = []
    values = []
    for img in images:
        result = graded.get(img.image_hash)
        if result is not None:
            strengths.append(img.params.strength)
            values.append(objective_fn(result.score_ratio))
    return strengths, values


def run_exercise(
    exercise: ExerciseConfig,
    run_config: RunConfig,
    generator: ImageGenerator,
    grading_client: AzureGraderClient,
) -> RunArtifacts:
    output_root = Path(run_config.output_root) / exercise.exercise_id
    synthetic_dir = output_root / "synthetic"
    grading_dir = output_root / "grading"
    xai_dir = output_root / "xai"
    for directory in (synthetic_dir, grading_dir, xai_dir):
        directory.mkdir(parents=True, exist_ok=True)

    generation_cache = GenerationCache(run_config.cache_root)
    grading_cache = GradingCache(run_config.cache_root)
    embedding_cache = EmbeddingCache(run_config.cache_root)
    embedding_service = EmbeddingService(embedding_cache)

    reference_bytes = Path(exercise.reference_image_path).read_bytes()
    rubric_dict = exercise.rubric.model_dump()

    all_images = []
    all_grading: dict[str, GradingResult] = {}

    # Round 0: warm start (uniform random strength samples). Seeded from
    # run_config.seed so an identical rerun reproduces identical params and
    # therefore hits the generation/grading caches instead of paying again.
    rng = random.Random(run_config.seed) if run_config.seed is not None else random.Random()
    warm_params = warm_start_params(
        exercise.generation.strength_bounds,
        exercise.generation.num_warm_start_samples,
        exercise.generation.guidance_scale,
        exercise.generation.num_inference_steps,
        rng=rng,
    )
    images_r0 = generate_round(
        exercise.exercise_id,
        reference_bytes,
        rubric_dict,
        generator,
        generation_cache,
        warm_params,
        round_index=0,
        optimizer_source=OptimizerSource.WARM_START,
        round_output_dir=synthetic_dir / "round_0",
    )
    graded_r0 = asyncio.run(
        grade_round(images_r0, grading_client, grading_cache, exercise, run_config.grading_concurrency)
    )
    all_images.extend(images_r0)
    all_grading.update(graded_r0)

    bo = GPOptimizer(
        exercise.generation.strength_bounds,
        kernel_nu=exercise.optimization.bayesian.kernel_nu,
        xi=exercise.optimization.bayesian.xi,
        n_candidates=exercise.optimization.bayesian.n_candidates,
        min_gap=exercise.optimization.bayesian.min_gap,
    )
    optuna_opt = OptunaOptimizer(
        exercise.generation.strength_bounds,
        study_name=f"{exercise.exercise_id}-optuna",
        n_startup_trials=exercise.optimization.optuna.n_startup_trials,
        seed=run_config.seed,
    )
    robust_threshold = exercise.thresholds.score_ratio_robust_min

    strengths, values = _observe_from_images(images_r0, graded_r0, stress)
    bo.observe(strengths, values)
    strengths, values = _observe_from_images(
        images_r0, graded_r0, lambda ratio: peaked_objective(ratio, robust_threshold)
    )
    optuna_opt.observe(strengths, values)

    for round_idx in range(1, exercise.optimization.rounds + 1):
        bo_params = [
            GenerationParams(
                strength=s,
                guidance_scale=exercise.generation.guidance_scale,
                num_inference_steps=exercise.generation.num_inference_steps,
            )
            for s in bo.suggest(exercise.optimization.n_suggest_per_round)
        ]
        images_bo = generate_round(
            exercise.exercise_id,
            reference_bytes,
            rubric_dict,
            generator,
            generation_cache,
            bo_params,
            round_index=round_idx,
            optimizer_source=OptimizerSource.BAYESIAN_OPT,
            round_output_dir=synthetic_dir / f"round_{round_idx}",
        )
        graded_bo = asyncio.run(
            grade_round(images_bo, grading_client, grading_cache, exercise, run_config.grading_concurrency)
        )
        strengths, values = _observe_from_images(images_bo, graded_bo, stress)
        bo.observe(strengths, values)
        all_images.extend(images_bo)
        all_grading.update(graded_bo)

        optuna_params = [
            GenerationParams(
                strength=s,
                guidance_scale=exercise.generation.guidance_scale,
                num_inference_steps=exercise.generation.num_inference_steps,
            )
            for s in optuna_opt.suggest(exercise.optimization.n_suggest_per_round)
        ]
        images_optuna = generate_round(
            exercise.exercise_id,
            reference_bytes,
            rubric_dict,
            generator,
            generation_cache,
            optuna_params,
            round_index=round_idx,
            optimizer_source=OptimizerSource.OPTUNA_TPE,
            round_output_dir=synthetic_dir / f"round_{round_idx}_optuna",
        )
        graded_optuna = asyncio.run(
            grade_round(images_optuna, grading_client, grading_cache, exercise, run_config.grading_concurrency)
        )
        strengths, values = _observe_from_images(
            images_optuna, graded_optuna, lambda ratio: peaked_objective(ratio, robust_threshold)
        )
        optuna_opt.observe(strengths, values)
        all_images.extend(images_optuna)
        all_grading.update(graded_optuna)

    records = classify_round(all_images, all_grading, embedding_service, reference_bytes, exercise.thresholds)
    records_by_hash = {r.image_hash: r for r in records}

    results_payload = []
    for img in all_images:
        grading = all_grading.get(img.image_hash)
        if grading is None:
            continue
        record = records_by_hash.get(img.image_hash)
        results_payload.append(
            {
                "image": str(img.image_path.relative_to(output_root)),
                "image_hash": img.image_hash,
                "round": img.round_index,
                "optimizer": img.optimizer_source.value,
                "prompt_variant": grading.prompt_variant,
                "score": grading.total_score,
                "max_score": grading.max_score,
                "score_ratio": grading.score_ratio,
                "rules": [
                    {
                        "rule_id": rule.rule_id,
                        "satisfied": rule.satisfied,
                        "points_awarded": rule.points_awarded,
                        "max_points": rule.max_points,
                        "explanation": rule.explanation,
                    }
                    for rule in grading.rules
                ],
                "classification": record.label.value if record else None,
                "dref": record.dref if record else None,
                "borderline": record.borderline if record else None,
            }
        )

    grading_json_path = grading_dir / "results.json"
    grading_json_path.write_text(json.dumps(results_payload, indent=2), encoding="utf-8")

    # Surrogate model: trained on every graded image from this run.
    proxy, fit_metrics, surrogate_version = train_surrogate_for_run(
        all_images, all_grading, embedding_service, run_config.cache_root
    )

    # XAI: saliency + Grad-CAM + LIME on a sample of Confusing/Robust-to-Noise images.
    images_by_hash = {img.image_hash: img for img in all_images}
    run_xai_for_selection(
        proxy, reference_bytes, records, images_by_hash, xai_dir, exercise.xai.n_images_per_category
    )

    # Prompt ablation on the Confusing sample, prompt-improvement across both samples.
    ablation_results = run_ablation_for_confusing(exercise, records, images_by_hash, grading_client, xai_dir)
    prompt_improvement_summary = run_prompt_improvement_for_run(
        exercise, records, images_by_hash, grading_client
    )

    stats_xlsx_path = build_stats_workbook(
        output_root / "stats.xlsx",
        run_metadata={"exercise_id": exercise.exercise_id},
        per_exercise_image_counts={exercise.exercise_id: len(all_images)},
        classification_records_by_exercise={exercise.exercise_id: records},
        fit_metrics_by_version={surrogate_version: fit_metrics} if fit_metrics is not None else {},
        ablation_results_by_exercise={exercise.exercise_id: ablation_results},
        prompt_improvement_summaries=(
            [prompt_improvement_summary] if prompt_improvement_summary is not None else []
        ),
        cache_stats_by_name={
            "generation": generation_cache.stats(),
            "grading": grading_cache.stats(),
            "embedding": embedding_cache.stats(),
        },
    )

    return RunArtifacts(
        synthetic_data_dir=synthetic_dir,
        grading_json_path=grading_json_path,
        xai_dir=xai_dir,
        stats_xlsx_path=stats_xlsx_path,
    )
