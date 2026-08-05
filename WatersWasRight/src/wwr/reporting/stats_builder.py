"""Builds every sheet of stats.xlsx from plain in-memory data structures --
no re-scanning of output folders, so this stays fast and independently
unit-testable against synthetic data.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from wwr.caching.protocol import CacheStats
from wwr.domain.models import AblationResult, ClassificationLabel, ClassificationRecord
from wwr.grading.prompt_improvement import PromptImprovementSummary
from wwr.reporting.excel_writer import write_sheets
from wwr.surrogate.training import FitMetrics


def build_overview_sheet(run_metadata: dict, per_exercise_image_counts: dict[str, int]) -> pd.DataFrame:
    rows = [{"exercise_id": ex, "n_images": n} for ex, n in per_exercise_image_counts.items()]
    df = pd.DataFrame(rows, columns=["exercise_id", "n_images"])
    for key, value in run_metadata.items():
        df[key] = value
    return df


def build_edge_case_rates_sheet(
    classification_records_by_exercise: dict[str, list[ClassificationRecord]],
) -> pd.DataFrame:
    rows = []
    for exercise_id, records in classification_records_by_exercise.items():
        n = len(records)
        if n == 0:
            continue
        n_confusing = sum(1 for r in records if r.label == ClassificationLabel.CONFUSING)
        n_robust = sum(1 for r in records if r.label == ClassificationLabel.ROBUST_TO_NOISE)
        rows.append(
            {
                "exercise_id": exercise_id,
                "n_images": n,
                "n_confusing": n_confusing,
                "pct_confusing": round(100 * n_confusing / n, 2),
                "n_robust_to_noise": n_robust,
                "pct_robust_to_noise": round(100 * n_robust / n, 2),
                "n_neither": n - n_confusing - n_robust,
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "exercise_id", "n_images", "n_confusing", "pct_confusing",
            "n_robust_to_noise", "pct_robust_to_noise", "n_neither",
        ],
    )


def build_surrogate_fit_sheet(fit_metrics_by_version: dict[str, FitMetrics]) -> pd.DataFrame:
    rows = [
        {
            "version": version,
            "mse": metrics.mse,
            "rmse": metrics.rmse,
            "pearson_r": metrics.pearson_r,
            "spearman_rho": metrics.spearman_rho,
            "n_samples": metrics.n_samples,
        }
        for version, metrics in fit_metrics_by_version.items()
    ]
    return pd.DataFrame(rows, columns=["version", "mse", "rmse", "pearson_r", "spearman_rho", "n_samples"])


def build_ablation_deltas_sheet(ablation_results_by_exercise: dict[str, list[AblationResult]]) -> pd.DataFrame:
    rows = []
    for exercise_id, results in ablation_results_by_exercise.items():
        if not results:
            continue
        variant_names = sorted({v for r in results for v in r.variant_ratios})
        mean_original = sum(r.original_ratio for r in results) / len(results)
        for variant in variant_names:
            values = [r.variant_ratios[variant] for r in results if r.variant_ratios.get(variant) is not None]
            if not values:
                continue
            mean_variant = sum(values) / len(values)
            rows.append(
                {
                    "exercise_id": exercise_id,
                    "variant": variant,
                    "n_images": len(values),
                    "mean_score_ratio": round(mean_variant, 4),
                    "mean_delta_vs_original": round(mean_variant - mean_original, 4),
                }
            )
    return pd.DataFrame(
        rows, columns=["exercise_id", "variant", "n_images", "mean_score_ratio", "mean_delta_vs_original"]
    )


def build_prompt_improvement_sheet(summaries: list[PromptImprovementSummary]) -> pd.DataFrame:
    rows = [
        {
            "exercise_id": s.exercise_id,
            "n_pairs": s.n_pairs,
            "mean_original": round(s.mean_original, 4),
            "mean_improved": round(s.mean_improved, 4),
            "mean_delta": round(s.mean_delta, 4),
            "t_statistic": round(s.t_statistic, 4),
            "p_value": s.p_value,
        }
        for s in summaries
    ]
    return pd.DataFrame(
        rows,
        columns=["exercise_id", "n_pairs", "mean_original", "mean_improved", "mean_delta", "t_statistic", "p_value"],
    )


def build_borderline_cases_sheet(
    classification_records_by_exercise: dict[str, list[ClassificationRecord]],
) -> pd.DataFrame:
    rows = [
        {
            "exercise_id": exercise_id,
            "image": str(record.image_path),
            "dref": round(record.dref, 4),
            "score_ratio": round(record.score_ratio, 4),
            "classification": record.label.value,
        }
        for exercise_id, records in classification_records_by_exercise.items()
        for record in records
        if record.borderline
    ]
    return pd.DataFrame(rows, columns=["exercise_id", "image", "dref", "score_ratio", "classification"])


def build_cache_stats_sheet(cache_stats_by_name: dict[str, CacheStats]) -> pd.DataFrame:
    rows = [
        {
            "cache": name,
            "hits": stats.hits,
            "misses": stats.misses,
            "hit_rate": round(stats.hit_rate, 4),
            "n_entries": stats.n_entries,
            "size_bytes": stats.size_bytes,
        }
        for name, stats in cache_stats_by_name.items()
    ]
    return pd.DataFrame(rows, columns=["cache", "hits", "misses", "hit_rate", "n_entries", "size_bytes"])


def build_stats_workbook(
    output_path: str | Path,
    run_metadata: dict,
    per_exercise_image_counts: dict[str, int],
    classification_records_by_exercise: dict[str, list[ClassificationRecord]],
    fit_metrics_by_version: dict[str, FitMetrics],
    ablation_results_by_exercise: dict[str, list[AblationResult]],
    prompt_improvement_summaries: list[PromptImprovementSummary],
    cache_stats_by_name: dict[str, CacheStats],
) -> Path:
    sheets = {
        "Overview": build_overview_sheet(run_metadata, per_exercise_image_counts),
        "EdgeCaseRates": build_edge_case_rates_sheet(classification_records_by_exercise),
        "SurrogateFit": build_surrogate_fit_sheet(fit_metrics_by_version),
        "AblationDeltas": build_ablation_deltas_sheet(ablation_results_by_exercise),
        "PromptImprovement": build_prompt_improvement_sheet(prompt_improvement_summaries),
        "BorderlineCases": build_borderline_cases_sheet(classification_records_by_exercise),
        "CacheStats": build_cache_stats_sheet(cache_stats_by_name),
    }
    return write_sheets(sheets, output_path)
