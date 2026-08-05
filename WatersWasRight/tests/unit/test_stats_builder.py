from pathlib import Path

from wwr.caching.protocol import CacheStats
from wwr.domain.models import AblationResult, ClassificationLabel, ClassificationRecord
from wwr.grading.prompt_improvement import PromptImprovementSummary
from wwr.reporting.stats_builder import (
    build_ablation_deltas_sheet,
    build_borderline_cases_sheet,
    build_cache_stats_sheet,
    build_edge_case_rates_sheet,
    build_overview_sheet,
    build_prompt_improvement_sheet,
    build_stats_workbook,
    build_surrogate_fit_sheet,
)
from wwr.surrogate.training import FitMetrics


def _record(image, dref, score_ratio, label, borderline=False):
    return ClassificationRecord(
        image_path=Path(image), image_hash=f"sha256:{image}", dref=dref, score_ratio=score_ratio,
        label=label, borderline=borderline,
    )


def test_overview_sheet_has_one_row_per_exercise():
    df = build_overview_sheet({"run_id": "r1"}, {"ex1": 100, "ex2": 50})
    assert list(df["exercise_id"]) == ["ex1", "ex2"]
    assert list(df["n_images"]) == [100, 50]
    assert (df["run_id"] == "r1").all()


def test_edge_case_rates_sheet_computes_percentages():
    records = {
        "ex1": [
            _record("a.png", 0.1, 0.3, ClassificationLabel.CONFUSING),
            _record("b.png", 0.1, 0.3, ClassificationLabel.CONFUSING),
            _record("c.png", 0.5, 0.9, ClassificationLabel.ROBUST_TO_NOISE),
            _record("d.png", 0.5, 0.5, ClassificationLabel.NEITHER),
        ]
    }
    df = build_edge_case_rates_sheet(records)
    row = df.iloc[0]
    assert row["n_images"] == 4
    assert row["n_confusing"] == 2
    assert row["pct_confusing"] == 50.0
    assert row["n_robust_to_noise"] == 1
    assert row["pct_robust_to_noise"] == 25.0
    assert row["n_neither"] == 1


def test_edge_case_rates_sheet_skips_empty_exercises():
    df = build_edge_case_rates_sheet({"ex1": []})
    assert df.empty


def test_surrogate_fit_sheet_reports_metrics_per_version():
    metrics = {
        "v1": FitMetrics(mse=0.05, rmse=0.22, pearson_r=0.3, spearman_rho=0.35, n_samples=60),
        "v2": FitMetrics(mse=0.03, rmse=0.17, pearson_r=0.5, spearman_rho=0.55, n_samples=80),
    }
    df = build_surrogate_fit_sheet(metrics)
    assert list(df["version"]) == ["v1", "v2"]
    assert list(df["mse"]) == [0.05, 0.03]


def test_ablation_deltas_sheet_computes_mean_delta_vs_original():
    results = {
        "ex1": [
            AblationResult(
                exercise_id="ex1", image_path=Path("a.png"), original_ratio=0.3,
                variant_ratios={"full": 0.3, "no_rubric": 0.8}, interpretation="rubric constrained",
            ),
            AblationResult(
                exercise_id="ex1", image_path=Path("b.png"), original_ratio=0.3,
                variant_ratios={"full": 0.3, "no_rubric": 0.9}, interpretation="rubric constrained",
            ),
        ]
    }
    df = build_ablation_deltas_sheet(results)
    no_rubric_row = df[df["variant"] == "no_rubric"].iloc[0]
    assert no_rubric_row["mean_score_ratio"] == 0.85
    assert no_rubric_row["mean_delta_vs_original"] == round(0.85 - 0.3, 4)


def test_prompt_improvement_sheet_reports_all_fields():
    summaries = [
        PromptImprovementSummary(
            exercise_id="ex1", n_pairs=10, mean_original=0.6, mean_improved=0.7,
            mean_delta=0.1, t_statistic=2.5, p_value=0.02,
        )
    ]
    df = build_prompt_improvement_sheet(summaries)
    row = df.iloc[0]
    assert row["exercise_id"] == "ex1"
    assert row["n_pairs"] == 10
    assert row["p_value"] == 0.02


def test_borderline_cases_sheet_only_includes_flagged_records():
    records = {
        "ex1": [
            _record("a.png", 0.25, 0.60, ClassificationLabel.ROBUST_TO_NOISE, borderline=True),
            _record("b.png", 0.05, 0.90, ClassificationLabel.ROBUST_TO_NOISE, borderline=False),
        ]
    }
    df = build_borderline_cases_sheet(records)
    assert len(df) == 1
    assert df.iloc[0]["image"] == "a.png"


def test_cache_stats_sheet_reports_hit_rate():
    stats = {"grading": CacheStats(hits=8, misses=2, sets=2, n_entries=10, size_bytes=1024)}
    df = build_cache_stats_sheet(stats)
    row = df.iloc[0]
    assert row["cache"] == "grading"
    assert row["hits"] == 8
    assert row["hit_rate"] == 0.8


def test_build_stats_workbook_writes_all_seven_sheets(tmp_path):
    import openpyxl

    output_path = tmp_path / "stats.xlsx"
    build_stats_workbook(
        output_path,
        run_metadata={"run_id": "r1"},
        per_exercise_image_counts={"ex1": 4},
        classification_records_by_exercise={
            "ex1": [_record("a.png", 0.1, 0.3, ClassificationLabel.CONFUSING, borderline=True)]
        },
        fit_metrics_by_version={"v1": FitMetrics(mse=0.05, rmse=0.22, pearson_r=0.3, spearman_rho=0.3, n_samples=10)},
        ablation_results_by_exercise={
            "ex1": [
                AblationResult(
                    exercise_id="ex1", image_path=Path("a.png"), original_ratio=0.3,
                    variant_ratios={"full": 0.3}, interpretation="visual content drove the score",
                )
            ]
        },
        prompt_improvement_summaries=[
            PromptImprovementSummary(
                exercise_id="ex1", n_pairs=2, mean_original=0.5, mean_improved=0.6,
                mean_delta=0.1, t_statistic=1.0, p_value=0.5,
            )
        ],
        cache_stats_by_name={"grading": CacheStats(hits=1, misses=1, sets=1, n_entries=1, size_bytes=10)},
    )

    assert output_path.exists()
    workbook = openpyxl.load_workbook(output_path)
    assert set(workbook.sheetnames) == {
        "Overview", "EdgeCaseRates", "SurrogateFit", "AblationDeltas",
        "PromptImprovement", "BorderlineCases", "CacheStats",
    }
