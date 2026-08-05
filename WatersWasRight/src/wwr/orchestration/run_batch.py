"""Runs multiple exercises against one shared generator/grading client
(the actual expensive resources), then aggregates a top-level cross-exercise
stats summary on top of each exercise's own per-exercise stats.xlsx.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from wwr.config.schema import ExerciseConfig, RunConfig
from wwr.grading.azure_client import AzureGraderClient
from wwr.orchestration.artifacts import RunArtifacts
from wwr.orchestration.pipeline_stages import ImageGenerator
from wwr.orchestration.run_exercise import run_exercise
from wwr.reporting.excel_writer import write_sheets


@dataclass(frozen=True)
class BatchArtifacts:
    per_exercise: dict[str, RunArtifacts]
    batch_stats_path: Path
    output_root: Path


def _edge_case_row(exercise_id: str, grading_json_path: Path) -> dict:
    entries = json.loads(Path(grading_json_path).read_text(encoding="utf-8"))
    n = len(entries)
    n_confusing = sum(1 for e in entries if e.get("classification") == "confusing")
    n_robust = sum(1 for e in entries if e.get("classification") == "robust_to_noise")
    return {
        "exercise_id": exercise_id,
        "n_images": n,
        "n_confusing": n_confusing,
        "pct_confusing": round(100 * n_confusing / n, 2) if n else 0.0,
        "n_robust_to_noise": n_robust,
        "pct_robust_to_noise": round(100 * n_robust / n, 2) if n else 0.0,
        "n_neither": n - n_confusing - n_robust,
    }


def run_many(
    exercises: list[ExerciseConfig],
    run_config: RunConfig,
    generator: ImageGenerator,
    grading_client: AzureGraderClient,
) -> BatchArtifacts:
    per_exercise: dict[str, RunArtifacts] = {}
    for exercise in exercises:
        per_exercise[exercise.exercise_id] = run_exercise(exercise, run_config, generator, grading_client)

    rows = [
        _edge_case_row(exercise_id, artifacts.grading_json_path)
        for exercise_id, artifacts in per_exercise.items()
    ]
    batch_stats_path = write_sheets(
        {"CrossExerciseEdgeCaseRates": pd.DataFrame(rows)},
        Path(run_config.output_root) / "batch_stats.xlsx",
    )

    return BatchArtifacts(
        per_exercise=per_exercise, batch_stats_path=batch_stats_path, output_root=Path(run_config.output_root)
    )
