"""Command-line entry points: `wwr run` for one exercise, `wwr run-batch`
for every exercise under a directory. Both wire up the real SD generator
and real Azure grading client -- for tests, swap `_build_generator`/
`_build_grading_client` for fakes via monkeypatch.
"""

from __future__ import annotations

from pathlib import Path

import click

from wwr.config.loader import discover_exercises, load_exercise, load_run_config
from wwr.config.schema import RunConfig
from wwr.generation.sd_pipeline import SDGenerator
from wwr.grading.azure_client import AzureGraderClient
from wwr.orchestration.pipeline_stages import ImageGenerator
from wwr.orchestration.run_batch import run_many
from wwr.orchestration.run_exercise import run_exercise


def _build_generator() -> ImageGenerator:
    return SDGenerator()


def _build_grading_client(run_config: RunConfig) -> AzureGraderClient:
    return AzureGraderClient(
        api_key=run_config.azure_openai_api_key,
        endpoint=run_config.azure_openai_endpoint,
        api_version=run_config.azure_openai_api_version,
        deployment=run_config.azure_openai_deployment,
    )


@click.group()
def main() -> None:
    """wwr: explainable stress-testing framework for MLLM-graded physics graphs."""


@main.command("run")
@click.option(
    "--exercise", "exercise_dir", required=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
)
@click.option("--output-root", required=True, type=click.Path(path_type=Path))
@click.option("--cache-root", type=click.Path(path_type=Path), default=None)
@click.option("--env-file", type=click.Path(exists=True, dir_okay=False, path_type=Path), default=None)
def run_cmd(exercise_dir: Path, output_root: Path, cache_root: Path | None, env_file: Path | None) -> None:
    """Run the full pipeline for one exercise folder (must contain manifest.yaml)."""
    exercise = load_exercise(exercise_dir / "manifest.yaml")
    run_config = load_run_config(
        env_file=env_file,
        output_root=output_root,
        cache_root=cache_root or (output_root / ".cache"),
    )

    artifacts = run_exercise(exercise, run_config, _build_generator(), _build_grading_client(run_config))

    click.echo(f"synthetic data: {artifacts.synthetic_data_dir}")
    click.echo(f"grading JSON:   {artifacts.grading_json_path}")
    click.echo(f"XAI folder:     {artifacts.xai_dir}")
    click.echo(f"stats.xlsx:     {artifacts.stats_xlsx_path}")


@main.command("run-batch")
@click.option(
    "--exercises-dir", required=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
)
@click.option("--output-root", required=True, type=click.Path(path_type=Path))
@click.option("--cache-root", type=click.Path(path_type=Path), default=None)
@click.option("--env-file", type=click.Path(exists=True, dir_okay=False, path_type=Path), default=None)
def run_batch_cmd(
    exercises_dir: Path, output_root: Path, cache_root: Path | None, env_file: Path | None
) -> None:
    """Run the full pipeline for every exercise under a directory
    (each exercise is <exercises_dir>/<name>/manifest.yaml).
    """
    exercises = discover_exercises(exercises_dir)
    run_config = load_run_config(
        env_file=env_file,
        output_root=output_root,
        cache_root=cache_root or (output_root / ".cache"),
    )

    generator = _build_generator()
    grading_client = _build_grading_client(run_config)
    batch = run_many(exercises, run_config, generator, grading_client)

    for exercise_id, artifacts in batch.per_exercise.items():
        click.echo(f"[{exercise_id}] stats.xlsx: {artifacts.stats_xlsx_path}")
    click.echo(f"batch stats: {batch.batch_stats_path}")


if __name__ == "__main__":
    main()
