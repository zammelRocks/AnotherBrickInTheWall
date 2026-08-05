"""CLI wiring test: patches the generator/grading-client factories with
fakes so this validates argument parsing and orchestration dispatch, not
pipeline correctness again (already covered by test_end_to_end_mocked.py).
Ablation/prompt-improvement/XAI are disabled via a minimal local manifest
so this stays fast -- it's testing CLI plumbing, not the pipeline itself.
"""

import shutil
from pathlib import Path

from click.testing import CliRunner

from _fakes_e2e import DeterministicGradingClient, FakeImageGenerator

FIXTURE_DIR = Path(__file__).parent.parent / "fixtures" / "exercises" / "exercise_demo"


def _make_lightweight_exercise_dir(base: Path) -> Path:
    exercise_dir = base / "cli_exercise"
    exercise_dir.mkdir(parents=True)
    shutil.copy(FIXTURE_DIR / "reference.png", exercise_dir / "reference.png")
    shutil.copy(FIXTURE_DIR / "instruction.txt", exercise_dir / "instruction.txt")
    shutil.copy(FIXTURE_DIR / "rubric.json", exercise_dir / "rubric.json")
    (exercise_dir / "manifest.yaml").write_text(
        """exercise_id: cli_exercise
display_name: "CLI wiring test exercise"
reference_image: reference.png
instruction_file: instruction.txt
rubric_file: rubric.json
interpretation_hint: "f = velocity"
generation:
  num_warm_start_samples: 2
optimization:
  rounds: 1
  n_suggest_per_round: 1
xai:
  n_images_per_category: 1
  run_ablation: false
  run_prompt_improvement: false
""",
        encoding="utf-8",
    )
    return exercise_dir


def _patch_factories(monkeypatch):
    import wwr.cli as cli_module

    fake_generator = FakeImageGenerator()

    def _build_generator():
        return fake_generator

    def _build_grading_client(run_config):
        fake_client = DeterministicGradingClient(fake_generator, max_score=10)
        from wwr.grading.azure_client import AzureGraderClient

        return AzureGraderClient(deployment=run_config.azure_openai_deployment, client=fake_client, base_backoff_s=0)

    monkeypatch.setattr(cli_module, "_build_generator", _build_generator)
    monkeypatch.setattr(cli_module, "_build_grading_client", _build_grading_client)
    return cli_module


def test_cli_run_produces_artifacts(tmp_path, monkeypatch):
    cli_module = _patch_factories(monkeypatch)
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.invalid")
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "gpt-5.1-test")

    exercise_dir = _make_lightweight_exercise_dir(tmp_path / "exercises")
    output_root = tmp_path / "out"

    runner = CliRunner()
    result = runner.invoke(
        cli_module.main,
        ["run", "--exercise", str(exercise_dir), "--output-root", str(output_root)],
    )

    assert result.exit_code == 0, result.output
    assert "synthetic data:" in result.output
    assert "stats.xlsx:" in result.output
    assert (output_root / "cli_exercise" / "grading" / "results.json").exists()


def test_cli_run_batch_produces_artifacts(tmp_path, monkeypatch):
    cli_module = _patch_factories(monkeypatch)
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.invalid")
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "gpt-5.1-test")

    exercises_dir = tmp_path / "exercises"
    _make_lightweight_exercise_dir(exercises_dir)
    output_root = tmp_path / "out"

    runner = CliRunner()
    result = runner.invoke(
        cli_module.main,
        ["run-batch", "--exercises-dir", str(exercises_dir), "--output-root", str(output_root)],
    )

    assert result.exit_code == 0, result.output
    assert "batch stats:" in result.output
    assert (output_root / "batch_stats.xlsx").exists()
