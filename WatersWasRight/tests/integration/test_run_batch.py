from pathlib import Path

import openpyxl

from wwr.config.loader import load_exercise
from wwr.config.schema import RunConfig
from wwr.grading.azure_client import AzureGraderClient
from wwr.orchestration.run_batch import run_many

from _fakes_e2e import DeterministicGradingClient, FakeImageGenerator

FIXTURE_MANIFEST = (
    Path(__file__).parent.parent / "fixtures" / "exercises" / "exercise_demo" / "manifest.yaml"
)


def test_run_many_produces_per_exercise_and_batch_artifacts(tmp_path):
    exercise = load_exercise(FIXTURE_MANIFEST)
    exercise = exercise.model_copy(
        update={"xai": exercise.xai.model_copy(update={"run_ablation": False, "run_prompt_improvement": False})}
    )
    run_config = RunConfig(
        output_root=tmp_path / "out",
        cache_root=tmp_path / "cache",
        azure_openai_api_key="k",
        azure_openai_endpoint="https://example.invalid",
        azure_openai_deployment="gpt-5.1-test",
        seed=0,
    )

    fake_generator = FakeImageGenerator()
    fake_client = DeterministicGradingClient(fake_generator, max_score=exercise.rubric.max_score)
    grading_client = AzureGraderClient(deployment="gpt-5.1-test", client=fake_client, base_backoff_s=0)

    batch = run_many([exercise], run_config, fake_generator, grading_client)

    assert exercise.exercise_id in batch.per_exercise
    assert batch.per_exercise[exercise.exercise_id].grading_json_path.exists()
    assert batch.batch_stats_path.exists()

    workbook = openpyxl.load_workbook(batch.batch_stats_path)
    assert "CrossExerciseEdgeCaseRates" in workbook.sheetnames
    sheet = workbook["CrossExerciseEdgeCaseRates"]
    header = [cell.value for cell in sheet[1]]
    assert "exercise_id" in header
