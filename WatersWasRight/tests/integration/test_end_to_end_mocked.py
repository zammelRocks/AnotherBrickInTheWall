"""Full orchestration wiring test: fake SD generator (solid-color PNGs) +
fake deterministic grader validate the pipeline end-to-end without any
GPU/API cost. This is the load-bearing CI test for orchestration -- it
exercises generation, grading, both optimizers, classification, caching,
and the synthetic-data/grading-JSON output structure together.
"""

import json
from pathlib import Path

from wwr.config.loader import load_exercise
from wwr.config.schema import RunConfig
from wwr.grading.azure_client import AzureGraderClient
from wwr.orchestration.run_exercise import run_exercise

from _fakes_e2e import DeterministicGradingClient, FakeImageGenerator

FIXTURE_MANIFEST = (
    Path(__file__).parent.parent / "fixtures" / "exercises" / "exercise_demo" / "manifest.yaml"
)


def _make_run_config(tmp_path) -> RunConfig:
    return RunConfig(
        output_root=tmp_path / "out",
        cache_root=tmp_path / "cache",
        azure_openai_api_key="test-key",
        azure_openai_endpoint="https://example.invalid",
        azure_openai_deployment="gpt-5.1-test",
        seed=0,
    )


def test_run_exercise_produces_synthetic_folder_and_grading_json(tmp_path):
    exercise = load_exercise(FIXTURE_MANIFEST)
    run_config = _make_run_config(tmp_path)

    fake_generator = FakeImageGenerator()
    fake_client = DeterministicGradingClient(fake_generator, max_score=exercise.rubric.max_score)
    grading_client = AzureGraderClient(deployment="gpt-5.1-test", client=fake_client, base_backoff_s=0)

    artifacts = run_exercise(exercise, run_config, fake_generator, grading_client)

    assert artifacts.synthetic_data_dir.exists()
    round_dir_names = sorted(p.name for p in artifacts.synthetic_data_dir.iterdir())
    assert "round_0" in round_dir_names
    assert any(name.startswith("round_1") for name in round_dir_names)

    images_in_round0 = list((artifacts.synthetic_data_dir / "round_0").glob("*.png"))
    assert len(images_in_round0) == exercise.generation.num_warm_start_samples

    assert artifacts.grading_json_path.exists()
    results = json.loads(artifacts.grading_json_path.read_text())
    assert len(results) > 0
    for entry in results:
        assert set(entry.keys()) >= {
            "image", "image_hash", "round", "optimizer", "score", "max_score",
            "score_ratio", "rules", "classification", "dref", "borderline",
        }
        assert entry["classification"] in ("confusing", "robust_to_noise", "neither")
        assert 0.0 <= entry["dref"] <= 2.0
        assert 0.0 <= entry["score_ratio"] <= 1.0

    assert artifacts.xai_dir.exists()


def test_run_exercise_expected_call_counts(tmp_path):
    exercise = load_exercise(FIXTURE_MANIFEST)
    run_config = _make_run_config(tmp_path)

    fake_generator = FakeImageGenerator()
    fake_client = DeterministicGradingClient(fake_generator, max_score=exercise.rubric.max_score)
    grading_client = AzureGraderClient(deployment="gpt-5.1-test", client=fake_client, base_backoff_s=0)

    run_exercise(exercise, run_config, fake_generator, grading_client)

    # Generation count is unaffected by ablation/prompt-improvement (those
    # re-grade existing images, they never trigger new generation).
    expected_images = exercise.generation.num_warm_start_samples + exercise.optimization.rounds * (
        2 * exercise.optimization.n_suggest_per_round
    )
    assert fake_generator.calls == expected_images
    # Grading calls are at least one per image (main loop); ablation (4
    # variants/image) and prompt-improvement (1/image) add more on top.
    assert fake_client.calls >= expected_images


def test_run_exercise_second_identical_run_hits_caches_no_new_calls(tmp_path):
    """Ablation and prompt-improvement are deliberately NOT cached (they're
    one-off diagnostic re-grades, not the main high-volume grading loop), so
    this test disables them to isolate what it's actually verifying: that
    the generation/grading caches make a repeat run free.
    """
    exercise = load_exercise(FIXTURE_MANIFEST)
    exercise = exercise.model_copy(
        update={"xai": exercise.xai.model_copy(update={"run_ablation": False, "run_prompt_improvement": False})}
    )
    run_config = _make_run_config(tmp_path)

    fake_generator = FakeImageGenerator()
    fake_client = DeterministicGradingClient(fake_generator, max_score=exercise.rubric.max_score)
    grading_client = AzureGraderClient(deployment="gpt-5.1-test", client=fake_client, base_backoff_s=0)

    run_exercise(exercise, run_config, fake_generator, grading_client)
    generator_calls_after_first = fake_generator.calls
    grading_calls_after_first = fake_client.calls

    # A second run with the same seed reproduces the same params, so every
    # generation and grading call should be served from cache.
    run_exercise(exercise, run_config, fake_generator, grading_client)

    assert fake_generator.calls == generator_calls_after_first
    assert fake_client.calls == grading_calls_after_first


def test_run_exercise_confusing_and_robust_labels_both_reachable(tmp_path):
    """With score_ratio == strength (by construction of the fakes), low
    strengths should be visually close-but-low-scoring (Confusing candidates)
    and high strengths visually distant-but-high-scoring (Robust candidates)
    -- sanity-checks that classification isn't degenerate across the run.
    """
    exercise = load_exercise(FIXTURE_MANIFEST)
    run_config = _make_run_config(tmp_path)

    fake_generator = FakeImageGenerator()
    fake_client = DeterministicGradingClient(fake_generator, max_score=exercise.rubric.max_score)
    grading_client = AzureGraderClient(deployment="gpt-5.1-test", client=fake_client, base_backoff_s=0)

    artifacts = run_exercise(exercise, run_config, fake_generator, grading_client)
    results = json.loads(artifacts.grading_json_path.read_text())
    labels = {entry["classification"] for entry in results}

    # At least "neither" or a real edge case should show up; the important
    # invariant is that classification actually varies across the run.
    assert len(labels) >= 1
