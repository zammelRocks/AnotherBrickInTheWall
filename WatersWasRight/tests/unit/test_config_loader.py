from pathlib import Path

import pytest

from wwr.config.loader import ManifestError, discover_exercises, load_exercise
from wwr.config.schema import ExerciseConfig

FIXTURES = Path(__file__).parent.parent / "fixtures" / "exercises"


def test_load_exercise_demo():
    cfg = load_exercise(FIXTURES / "exercise_demo" / "manifest.yaml")

    assert isinstance(cfg, ExerciseConfig)
    assert cfg.exercise_id == "exercise_demo"
    assert cfg.rubric.max_score == 10
    assert len(cfg.rubric.rules) == 3
    assert "DO NOT use slope" in cfg.interpretation_hint
    assert cfg.thresholds.dref_confusing_max == 0.25
    assert cfg.generation.num_warm_start_samples == 4
    assert cfg.optimization.rounds == 1


def test_discover_exercises_finds_demo():
    exercises = discover_exercises(FIXTURES)
    ids = [e.exercise_id for e in exercises]
    assert "exercise_demo" in ids


def test_missing_manifest_raises():
    with pytest.raises(ManifestError):
        load_exercise(FIXTURES / "does_not_exist" / "manifest.yaml")


def test_rubric_points_must_match_max_score(tmp_path):
    manifest_dir = tmp_path / "bad_exercise"
    manifest_dir.mkdir()
    (manifest_dir / "instruction.txt").write_text("do the thing")
    (manifest_dir / "rubric.json").write_text(
        '{"max_score": 10, "rules": [{"id": "a", "points": 3, '
        '"quantity": "f", "relation": "gt", "expected": 0.1}]}'
    )
    (manifest_dir / "reference.png").write_bytes((FIXTURES / "exercise_demo" / "reference.png").read_bytes())
    (manifest_dir / "manifest.yaml").write_text(
        "exercise_id: bad_exercise\n"
        "display_name: bad\n"
        "reference_image: reference.png\n"
        "instruction_file: instruction.txt\n"
        "rubric_file: rubric.json\n"
    )

    with pytest.raises(ManifestError):
        load_exercise(manifest_dir / "manifest.yaml")


def test_invalid_rubric_relation_rejected(tmp_path):
    manifest_dir = tmp_path / "bad_relation"
    manifest_dir.mkdir()
    (manifest_dir / "instruction.txt").write_text("do the thing")
    (manifest_dir / "rubric.json").write_text(
        '{"max_score": 3, "rules": [{"id": "a", "points": 3, '
        '"quantity": "f", "relation": "not_a_relation", "expected": 0.1}]}'
    )
    (manifest_dir / "reference.png").write_bytes((FIXTURES / "exercise_demo" / "reference.png").read_bytes())
    (manifest_dir / "manifest.yaml").write_text(
        "exercise_id: bad_relation\n"
        "display_name: bad\n"
        "reference_image: reference.png\n"
        "instruction_file: instruction.txt\n"
        "rubric_file: rubric.json\n"
    )

    with pytest.raises(ManifestError):
        load_exercise(manifest_dir / "manifest.yaml")


def test_exact_score_override_requires_good_score():
    from wwr.config.schema import ExactScoreOverride

    with pytest.raises(Exception):
        ExactScoreOverride(enabled=True)
