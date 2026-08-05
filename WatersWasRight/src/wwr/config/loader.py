"""Loaders that turn a manifest.yaml + sibling files into a typed ExerciseConfig,
and environment/.env into a typed RunConfig.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from pydantic import ValidationError

from wwr.config.schema import ExerciseConfig, RunConfig


class ManifestError(ValueError):
    """Raised when a manifest.yaml or its referenced files are malformed."""


def _read_yaml(path: Path) -> dict:
    try:
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise ManifestError(f"invalid YAML in {path}: {e}") from e
    if not isinstance(data, dict):
        raise ManifestError(f"manifest {path} must parse to a mapping, got {type(data).__name__}")
    return data


def load_exercise(manifest_path: str | Path) -> ExerciseConfig:
    """Load one exercise from its manifest.yaml, resolving sibling
    instruction/rubric/reference files relative to the manifest's directory.
    """
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        raise ManifestError(f"manifest not found: {manifest_path}")

    raw = _read_yaml(manifest_path)
    base_dir = manifest_path.parent

    required_keys = {"exercise_id", "display_name", "reference_image", "instruction_file", "rubric_file"}
    missing = required_keys - raw.keys()
    if missing:
        raise ManifestError(f"{manifest_path} is missing required keys: {sorted(missing)}")

    instruction_path = base_dir / raw["instruction_file"]
    rubric_path = base_dir / raw["rubric_file"]
    reference_path = base_dir / raw["reference_image"]

    if not instruction_path.exists():
        raise ManifestError(f"instruction_file not found: {instruction_path}")
    if not rubric_path.exists():
        raise ManifestError(f"rubric_file not found: {rubric_path}")

    instruction = instruction_path.read_text(encoding="utf-8").strip()

    try:
        rubric_raw = json.loads(rubric_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ManifestError(f"invalid JSON in {rubric_path}: {e}") from e

    payload = {
        "exercise_id": raw["exercise_id"],
        "display_name": raw["display_name"],
        "reference_image_path": reference_path,
        "instruction": instruction,
        "rubric": rubric_raw,
        "interpretation_hint": raw.get("interpretation_hint", ""),
    }
    for optional_key in ("thresholds", "generation", "optimization", "grading", "xai"):
        if optional_key in raw:
            payload[optional_key] = raw[optional_key]

    try:
        return ExerciseConfig.model_validate(payload)
    except ValidationError as e:
        raise ManifestError(f"invalid exercise config in {manifest_path}:\n{e}") from e


def discover_exercises(root: str | Path) -> list[ExerciseConfig]:
    """Load every exercise found as <root>/*/manifest.yaml, sorted by exercise_id."""
    root = Path(root)
    manifests = sorted(root.glob("*/manifest.yaml"))
    if not manifests:
        raise ManifestError(f"no */manifest.yaml found under {root}")
    exercises = [load_exercise(m) for m in manifests]
    return sorted(exercises, key=lambda e: e.exercise_id)


def load_run_config(env_file: str | Path | None = None, **overrides: object) -> RunConfig:
    """Build a RunConfig from environment variables (optionally loaded from
    an .env file) plus explicit overrides (output_root, cache_root, etc.).
    """
    kwargs = dict(overrides)
    if env_file is not None:
        return RunConfig(_env_file=str(env_file), **kwargs)  # type: ignore[call-arg]
    return RunConfig(**kwargs)
