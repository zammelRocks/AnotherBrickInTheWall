"""Pure functions for content-addressed cache keys.

Keeping these separate from the caching module lets both `caching/` and
`grading/`/`embeddings/` depend on the same key-derivation logic without a
circular import.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def image_content_hash(image_bytes: bytes) -> str:
    return f"sha256:{sha256_bytes(image_bytes)}"


def image_content_hash_from_path(path: str | Path) -> str:
    return image_content_hash(Path(path).read_bytes())


def _stable_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def prompt_version_hash(
    rubric: dict,
    instruction: str,
    interpretation_hint: str,
    template_version: str,
) -> str:
    payload = _stable_json(
        {
            "rubric": rubric,
            "instruction": instruction,
            "interpretation_hint": interpretation_hint,
            "template_version": template_version,
        }
    )
    return sha256_bytes(payload.encode("utf-8"))


def generation_key(exercise_id: str, params: object, round_index: int, sample_index: int) -> str:
    payload = _stable_json(
        {
            "exercise_id": exercise_id,
            "params": params.__dict__ if hasattr(params, "__dict__") else params,
            "round": round_index,
            "sample": sample_index,
        }
    )
    return sha256_bytes(payload.encode("utf-8"))


def embedding_key(image_hash: str, encoder_version: str) -> str:
    return sha256_bytes(f"{image_hash}|{encoder_version}".encode("utf-8"))


def grading_key(image_hash: str, prompt_version: str, model_deployment: str) -> str:
    return sha256_bytes(f"{image_hash}|{prompt_version}|{model_deployment}".encode("utf-8"))
