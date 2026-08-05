"""Cache for MLLM grading responses.

Keyed by (image content hash, rendered-prompt version hash, model
deployment) so identical grading requests are never re-paid for, and a
prompt-template change correctly invalidates only the affected entries.
"""

from __future__ import annotations

from pathlib import Path

from wwr.caching.filesystem import FilesystemJsonCache
from wwr.caching.protocol import CacheStats
from wwr.domain.ids import grading_key
from wwr.domain.models import GradingResult, RuleBreakdown


def _to_dict(result: GradingResult) -> dict:
    return {
        "image_path": str(result.image_path),
        "image_hash": result.image_hash,
        "prompt_variant": result.prompt_variant,
        "total_score": result.total_score,
        "max_score": result.max_score,
        "rules": [
            {
                "rule_id": r.rule_id,
                "satisfied": r.satisfied,
                "points_awarded": r.points_awarded,
                "max_points": r.max_points,
                "explanation": r.explanation,
            }
            for r in result.rules
        ],
        "model_deployment": result.model_deployment,
        "graded_at": result.graded_at,
    }


def _from_dict(raw: dict) -> GradingResult:
    return GradingResult(
        image_path=Path(raw["image_path"]),
        image_hash=raw["image_hash"],
        prompt_variant=raw["prompt_variant"],
        total_score=raw["total_score"],
        max_score=raw["max_score"],
        rules=tuple(
            RuleBreakdown(
                rule_id=r["rule_id"],
                satisfied=r["satisfied"],
                points_awarded=r["points_awarded"],
                max_points=r["max_points"],
                explanation=r["explanation"],
            )
            for r in raw["rules"]
        ),
        model_deployment=raw["model_deployment"],
        graded_at=raw["graded_at"],
    )


class GradingCache:
    def __init__(self, cache_root: str | Path):
        self._json = FilesystemJsonCache(Path(cache_root) / "grading")

    def get_or_none(
        self, image_hash: str, prompt_version: str, model_deployment: str
    ) -> GradingResult | None:
        raw = self._json.get(grading_key(image_hash, prompt_version, model_deployment))
        return _from_dict(raw) if raw is not None else None

    def put(self, image_hash: str, prompt_version: str, result: GradingResult) -> None:
        key = grading_key(image_hash, prompt_version, result.model_deployment)
        self._json.set(key, _to_dict(result))

    def stats(self) -> CacheStats:
        return self._json.stats()
