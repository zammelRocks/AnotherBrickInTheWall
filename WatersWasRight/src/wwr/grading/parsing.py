"""Parsing of MLLM grading responses into typed domain records.

The MLLM is asked for pure JSON but reliably wraps it in prose sometimes --
the regex extraction here is a direct port of the old notebooks' approach,
which held up fine in practice.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from wwr.domain.ids import image_content_hash
from wwr.domain.models import GradingResult, RuleBreakdown

_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


class GradingParseError(ValueError):
    """Raised when an MLLM grading response can't be parsed into a GradingResult."""


def extract_json(text: str) -> dict | None:
    match = _JSON_BLOCK.search(text)
    if not match:
        return None
    try:
        return json.loads(match.group())
    except json.JSONDecodeError:
        return None


def parse_grading_response(text: str) -> tuple[float, float, list[dict]]:
    data = extract_json(text)
    if data is None:
        raise GradingParseError(f"no JSON object found in grading response: {text[:200]!r}")
    try:
        total_score = float(data["total_score"])
        max_score = float(data["max_score"])
    except (KeyError, TypeError, ValueError) as e:
        raise GradingParseError(f"malformed grading JSON (score fields): {e}") from e
    rules = data.get("rules", [])
    if not isinstance(rules, list):
        raise GradingParseError(f"malformed grading JSON: 'rules' is not a list, got {type(rules).__name__}")
    return total_score, max_score, rules


def build_grading_result(
    image_path: str | Path,
    image_bytes: bytes,
    response_text: str,
    prompt_variant: str,
    model_deployment: str,
    graded_at: str,
) -> GradingResult:
    total_score, max_score, rules_raw = parse_grading_response(response_text)
    rules = tuple(
        RuleBreakdown(
            rule_id=str(r.get("rule_id", "unknown")),
            satisfied=bool(r.get("satisfied", False)),
            points_awarded=float(r.get("points_awarded", 0) or 0),
            max_points=float(r.get("max_points", 0) or 0),
            explanation=str(r.get("explanation", "")),
        )
        for r in rules_raw
    )
    return GradingResult(
        image_path=Path(image_path),
        image_hash=image_content_hash(image_bytes),
        prompt_variant=prompt_variant,
        total_score=total_score,
        max_score=max_score,
        rules=rules,
        model_deployment=model_deployment,
        graded_at=graded_at,
    )
