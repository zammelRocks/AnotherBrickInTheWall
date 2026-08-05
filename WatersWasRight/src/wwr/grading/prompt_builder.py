"""Builds the grading prompt sent to the MLLM.

Unlike the old notebooks' `get_interpretation(ex_id)` (a hardcoded per-exercise
if/elif ladder), `interpretation_hint` is authored data that comes from the
exercise's config -- this function is exercise-agnostic.
"""

from __future__ import annotations

import json


def build_grader_prompt(instruction: str, rubric: dict, interpretation_hint: str, max_score: float) -> str:
    return f"""You MUST output ONLY valid JSON.

Instruction:
{instruction}

Rubric:
{json.dumps(rubric)}

Interpretation guidance:
{interpretation_hint}

GENERAL RULES:
- Evaluate EACH rule independently
- Assign full points or zero per rule (no partial credit within a rule)
- Provide a concise, scientific explanation per rule

Output format:
{{
  "total_score": number,
  "max_score": {max_score},
  "rules": [
    {{
      "rule_id": "...",
      "satisfied": true/false,
      "points_awarded": number,
      "max_points": number,
      "explanation": "..."
    }}
  ]
}}
"""


def build_ablation_prompts(instruction: str, rubric: dict, max_score: float) -> dict[str, str]:
    """Four prompt variants for ablation analysis: with everything, with the
    rubric removed, with the instruction removed, and image-only (neither).
    """
    output_spec = (
        f'Output: {{"total_score": number, "max_score": {max_score}, "rules": []}}'
    )
    return {
        "full": (
            "You MUST output ONLY valid JSON.\n"
            f"Instruction: {instruction}\n"
            f"Rubric: {json.dumps(rubric)}\n"
            f"{output_spec}"
        ),
        "no_rubric": (
            "You MUST output ONLY valid JSON.\n"
            f"Instruction: {instruction}\n"
            f"Grade this graph 0-{max_score} based on the instruction only.\n"
            f"{output_spec}"
        ),
        "no_instr": (
            "You MUST output ONLY valid JSON.\n"
            f"Rubric: {json.dumps(rubric)}\n"
            f"{output_spec}"
        ),
        "image_only": (
            "You MUST output ONLY valid JSON.\n"
            f"Grade this graph 0-{max_score} based on how mathematically correct it looks.\n"
            f"{output_spec}"
        ),
    }
