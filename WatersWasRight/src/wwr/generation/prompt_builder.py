"""Builds the Stable Diffusion img2img prompt from a rubric's rules, so the
generator is steered toward variants that actually exercise the rubric
(rather than a generic hand-drawn-graph prompt with no rule awareness).
"""

from __future__ import annotations

_RELATION_PHRASES = {
    "gt": "clearly above {expected}",
    "ge": "at or above {expected}",
    "lt": "clearly below {expected}",
    "le": "at or below {expected}",
    "eq": "flat at {expected}",
}

_QUANTITY_LABELS = {
    "f": "the curve's value",
    "dfdx": "the curve's slope",
    "d2fdx2": "the curve's curvature",
}

_BASE_STYLE = (
    "hand-drawn student sketch of a physics graph, pencil on graph paper, "
    "slight imperfections, natural handwriting jitter"
)


def rule_to_phrase(rule: dict) -> str:
    quantity = _QUANTITY_LABELS.get(rule["quantity"], rule["quantity"])
    relation_phrase = _RELATION_PHRASES.get(rule["relation"], rule["relation"])
    return f"{quantity} {relation_phrase.format(expected=rule['expected'])}"


def build_sd_prompt(rubric: dict) -> str:
    rules = rubric.get("rules", [])
    phrases = [rule_to_phrase(r) for r in rules]
    if not phrases:
        return _BASE_STYLE
    return _BASE_STYLE + "; " + "; ".join(phrases)
