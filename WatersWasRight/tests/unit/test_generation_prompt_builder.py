from wwr.generation.prompt_builder import build_sd_prompt, rule_to_phrase


def test_rule_to_phrase_gt():
    phrase = rule_to_phrase({"quantity": "f", "relation": "gt", "expected": 0.1})
    assert phrase == "the curve's value clearly above 0.1"


def test_rule_to_phrase_eq():
    phrase = rule_to_phrase({"quantity": "f", "relation": "eq", "expected": 0})
    assert phrase == "the curve's value flat at 0"


def test_rule_to_phrase_slope_lt():
    phrase = rule_to_phrase({"quantity": "dfdx", "relation": "lt", "expected": -0.1})
    assert phrase == "the curve's slope clearly below -0.1"


def test_rule_to_phrase_curvature():
    phrase = rule_to_phrase({"quantity": "d2fdx2", "relation": "ge", "expected": 0})
    assert phrase == "the curve's curvature at or above 0"


def test_build_sd_prompt_includes_style_and_all_rule_phrases():
    rubric = {
        "max_score": 10,
        "rules": [
            {"id": "forward", "points": 3, "quantity": "f", "relation": "gt", "expected": 0.1},
            {"id": "parking", "points": 4, "quantity": "f", "relation": "eq", "expected": 0},
        ],
    }
    prompt = build_sd_prompt(rubric)
    assert "hand-drawn student sketch" in prompt
    assert "clearly above 0.1" in prompt
    assert "flat at 0" in prompt


def test_build_sd_prompt_with_no_rules_returns_base_style_only():
    prompt = build_sd_prompt({"max_score": 0, "rules": []})
    assert prompt == "hand-drawn student sketch of a physics graph, pencil on graph paper, slight imperfections, natural handwriting jitter"
