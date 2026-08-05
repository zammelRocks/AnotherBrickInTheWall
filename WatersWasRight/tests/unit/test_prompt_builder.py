from wwr.grading.prompt_builder import build_ablation_prompts, build_grader_prompt


def test_build_grader_prompt_includes_all_inputs():
    prompt = build_grader_prompt(
        instruction="Draw a velocity graph.",
        rubric={"max_score": 10, "rules": []},
        interpretation_hint="f = velocity, DO NOT use slope",
        max_score=10,
    )
    assert "Draw a velocity graph." in prompt
    assert '"max_score": 10' in prompt
    assert "DO NOT use slope" in prompt
    assert "total_score" in prompt


def test_build_ablation_prompts_has_exactly_four_variants():
    prompts = build_ablation_prompts(
        instruction="Draw a velocity graph.",
        rubric={"max_score": 10, "rules": [{"id": "a"}]},
        max_score=10,
    )
    assert set(prompts.keys()) == {"full", "no_rubric", "no_instr", "image_only"}


def test_ablation_no_rubric_excludes_rubric_but_keeps_instruction():
    prompts = build_ablation_prompts(
        instruction="UNIQUE_INSTRUCTION_TEXT",
        rubric={"UNIQUE_RUBRIC_KEY": "UNIQUE_RUBRIC_VALUE"},
        max_score=10,
    )
    assert "UNIQUE_INSTRUCTION_TEXT" in prompts["no_rubric"]
    assert "UNIQUE_RUBRIC_VALUE" not in prompts["no_rubric"]


def test_ablation_no_instr_excludes_instruction_but_keeps_rubric():
    prompts = build_ablation_prompts(
        instruction="UNIQUE_INSTRUCTION_TEXT",
        rubric={"UNIQUE_RUBRIC_KEY": "UNIQUE_RUBRIC_VALUE"},
        max_score=10,
    )
    assert "UNIQUE_INSTRUCTION_TEXT" not in prompts["no_instr"]
    assert "UNIQUE_RUBRIC_VALUE" in prompts["no_instr"]


def test_ablation_image_only_excludes_both():
    prompts = build_ablation_prompts(
        instruction="UNIQUE_INSTRUCTION_TEXT",
        rubric={"UNIQUE_RUBRIC_KEY": "UNIQUE_RUBRIC_VALUE"},
        max_score=10,
    )
    assert "UNIQUE_INSTRUCTION_TEXT" not in prompts["image_only"]
    assert "UNIQUE_RUBRIC_VALUE" not in prompts["image_only"]
