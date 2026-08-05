from pathlib import Path

import pytest

from wwr.grading.parsing import GradingParseError, build_grading_result, extract_json, parse_grading_response


def test_extract_json_from_prose_wrapped_response():
    text = 'Sure, here is the grading:\n{"total_score": 7, "max_score": 10, "rules": []}\nHope that helps!'
    result = extract_json(text)
    assert result == {"total_score": 7, "max_score": 10, "rules": []}


def test_extract_json_returns_none_when_no_json_present():
    assert extract_json("no json here at all") is None


def test_extract_json_returns_none_on_invalid_json():
    assert extract_json("{not valid json,,,}") is None


def test_parse_grading_response_happy_path():
    text = '{"total_score": 8, "max_score": 10, "rules": [{"rule_id": "a", "satisfied": true}]}'
    total, max_score, rules = parse_grading_response(text)
    assert total == 8.0
    assert max_score == 10.0
    assert rules == [{"rule_id": "a", "satisfied": True}]


def test_parse_grading_response_raises_on_missing_json():
    with pytest.raises(GradingParseError):
        parse_grading_response("not json")


def test_parse_grading_response_raises_on_missing_score_fields():
    with pytest.raises(GradingParseError):
        parse_grading_response('{"rules": []}')


def test_parse_grading_response_raises_when_rules_not_a_list():
    with pytest.raises(GradingParseError):
        parse_grading_response('{"total_score": 1, "max_score": 1, "rules": "oops"}')


def test_build_grading_result_produces_domain_object():
    text = (
        '{"total_score": 7, "max_score": 10, "rules": '
        '[{"rule_id": "forward", "satisfied": true, "points_awarded": 3, '
        '"max_points": 3, "explanation": "ok"}]}'
    )
    result = build_grading_result(
        image_path=Path("round_0/img_0000.png"),
        image_bytes=b"fake image bytes",
        response_text=text,
        prompt_variant="full",
        model_deployment="gpt-5.1",
        graded_at="2026-08-05T00:00:00+00:00",
    )
    assert result.total_score == 7
    assert result.max_score == 10
    assert result.score_ratio == 0.7
    assert len(result.rules) == 1
    assert result.rules[0].rule_id == "forward"
    assert result.image_hash.startswith("sha256:")
