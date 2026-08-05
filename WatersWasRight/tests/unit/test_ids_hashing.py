from wwr.domain.ids import (
    embedding_key,
    generation_key,
    grading_key,
    image_content_hash,
    prompt_version_hash,
)


def test_image_content_hash_is_stable_and_content_addressed():
    a = image_content_hash(b"same bytes")
    b = image_content_hash(b"same bytes")
    c = image_content_hash(b"different bytes")

    assert a == b
    assert a != c
    assert a.startswith("sha256:")


def test_prompt_version_hash_changes_when_rubric_changes():
    base = prompt_version_hash({"max_score": 10}, "do the thing", "hint", "v1")
    changed_rubric = prompt_version_hash({"max_score": 20}, "do the thing", "hint", "v1")
    changed_template = prompt_version_hash({"max_score": 10}, "do the thing", "hint", "v2")

    assert base != changed_rubric
    assert base != changed_template


def test_prompt_version_hash_key_order_independent():
    a = prompt_version_hash({"a": 1, "b": 2}, "instr", "hint", "v1")
    b = prompt_version_hash({"b": 2, "a": 1}, "instr", "hint", "v1")
    assert a == b


def test_generation_key_distinguishes_round_and_sample():
    class Params:
        def __init__(self, strength):
            self.strength = strength

    k1 = generation_key("ex1", Params(0.3), round_index=0, sample_index=0)
    k2 = generation_key("ex1", Params(0.3), round_index=0, sample_index=1)
    k3 = generation_key("ex1", Params(0.3), round_index=1, sample_index=0)

    assert len({k1, k2, k3}) == 3


def test_embedding_and_grading_keys_are_deterministic():
    e1 = embedding_key("sha256:abc", "resnet50-v1")
    e2 = embedding_key("sha256:abc", "resnet50-v1")
    e3 = embedding_key("sha256:abc", "resnet50-v2")
    assert e1 == e2
    assert e1 != e3

    g1 = grading_key("sha256:abc", "promptv1", "gpt-5.1")
    g2 = grading_key("sha256:abc", "promptv1", "gpt-5.1")
    assert g1 == g2
