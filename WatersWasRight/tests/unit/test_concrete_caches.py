from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from wwr.caching.embedding_cache import EmbeddingCache
from wwr.caching.generation_cache import GenerationCache
from wwr.caching.grading_cache import GradingCache
from wwr.caching.model_store import SurrogateModelStore
from wwr.domain.models import GradingResult, RuleBreakdown


@dataclass(frozen=True)
class FakeParams:
    strength: float


def test_generation_cache_miss_then_put_then_hit(tmp_path):
    cache = GenerationCache(tmp_path)
    params = FakeParams(strength=0.3)

    assert cache.get_or_none("ex1", params, round_index=0, sample_index=0) is None

    hit = cache.put("ex1", params, 0, 0, image_bytes=b"pngbytes", metadata={"foo": "bar"})
    assert hit.image_hash.startswith("sha256:")

    fetched = cache.get_or_none("ex1", params, 0, 0)
    assert fetched is not None
    assert fetched.image_bytes == b"pngbytes"
    assert fetched.metadata["foo"] == "bar"
    assert fetched.image_hash == hit.image_hash


def test_generation_cache_mirrors_to_output_dir(tmp_path):
    cache_root = tmp_path / "cache"
    output_dir = tmp_path / "output" / "round_0"
    cache = GenerationCache(cache_root)
    params = FakeParams(strength=0.4)

    mirror_path = output_dir / "img_0000.png"
    cache.put("ex1", params, 0, 0, image_bytes=b"hello", metadata={}, mirror_to=mirror_path)

    assert mirror_path.exists()
    assert mirror_path.read_bytes() == b"hello"


def test_generation_cache_distinguishes_sample_index(tmp_path):
    cache = GenerationCache(tmp_path)
    params = FakeParams(strength=0.3)
    cache.put("ex1", params, 0, 0, b"a", {})
    cache.put("ex1", params, 0, 1, b"b", {})

    assert cache.get_or_none("ex1", params, 0, 0).image_bytes == b"a"
    assert cache.get_or_none("ex1", params, 0, 1).image_bytes == b"b"


def test_embedding_cache_roundtrip(tmp_path):
    cache = EmbeddingCache(tmp_path)
    vec = np.random.rand(2048).astype(np.float32)

    assert cache.get_or_none("sha256:abc", "resnet50-v1") is None
    cache.put("sha256:abc", "resnet50-v1", vec)
    result = cache.get_or_none("sha256:abc", "resnet50-v1")
    np.testing.assert_allclose(result, vec)


def test_embedding_cache_different_encoder_version_is_separate_entry(tmp_path):
    cache = EmbeddingCache(tmp_path)
    v1 = np.array([1.0, 2.0])
    v2 = np.array([3.0, 4.0])
    cache.put("sha256:abc", "resnet50-v1", v1)
    cache.put("sha256:abc", "resnet50-v2", v2)

    np.testing.assert_allclose(cache.get_or_none("sha256:abc", "resnet50-v1"), v1)
    np.testing.assert_allclose(cache.get_or_none("sha256:abc", "resnet50-v2"), v2)


def test_embedding_cache_put_many(tmp_path):
    cache = EmbeddingCache(tmp_path)
    items = [(f"sha256:{i}", "resnet50-v1", np.array([float(i)])) for i in range(5)]
    cache.put_many(items)

    for image_hash, version, expected in items:
        np.testing.assert_allclose(cache.get_or_none(image_hash, version), expected)


def _make_grading_result(model_deployment="gpt-5.1") -> GradingResult:
    return GradingResult(
        image_path=Path("round_0/img_0000.png"),
        image_hash="sha256:abc",
        prompt_variant="full",
        total_score=7,
        max_score=10,
        rules=(
            RuleBreakdown("forward", True, 3, 3, "ok"),
            RuleBreakdown("parking", True, 4, 4, "ok"),
        ),
        model_deployment=model_deployment,
        graded_at="2026-08-05T00:00:00",
    )


def test_grading_cache_roundtrip(tmp_path):
    cache = GradingCache(tmp_path)
    result = _make_grading_result()

    assert cache.get_or_none("sha256:abc", "promptv1", "gpt-5.1") is None
    cache.put("sha256:abc", "promptv1", result)

    fetched = cache.get_or_none("sha256:abc", "promptv1", "gpt-5.1")
    assert fetched is not None
    assert fetched.total_score == 7
    assert fetched.max_score == 10
    assert fetched.score_ratio == 0.7
    assert len(fetched.rules) == 2
    assert fetched.rules[0].rule_id == "forward"


def test_grading_cache_different_prompt_version_is_separate_entry(tmp_path):
    cache = GradingCache(tmp_path)
    result = _make_grading_result()
    cache.put("sha256:abc", "promptv1", result)

    assert cache.get_or_none("sha256:abc", "promptv2", "gpt-5.1") is None


def test_surrogate_model_store_versions_and_loads_latest(tmp_path):
    store = SurrogateModelStore(tmp_path)
    assert store.load_latest() is None
    assert store.list_versions() == []

    v1 = store.save({"weight": [1, 2, 3]}, metrics={"mse": 0.05}, training_data_hash="hashA")
    assert v1 == "v1"

    v2 = store.save({"weight": [4, 5, 6]}, metrics={"mse": 0.03}, training_data_hash="hashB")
    assert v2 == "v2"

    assert store.list_versions() == ["v1", "v2"]

    state_dict, meta = store.load_latest()
    assert state_dict == {"weight": [4, 5, 6]}
    assert meta["metrics"]["mse"] == 0.03

    state_dict_v1, meta_v1 = store.load("v1")
    assert state_dict_v1 == {"weight": [1, 2, 3]}
    assert meta_v1["training_data_hash"] == "hashA"


def test_surrogate_model_store_missing_version_raises(tmp_path):
    store = SurrogateModelStore(tmp_path)
    with pytest.raises(FileNotFoundError):
        store.load("v99")
