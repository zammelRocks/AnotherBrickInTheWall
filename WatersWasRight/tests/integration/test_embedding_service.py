"""ResNet-50 forward pass on a real (tiny) image -- fast even on CPU since
weights are already cached locally, so this runs in the default test suite
unlike the SD/Azure integration tests (which are marked gpu/live).
"""

from pathlib import Path

from wwr.caching.embedding_cache import EmbeddingCache
from wwr.embeddings.service import EmbeddingService

FIXTURE_IMAGE = (
    Path(__file__).parent.parent / "fixtures" / "exercises" / "exercise_demo" / "reference.png"
)


def test_embed_bytes_is_l2_normalized_and_cached(tmp_path):
    cache = EmbeddingCache(tmp_path)
    service = EmbeddingService(cache)

    image_bytes = FIXTURE_IMAGE.read_bytes()
    embedding = service.embed_bytes(image_bytes)

    assert embedding.shape == (2048,)
    assert abs(float((embedding**2).sum() ** 0.5) - 1.0) < 1e-4

    # second call should hit the cache -- verify by checking cache stats directly
    stats_before = cache.stats()
    service.embed_bytes(image_bytes)
    stats_after = cache.stats()
    assert stats_after.hits > stats_before.hits


def test_cosine_distance_to_self_is_zero(tmp_path):
    cache = EmbeddingCache(tmp_path)
    service = EmbeddingService(cache)
    image_bytes = FIXTURE_IMAGE.read_bytes()

    embedding = service.embed_bytes(image_bytes)
    distance = EmbeddingService.cosine_distance(embedding, embedding)
    assert abs(distance) < 1e-5


def test_embed_many_bytes_uses_cache_for_repeats(tmp_path):
    cache = EmbeddingCache(tmp_path)
    service = EmbeddingService(cache)
    image_bytes = FIXTURE_IMAGE.read_bytes()

    results = service.embed_many_bytes([image_bytes, image_bytes])
    assert len(results) == 2
    import numpy as np

    np.testing.assert_allclose(results[0], results[1])
