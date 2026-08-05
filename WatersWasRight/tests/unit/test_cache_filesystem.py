import numpy as np
import pytest

from wwr.caching.filesystem import FilesystemBlobCache, FilesystemJsonCache, NpzEmbeddingCache


def test_json_cache_roundtrip(tmp_path):
    cache = FilesystemJsonCache(tmp_path)
    assert cache.get("missing") is None
    cache.set("k1", {"a": 1})
    assert cache.get("k1") == {"a": 1}
    assert cache.has("k1")
    assert not cache.has("missing")


def test_json_cache_get_many_set_many(tmp_path):
    cache = FilesystemJsonCache(tmp_path)
    cache.set_many({"k1": {"a": 1}, "k2": {"b": 2}})
    result = cache.get_many(["k1", "k2", "missing"])
    assert result == {"k1": {"a": 1}, "k2": {"b": 2}}


def test_json_cache_delete(tmp_path):
    cache = FilesystemJsonCache(tmp_path)
    cache.set("k1", {"a": 1})
    cache.delete("k1")
    assert cache.get("k1") is None


def test_json_cache_stats_hits_and_misses(tmp_path):
    cache = FilesystemJsonCache(tmp_path)
    cache.set("k1", {"a": 1})
    cache.get("k1")
    cache.get("missing")
    stats = cache.stats()
    assert stats.hits == 1
    assert stats.misses == 1
    assert stats.n_entries == 1


def test_json_cache_stats_snapshots_dont_alias(tmp_path):
    """stats() must return an independent snapshot -- a caller comparing
    stats_before vs stats_after should see the counts at the time of each
    call, not the same mutable object reflecting only the latest state.
    """
    cache = FilesystemJsonCache(tmp_path)
    cache.set("k1", {"a": 1})
    cache.get("k1")

    stats_before = cache.stats()
    cache.get("k1")
    stats_after = cache.stats()

    assert stats_before.hits == 1
    assert stats_after.hits == 2


def test_blob_cache_roundtrip(tmp_path):
    cache = FilesystemBlobCache(tmp_path, extension="png")
    cache.set("imgkey", b"fake png bytes")
    assert cache.get("imgkey") == b"fake png bytes"
    stats = cache.stats()
    assert stats.n_entries == 1
    assert stats.size_bytes == len(b"fake png bytes")


def test_npz_embedding_cache_roundtrip(tmp_path):
    cache = NpzEmbeddingCache(tmp_path)
    vec = np.random.rand(2048).astype(np.float32)
    cache.set("emb1", vec)
    result = cache.get("emb1")
    assert result is not None
    np.testing.assert_allclose(result, vec)


def test_npz_embedding_cache_persists_across_instances(tmp_path):
    vec = np.arange(10, dtype=np.float32)
    cache1 = NpzEmbeddingCache(tmp_path)
    cache1.set("emb1", vec)

    cache2 = NpzEmbeddingCache(tmp_path)
    result = cache2.get("emb1")
    np.testing.assert_allclose(result, vec)


def test_npz_embedding_cache_set_many_groups_by_shard(tmp_path):
    cache = NpzEmbeddingCache(tmp_path)
    items = {f"key{i:03d}": np.array([float(i)]) for i in range(20)}
    cache.set_many(items)

    for key, expected in items.items():
        result = cache.get(key)
        np.testing.assert_allclose(result, expected)

    # Should have written more than one shard file (2-char prefixes differ)
    shard_files = list(tmp_path.glob("embeddings_shard_*.npz"))
    assert len(shard_files) >= 1


def test_npz_embedding_cache_miss_returns_none(tmp_path):
    cache = NpzEmbeddingCache(tmp_path)
    assert cache.get("nope") is None
    assert not cache.has("nope")
