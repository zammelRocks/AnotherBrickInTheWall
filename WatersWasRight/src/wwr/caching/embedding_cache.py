"""Cache for ResNet-50 image embeddings, keyed by image content hash so
moved/copied/renamed files don't bust the cache (unlike the old notebooks'
path-keyed NPZ cache).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from wwr.caching.filesystem import NpzEmbeddingCache
from wwr.caching.protocol import CacheStats
from wwr.domain.ids import embedding_key


class EmbeddingCache:
    def __init__(self, cache_root: str | Path):
        self._npz = NpzEmbeddingCache(Path(cache_root) / "embeddings")

    def get_or_none(self, image_hash: str, encoder_version: str) -> np.ndarray | None:
        return self._npz.get(embedding_key(image_hash, encoder_version))

    def put(self, image_hash: str, encoder_version: str, embedding: np.ndarray) -> None:
        self._npz.set(embedding_key(image_hash, encoder_version), embedding)

    def put_many(self, items: list[tuple[str, str, np.ndarray]]) -> None:
        """items: (image_hash, encoder_version, embedding) triples. Grouped
        by shard internally so an embedding batch results in one write per
        shard touched, not one write per image.
        """
        batch = {embedding_key(image_hash, encoder_version): emb for image_hash, encoder_version, emb in items}
        self._npz.set_many(batch)

    def stats(self) -> CacheStats:
        return self._npz.stats()
