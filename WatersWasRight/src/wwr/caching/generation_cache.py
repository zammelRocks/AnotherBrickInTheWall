"""Cache for generated images + their generation metadata.

Business logic (generation/) never touches FilesystemBlobCache/
FilesystemJsonCache directly -- it only ever calls GenerationCache.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from wwr.caching.filesystem import FilesystemBlobCache, FilesystemJsonCache
from wwr.caching.protocol import CacheStats
from wwr.domain.ids import generation_key, image_content_hash


@dataclass(frozen=True)
class GenerationCacheHit:
    key: str
    image_bytes: bytes
    image_hash: str
    metadata: dict


class GenerationCache:
    def __init__(self, cache_root: str | Path):
        cache_root = Path(cache_root)
        self._blobs = FilesystemBlobCache(cache_root / "generation", extension="png")
        self._meta = FilesystemJsonCache(cache_root / "generation_meta")

    def get_or_none(
        self, exercise_id: str, params: object, round_index: int, sample_index: int
    ) -> GenerationCacheHit | None:
        key = generation_key(exercise_id, params, round_index, sample_index)
        image_bytes = self._blobs.get(key)
        if image_bytes is None:
            return None
        metadata = self._meta.get(key) or {}
        return GenerationCacheHit(
            key=key,
            image_bytes=image_bytes,
            image_hash=metadata.get("image_hash", image_content_hash(image_bytes)),
            metadata=metadata,
        )

    def put(
        self,
        exercise_id: str,
        params: object,
        round_index: int,
        sample_index: int,
        image_bytes: bytes,
        metadata: dict,
        mirror_to: Path | None = None,
    ) -> GenerationCacheHit:
        """Store the image + metadata in the content-addressed cache, and --
        if `mirror_to` is given -- also write the same bytes to the run's
        official synthetic-data output path. One call, two destinations;
        this is what makes the synthetic data folder require no separate
        post-hoc copy step.
        """
        key = generation_key(exercise_id, params, round_index, sample_index)
        image_hash = image_content_hash(image_bytes)
        full_metadata = {**metadata, "image_hash": image_hash}

        self._blobs.set(key, image_bytes)
        self._meta.set(key, full_metadata)

        if mirror_to is not None:
            mirror_to.parent.mkdir(parents=True, exist_ok=True)
            mirror_to.write_bytes(image_bytes)

        return GenerationCacheHit(key=key, image_bytes=image_bytes, image_hash=image_hash, metadata=full_metadata)

    def stats(self) -> CacheStats:
        return self._blobs.stats()
