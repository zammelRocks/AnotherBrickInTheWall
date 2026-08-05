"""Embedding computation service: cache-aware, lazy-loads the encoder so
importing this module doesn't force a model load until an embedding is
actually needed.
"""

from __future__ import annotations

from io import BytesIO

import numpy as np
from PIL import Image

from wwr.caching.embedding_cache import EmbeddingCache
from wwr.domain.ids import image_content_hash
from wwr.embeddings.resnet_encoder import ENCODER_VERSION, ResNetEncoder, build_preprocess


class EmbeddingService:
    def __init__(self, cache: EmbeddingCache, device: str = "cpu", encoder_version: str = ENCODER_VERSION):
        self._cache = cache
        self._device = device
        self._encoder_version = encoder_version
        self._encoder: ResNetEncoder | None = None
        self._preprocess = build_preprocess()

    def _ensure_encoder(self) -> ResNetEncoder:
        if self._encoder is None:
            self._encoder = ResNetEncoder().to(self._device).eval()
        return self._encoder

    def _compute(self, image_bytes: bytes) -> np.ndarray:
        import torch

        encoder = self._ensure_encoder()
        img = Image.open(BytesIO(image_bytes)).convert("RGB")
        tensor = self._preprocess(img).unsqueeze(0).to(self._device)
        with torch.no_grad():
            feat = encoder(tensor).cpu().numpy().squeeze()
        norm = float(np.linalg.norm(feat)) + 1e-9
        return (feat / norm).astype(np.float32)

    def embed_bytes(self, image_bytes: bytes) -> np.ndarray:
        image_hash = image_content_hash(image_bytes)
        cached = self._cache.get_or_none(image_hash, self._encoder_version)
        if cached is not None:
            return cached
        embedding = self._compute(image_bytes)
        self._cache.put(image_hash, self._encoder_version, embedding)
        return embedding

    def embed_many_bytes(self, images: list[bytes]) -> list[np.ndarray]:
        hashes = [image_content_hash(b) for b in images]
        out: list[np.ndarray | None] = [None] * len(images)
        to_compute: list[tuple[int, str, bytes]] = []

        for i, (image_hash, image_bytes) in enumerate(zip(hashes, images)):
            cached = self._cache.get_or_none(image_hash, self._encoder_version)
            if cached is not None:
                out[i] = cached
            else:
                to_compute.append((i, image_hash, image_bytes))

        if to_compute:
            new_items = []
            for i, image_hash, image_bytes in to_compute:
                embedding = self._compute(image_bytes)
                out[i] = embedding
                new_items.append((image_hash, self._encoder_version, embedding))
            self._cache.put_many(new_items)

        return out  # type: ignore[return-value]

    @staticmethod
    def cosine_distance(embedding_a: np.ndarray, embedding_b: np.ndarray) -> float:
        """Both embeddings are assumed L2-normalized already (embed_bytes /
        embed_many_bytes always return normalized vectors), so this is just
        1 - dot product.
        """
        return float(1.0 - np.dot(embedding_a, embedding_b))
