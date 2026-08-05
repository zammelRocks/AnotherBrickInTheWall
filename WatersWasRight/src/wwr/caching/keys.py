"""Cache-key construction, re-exported from wwr.domain.ids.

Key derivation lives in domain/ids.py (so grading/ and embeddings/ can use it
without importing the caching package), but callers of the caching layer
import it from here for convenience and discoverability.
"""

from wwr.domain.ids import (
    embedding_key,
    generation_key,
    grading_key,
    image_content_hash,
    image_content_hash_from_path,
    prompt_version_hash,
)

__all__ = [
    "embedding_key",
    "generation_key",
    "grading_key",
    "image_content_hash",
    "image_content_hash_from_path",
    "prompt_version_hash",
]
