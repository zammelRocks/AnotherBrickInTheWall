"""Computes the canonical XAI output path so callers write attribution
images directly to their final location -- the folder organization *is*
the write path, not a post-hoc sort.
"""

from __future__ import annotations

from pathlib import Path

VALID_CATEGORIES = ("confusing", "robust_to_noise")
VALID_METHODS = ("saliency", "gradcam", "lime", "ablation")


def xai_output_path(xai_dir: str | Path, category: str, method: str, image_stem: str, suffix: str = "png") -> Path:
    if category not in VALID_CATEGORIES:
        raise ValueError(f"unknown XAI category {category!r}, expected one of {VALID_CATEGORIES}")
    if method not in VALID_METHODS:
        raise ValueError(f"unknown XAI method {method!r}, expected one of {VALID_METHODS}")

    path = Path(xai_dir) / category / method / f"{image_stem}.{suffix}"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
