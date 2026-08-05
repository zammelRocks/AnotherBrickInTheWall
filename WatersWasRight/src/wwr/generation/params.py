"""Sampling helpers for generation parameters.

Kept separate from domain.models.GenerationParams (the plain record) so the
sampling strategy can be swapped/extended without touching the record type
that caching/generation_cache.py and the optimizers also depend on.
"""

from __future__ import annotations

import random

from wwr.domain.models import GenerationParams


def sample_uniform_strengths(
    bounds: tuple[float, float], n: int, rng: random.Random | None = None
) -> list[float]:
    rng = rng or random.Random()
    lo, hi = bounds
    return [rng.uniform(lo, hi) for _ in range(n)]


def warm_start_params(
    bounds: tuple[float, float],
    n: int,
    guidance_scale: float,
    num_inference_steps: int,
    seed_base: int | None = None,
    rng: random.Random | None = None,
) -> list[GenerationParams]:
    """Uniform-random strength samples across the search bounds -- the
    initial baseline round before BO/Optuna start targeting failure modes.
    """
    strengths = sample_uniform_strengths(bounds, n, rng=rng)
    return [
        GenerationParams(
            strength=strength,
            guidance_scale=guidance_scale,
            num_inference_steps=num_inference_steps,
            seed=(seed_base + i) if seed_base is not None else None,
        )
        for i, strength in enumerate(strengths)
    ]
