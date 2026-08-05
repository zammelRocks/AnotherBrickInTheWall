"""Real Stable Diffusion generation, marked gpu so it's skipped by default
(heavy model load + real GPU compute). Run explicitly with:
    pytest tests/integration/test_sd_generation_smoke.py -m gpu
"""

from pathlib import Path

import pytest
from PIL import Image

from wwr.domain.models import GenerationParams
from wwr.generation.sd_pipeline import SDGenerator
from wwr.workers.sd_worker import make_sd_worker_pool

FIXTURE_IMAGE = (
    Path(__file__).parent.parent / "fixtures" / "exercises" / "exercise_demo" / "reference.png"
)

pytestmark = pytest.mark.gpu


def test_sd_generator_produces_a_valid_png():
    generator = SDGenerator()
    params = GenerationParams(strength=0.3, guidance_scale=6.5, num_inference_steps=8, seed=0)

    image_bytes = generator.generate_bytes(
        FIXTURE_IMAGE.read_bytes(), "hand-drawn pencil sketch of a graph", params
    )

    from io import BytesIO

    out = Image.open(BytesIO(image_bytes))
    assert out.size == (512, 512)
    assert out.mode in ("RGB", "RGBA")


def test_sd_worker_pool_stays_resident_across_two_jobs():
    """Second job should be much faster than the first, since the pipeline
    is loaded once at worker startup rather than per-call.
    """
    import time

    pool = make_sd_worker_pool(pool_size=1)
    pool.start()
    try:
        params = GenerationParams(strength=0.3, guidance_scale=6.5, num_inference_steps=8, seed=0)
        payload = {
            "reference_image_bytes": FIXTURE_IMAGE.read_bytes(),
            "prompt": "hand-drawn pencil sketch of a graph",
            "params": params,
        }

        job1 = pool.submit(payload)
        t0 = time.monotonic()
        result1 = pool.result(job1, timeout=300)
        first_duration = time.monotonic() - t0
        assert result1.status.value == "done"

        job2 = pool.submit(payload)
        t0 = time.monotonic()
        result2 = pool.result(job2, timeout=300)
        second_duration = time.monotonic() - t0
        assert result2.status.value == "done"

        # first call pays for model load; second should be noticeably faster
        assert second_duration < first_duration
    finally:
        pool.stop()
