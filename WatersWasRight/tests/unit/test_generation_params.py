import random

from wwr.generation.params import sample_uniform_strengths, warm_start_params


def test_sample_uniform_strengths_within_bounds():
    rng = random.Random(42)
    strengths = sample_uniform_strengths((0.2, 0.65), n=50, rng=rng)
    assert len(strengths) == 50
    assert all(0.2 <= s <= 0.65 for s in strengths)


def test_sample_uniform_strengths_is_reproducible_with_same_seed():
    a = sample_uniform_strengths((0.2, 0.65), n=10, rng=random.Random(7))
    b = sample_uniform_strengths((0.2, 0.65), n=10, rng=random.Random(7))
    assert a == b


def test_warm_start_params_assigns_incrementing_seeds():
    params = warm_start_params(
        bounds=(0.2, 0.65),
        n=5,
        guidance_scale=6.5,
        num_inference_steps=20,
        seed_base=100,
        rng=random.Random(1),
    )
    assert len(params) == 5
    assert [p.seed for p in params] == [100, 101, 102, 103, 104]
    assert all(p.guidance_scale == 6.5 for p in params)
    assert all(p.num_inference_steps == 20 for p in params)
    assert all(0.2 <= p.strength <= 0.65 for p in params)


def test_warm_start_params_seed_none_by_default():
    params = warm_start_params(
        bounds=(0.2, 0.65), n=3, guidance_scale=6.5, num_inference_steps=20, rng=random.Random(1)
    )
    assert all(p.seed is None for p in params)
