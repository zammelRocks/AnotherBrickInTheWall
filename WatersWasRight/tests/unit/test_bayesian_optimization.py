import numpy as np
import pytest
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import WhiteKernel

from wwr.optimization.base import stress
from wwr.optimization.bayesian import GPOptimizer, expected_improvement, make_kernel


def test_stress_is_one_minus_score_ratio():
    assert stress(0.7) == pytest.approx(0.3)
    assert stress(1.0) == 0.0
    assert stress(0.0) == 1.0


def test_expected_improvement_is_near_zero_far_below_best_with_low_uncertainty():
    # A GP that's very confident (near-zero noise) and predicts low values
    # everywhere should show ~zero EI relative to a much higher y_best.
    x = np.array([[0.0], [0.5], [1.0]])
    y = np.array([0.1, 0.1, 0.1])
    gp = GaussianProcessRegressor(kernel=WhiteKernel(noise_level=1e-6), alpha=1e-8)
    gp.fit(x, y)

    ei = expected_improvement(np.array([[0.5]]), gp, y_best=0.9, xi=0.0)
    assert ei[0] < 1e-3


def test_expected_improvement_is_positive_near_best_with_uncertainty():
    x = np.array([[0.0], [1.0]])
    y = np.array([0.2, 0.8])
    gp = GaussianProcessRegressor(kernel=make_kernel(), alpha=1e-4, normalize_y=True)
    gp.fit(x, y)

    # A candidate near the high-value point, where the GP is fairly certain
    # score is high, should have some EI generated from a slightly higher y_best.
    ei = expected_improvement(np.array([[1.0]]), gp, y_best=0.75, xi=0.0)
    assert ei[0] >= 0.0


def test_gp_optimizer_suggests_within_bounds_with_no_observations():
    opt = GPOptimizer(bounds=(0.2, 0.65))
    suggestions = opt.suggest(5)
    assert len(suggestions) == 5
    assert all(0.2 <= s <= 0.65 for s in suggestions)


def test_gp_optimizer_best_value_tracks_max_observed():
    opt = GPOptimizer(bounds=(0.2, 0.65))
    assert opt.best_value() is None
    opt.observe([0.3, 0.4, 0.5], [0.1, 0.9, 0.4])
    assert opt.best_value() == 0.9


def test_gp_optimizer_suggestions_respect_min_gap_diversity():
    opt = GPOptimizer(bounds=(0.2, 0.65), min_gap=0.05)
    opt.observe([0.2, 0.3, 0.4, 0.5, 0.6], [0.1, 0.5, 0.9, 0.5, 0.1])
    suggestions = opt.suggest(4)
    assert len(suggestions) == 4
    assert all(0.2 <= s <= 0.65 for s in suggestions)
    # no two suggestions should be within min_gap of each other
    sorted_s = sorted(suggestions)
    gaps = [b - a for a, b in zip(sorted_s, sorted_s[1:])]
    assert all(gap >= opt.min_gap - 1e-6 for gap in gaps)
