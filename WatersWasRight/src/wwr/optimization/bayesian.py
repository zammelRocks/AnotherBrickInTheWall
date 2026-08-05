"""Bayesian Optimization (GP + Expected Improvement) over the strength
parameter, targeting Confusing Images: realistic-looking variants the
grader unexpectedly scores low (high `stress`).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern


def make_kernel(nu: float = 2.5):
    return ConstantKernel(1.0, (1e-3, 10.0)) * Matern(length_scale=0.05, length_scale_bounds=(1e-3, 1.0), nu=nu)


def expected_improvement(
    x_candidates: np.ndarray, gp: GaussianProcessRegressor, y_best: float, xi: float = 0.01
) -> np.ndarray:
    """EI(x) = (mu - y_best - xi) * Phi(Z) + sigma * phi(Z), Z = (mu - y_best - xi) / sigma."""
    mu, sigma = gp.predict(x_candidates, return_std=True)
    sigma = np.maximum(sigma, 1e-9)
    improvement = mu - y_best - xi
    z = improvement / sigma
    ei = improvement * norm.cdf(z) + sigma * norm.pdf(z)
    ei[sigma < 1e-9] = 0.0
    return ei


class GPOptimizer:
    def __init__(
        self,
        bounds: tuple[float, float],
        kernel_nu: float = 2.5,
        xi: float = 0.01,
        n_candidates: int = 10_000,
        min_gap: float = 0.005,
    ):
        self.bounds = bounds
        self.xi = xi
        self.n_candidates = n_candidates
        self.min_gap = min_gap
        self._kernel_nu = kernel_nu
        self._x: list[float] = []
        self._y: list[float] = []

    def observe(self, strengths: list[float], objective_values: list[float]) -> None:
        self._x.extend(strengths)
        self._y.extend(objective_values)

    def best_value(self) -> float | None:
        return max(self._y) if self._y else None

    def _fit(self) -> GaussianProcessRegressor:
        x = np.array(self._x).reshape(-1, 1)
        y = np.array(self._y)
        gp = GaussianProcessRegressor(
            kernel=make_kernel(self._kernel_nu),
            alpha=1e-4,
            normalize_y=True,
            n_restarts_optimizer=5,
        )
        gp.fit(x, y)
        return gp

    def suggest(self, n: int) -> list[float]:
        lo, hi = self.bounds
        if not self._x:
            return [round(v, 4) for v in np.linspace(lo, hi, n)]

        gp = self._fit()
        x_candidates = np.linspace(lo, hi, self.n_candidates).reshape(-1, 1)
        ei = expected_improvement(x_candidates, gp, self.best_value(), xi=self.xi)

        suggestions: list[float] = []
        ei_remaining = ei.copy()
        for _ in range(n):
            best_idx = int(np.argmax(ei_remaining))
            best_x = float(x_candidates[best_idx, 0])
            suggestions.append(round(best_x, 4))
            mask = np.abs(x_candidates.ravel() - best_x) < self.min_gap
            ei_remaining[mask] = 0.0
        return suggestions
