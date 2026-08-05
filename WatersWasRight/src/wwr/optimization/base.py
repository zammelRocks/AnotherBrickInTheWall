"""Shared optimizer interface and objective-transform helpers.

Both strategies operate on the same one-dimensional parameter (strength)
and are fed a scalar objective per observation; they differ only in how
they turn (strength, objective) observations into new suggestions.
"""

from __future__ import annotations

from typing import Protocol


class OptimizerStrategy(Protocol):
    def observe(self, strengths: list[float], objective_values: list[float]) -> None: ...

    def suggest(self, n: int) -> list[float]: ...

    def best_value(self) -> float | None: ...


def stress(score_ratio: float) -> float:
    """Objective maximized by the Bayesian optimizer: low score_ratio (an
    apparent grading failure) means high stress.
    """
    return 1.0 - score_ratio
