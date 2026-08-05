"""Optuna (TPE sampler) over the strength parameter, targeting
Robust-to-Noise Images: distorted variants the grader unexpectedly scores
high. Uses a "peaked" objective (zero below the acceptance threshold, zero
again at a perfect score, positive in between) so the sampler concentrates
on the sweet spot rather than either extreme.
"""

from __future__ import annotations

import optuna
from optuna.distributions import FloatDistribution
from optuna.trial import TrialState, create_trial


def peaked_objective(
    score_ratio: float, threshold: float, penalize_perfect: bool = True, epsilon: float = 1e-3
) -> float:
    if score_ratio < threshold:
        return 0.0
    if penalize_perfect and score_ratio >= 1.0:
        return 0.0
    return max(score_ratio - threshold + epsilon, 0.0)


class OptunaOptimizer:
    def __init__(
        self,
        bounds: tuple[float, float],
        study_name: str,
        storage_url: str | None = None,
        n_startup_trials: int = 10,
        seed: int | None = None,
    ):
        self.bounds = bounds
        self._distribution = FloatDistribution(bounds[0], bounds[1])
        sampler = optuna.samplers.TPESampler(n_startup_trials=n_startup_trials, seed=seed)
        self._study = optuna.create_study(
            study_name=study_name,
            direction="maximize",
            sampler=sampler,
            storage=storage_url,
            load_if_exists=storage_url is not None,
        )

    def observe(self, strengths: list[float], objective_values: list[float]) -> None:
        for strength, value in zip(strengths, objective_values):
            trial = create_trial(
                params={"strength": float(strength)},
                distributions={"strength": self._distribution},
                value=float(value),
            )
            self._study.add_trial(trial)

    def best_value(self) -> float | None:
        try:
            return self._study.best_value
        except ValueError:
            return None

    def suggest(self, n: int) -> list[float]:
        suggestions: list[float] = []
        for _ in range(n):
            trial = self._study.ask({"strength": self._distribution})
            suggestions.append(round(trial.params["strength"], 4))
            self._study.tell(trial, state=TrialState.PRUNED)
        return suggestions
