from wwr.optimization.optuna_opt import OptunaOptimizer, peaked_objective


def test_peaked_objective_below_threshold_is_zero():
    assert peaked_objective(0.5, threshold=0.6) == 0.0


def test_peaked_objective_at_threshold_is_slightly_positive():
    value = peaked_objective(0.6, threshold=0.6, epsilon=1e-3)
    assert value == 1e-3


def test_peaked_objective_perfect_score_penalized_by_default():
    assert peaked_objective(1.0, threshold=0.6) == 0.0


def test_peaked_objective_perfect_score_not_penalized_when_disabled():
    value = peaked_objective(1.0, threshold=0.6, penalize_perfect=False)
    assert value > 0.0


def test_peaked_objective_sweet_spot_is_positive_and_increasing():
    low = peaked_objective(0.65, threshold=0.6)
    high = peaked_objective(0.9, threshold=0.6)
    assert 0.0 < low < high


def test_optuna_optimizer_suggests_within_bounds():
    opt = OptunaOptimizer(bounds=(0.2, 0.65), study_name="test_study_1")
    suggestions = opt.suggest(5)
    assert len(suggestions) == 5
    assert all(0.2 <= s <= 0.65 for s in suggestions)


def test_optuna_optimizer_best_value_reflects_observed_data_only():
    opt = OptunaOptimizer(bounds=(0.2, 0.65), study_name="test_study_2")
    opt.observe([0.3, 0.4, 0.5], [0.1, 0.9, 0.4])
    assert opt.best_value() == 0.9

    # Asking for suggestions creates pruned dummy trials -- must not affect best_value
    opt.suggest(5)
    assert opt.best_value() == 0.9


def test_optuna_optimizer_best_value_none_when_no_observations():
    opt = OptunaOptimizer(bounds=(0.2, 0.65), study_name="test_study_3")
    assert opt.best_value() is None
