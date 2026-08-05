import numpy as np
import pytest

from wwr.surrogate.model import ProxyModel
from wwr.surrogate.training import evaluate_fit, predict_from_embeddings, train_proxy_head


def test_proxy_model_head_output_shape():
    proxy = ProxyModel()
    embeddings = np.random.rand(5, 2048).astype(np.float32)
    predictions = predict_from_embeddings(proxy, embeddings)
    assert predictions.shape == (5,)


def test_train_proxy_head_reduces_loss_on_linearly_separable_synthetic_data():
    rng = np.random.default_rng(0)
    embeddings = rng.normal(size=(200, 2048)).astype(np.float32)
    true_weights = rng.normal(size=2048).astype(np.float32)
    score_ratios = 1.0 / (1.0 + np.exp(-(embeddings @ true_weights) / 50.0))
    score_ratios = score_ratios.astype(np.float32)

    proxy = train_proxy_head(embeddings, score_ratios, n_epochs=30, batch_size=32)
    predictions = predict_from_embeddings(proxy, embeddings)

    metrics = evaluate_fit(predictions, score_ratios)
    # Not asserting a specific threshold (this is a linear head against a
    # nonlinear target) -- just that training moves error meaningfully off
    # a "predict nothing" baseline (which would have MSE == variance).
    baseline_mse = float(np.var(score_ratios))
    assert metrics.mse < baseline_mse


def test_evaluate_fit_perfect_predictions():
    actual = np.array([0.1, 0.5, 0.9, 0.3, 0.7])
    metrics = evaluate_fit(actual.copy(), actual)
    assert metrics.mse == pytest.approx(0.0, abs=1e-9)
    assert metrics.rmse == pytest.approx(0.0, abs=1e-9)
    assert metrics.pearson_r == pytest.approx(1.0)
    assert metrics.spearman_rho == pytest.approx(1.0)
    assert metrics.n_samples == 5


def test_evaluate_fit_constant_predictions_does_not_crash():
    predicted = np.array([0.5, 0.5, 0.5])
    actual = np.array([0.1, 0.5, 0.9])
    metrics = evaluate_fit(predicted, actual)
    assert metrics.pearson_r == 0.0  # undefined correlation with zero variance -> safe default
    assert metrics.mse > 0
