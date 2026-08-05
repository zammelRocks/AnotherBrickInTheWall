"""Trains the ProxyModel's linear head on precomputed embeddings, and
reports fit-quality metrics (surfaced in stats.xlsx so a human can judge how
much to trust the XAI attributions derived from this proxy).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wwr.surrogate.model import ProxyModel


@dataclass(frozen=True)
class FitMetrics:
    mse: float
    rmse: float
    pearson_r: float
    spearman_rho: float
    n_samples: int


def train_proxy_head(
    embeddings: np.ndarray,
    score_ratios: np.ndarray,
    proxy: ProxyModel | None = None,
    n_epochs: int = 40,
    batch_size: int = 128,
    lr: float = 1e-3,
    device: str = "cpu",
) -> ProxyModel:
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    proxy = proxy or ProxyModel()
    proxy.to(device)

    x = torch.tensor(embeddings, dtype=torch.float32)
    y = torch.tensor(score_ratios, dtype=torch.float32)
    loader = DataLoader(TensorDataset(x, y), batch_size=min(batch_size, len(x)), shuffle=True)

    proxy.head.train()
    loss_fn = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(proxy.head.parameters(), lr=lr)

    for _ in range(n_epochs):
        for x_batch, y_batch in loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            pred = proxy.head(x_batch).squeeze(-1)
            loss = loss_fn(pred, y_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    proxy.eval()
    return proxy


def predict_from_embeddings(proxy: ProxyModel, embeddings: np.ndarray) -> np.ndarray:
    import torch

    proxy.eval()
    with torch.no_grad():
        x = torch.tensor(embeddings, dtype=torch.float32)
        return proxy.head(x).squeeze(-1).numpy()


def evaluate_fit(predicted_score_ratios: np.ndarray, actual_score_ratios: np.ndarray) -> FitMetrics:
    from scipy.stats import pearsonr, spearmanr

    errors = predicted_score_ratios - actual_score_ratios
    mse = float(np.mean(errors**2))
    rmse = float(np.sqrt(mse))

    if (
        len(actual_score_ratios) >= 2
        and np.std(predicted_score_ratios) > 1e-9
        and np.std(actual_score_ratios) > 1e-9
    ):
        pearson_r = float(pearsonr(predicted_score_ratios, actual_score_ratios)[0])
        spearman_rho = float(spearmanr(predicted_score_ratios, actual_score_ratios)[0])
    else:
        pearson_r = 0.0
        spearman_rho = 0.0

    return FitMetrics(
        mse=mse,
        rmse=rmse,
        pearson_r=pearson_r,
        spearman_rho=spearman_rho,
        n_samples=len(actual_score_ratios),
    )
