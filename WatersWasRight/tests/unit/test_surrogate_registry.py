import numpy as np

from wwr.surrogate.model import ProxyModel
from wwr.surrogate.registry import SurrogateRegistry
from wwr.surrogate.training import train_proxy_head


def test_registry_roundtrips_a_trained_head(tmp_path):
    registry = SurrogateRegistry(tmp_path)
    assert registry.load_latest() is None

    rng = np.random.default_rng(1)
    embeddings = rng.normal(size=(20, 2048)).astype(np.float32)
    score_ratios = rng.uniform(0, 1, size=20).astype(np.float32)
    proxy = train_proxy_head(embeddings, score_ratios, n_epochs=2)

    version = registry.save(proxy, metrics={"mse": 0.05}, training_data_hash="abc123")
    assert version == "v1"

    loaded_proxy, meta = registry.load_latest()
    assert isinstance(loaded_proxy, ProxyModel)
    assert meta["training_data_hash"] == "abc123"
    assert meta["metrics"]["mse"] == 0.05

    # loaded head weights should exactly match the saved ones
    for p_saved, p_loaded in zip(proxy.head.parameters(), loaded_proxy.head.parameters()):
        assert np.allclose(p_saved.detach().numpy(), p_loaded.detach().numpy())


def test_registry_versions_increment(tmp_path):
    registry = SurrogateRegistry(tmp_path)
    proxy = ProxyModel()
    v1 = registry.save(proxy, metrics={}, training_data_hash="a")
    v2 = registry.save(proxy, metrics={}, training_data_hash="b")
    assert [v1, v2] == ["v1", "v2"]
    assert registry.list_versions() == ["v1", "v2"]
