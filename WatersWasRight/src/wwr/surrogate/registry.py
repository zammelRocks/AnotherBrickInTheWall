"""Wraps the generic SurrogateModelStore with ProxyModel-specific
construction, so callers work with ProxyModel objects, not raw state_dicts.
"""

from __future__ import annotations

from wwr.caching.model_store import SurrogateModelStore
from wwr.surrogate.model import ProxyModel


class SurrogateRegistry:
    def __init__(self, cache_root: str):
        self._store = SurrogateModelStore(cache_root)

    def save(self, proxy: ProxyModel, metrics: dict, training_data_hash: str) -> str:
        return self._store.save(proxy.head.state_dict(), metrics, training_data_hash)

    def _load_from(self, state_dict: dict, meta: dict) -> tuple[ProxyModel, dict]:
        proxy = ProxyModel()
        proxy.head.load_state_dict(state_dict)
        proxy.eval()
        return proxy, meta

    def load_latest(self) -> tuple[ProxyModel, dict] | None:
        loaded = self._store.load_latest()
        if loaded is None:
            return None
        return self._load_from(*loaded)

    def load(self, version: str) -> tuple[ProxyModel, dict]:
        return self._load_from(*self._store.load(version))

    def list_versions(self) -> list[str]:
        return self._store.list_versions()
