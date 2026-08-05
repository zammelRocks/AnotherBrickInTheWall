"""Versioned checkpoint store for the surrogate model.

Generic on purpose: stores a state_dict + metrics/metadata, versioned as
v1, v2, ... under cache_root/models/surrogate/. wwr.surrogate.registry wraps
this with ProxyModel-specific construction (encoder + head reassembly).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class SurrogateModelStore:
    def __init__(self, cache_root: str | Path):
        self.root = Path(cache_root) / "models" / "surrogate"
        self.root.mkdir(parents=True, exist_ok=True)

    def _version_numbers(self) -> list[int]:
        versions = []
        for p in self.root.glob("v*"):
            if p.is_dir() and p.name[1:].isdigit():
                versions.append(int(p.name[1:]))
        return sorted(versions)

    def save(self, state_dict: dict, metrics: dict, training_data_hash: str) -> str:
        import torch

        versions = self._version_numbers()
        next_version = (versions[-1] + 1) if versions else 1
        version_id = f"v{next_version}"
        vdir = self.root / version_id
        vdir.mkdir(parents=True, exist_ok=True)

        torch.save(state_dict, vdir / "model.pt")
        meta = {"training_data_hash": training_data_hash, "metrics": metrics}
        (vdir / "meta.json").write_text(json.dumps(meta, default=str), encoding="utf-8")
        return version_id

    def load(self, version: str) -> tuple[Any, dict]:
        import torch

        vdir = self.root / version
        if not vdir.exists():
            raise FileNotFoundError(f"no such surrogate checkpoint version: {version}")
        state_dict = torch.load(vdir / "model.pt", map_location="cpu", weights_only=True)
        meta = json.loads((vdir / "meta.json").read_text(encoding="utf-8"))
        return state_dict, meta

    def load_latest(self) -> tuple[Any, dict] | None:
        versions = self._version_numbers()
        if not versions:
            return None
        return self.load(f"v{versions[-1]}")

    def list_versions(self) -> list[str]:
        return [f"v{v}" for v in self._version_numbers()]
