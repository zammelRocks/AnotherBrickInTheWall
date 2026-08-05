"""Filesystem-backed implementations of the Cache protocol.

Two-character shard prefixes keep any single directory/file from growing
unboundedly as the cache accumulates entries across many runs.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Iterable

import numpy as np

from wwr.caching.protocol import CacheStats


def _shard_prefix(key: str) -> str:
    return key[:2] if len(key) >= 2 else "00"


class FilesystemJsonCache:
    """key (str) -> JSON-serializable dict, one file per key under
    root_dir/<key[:2]>/<key>.json.
    """

    def __init__(self, root_dir: str | Path):
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self._stats = CacheStats()

    def _path(self, key: str) -> Path:
        return self.root_dir / _shard_prefix(key) / f"{key}.json"

    def get(self, key: str) -> dict | None:
        path = self._path(key)
        if not path.exists():
            self._stats.misses += 1
            return None
        self._stats.hits += 1
        return json.loads(path.read_text(encoding="utf-8"))

    def set(self, key: str, value: dict) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, default=str), encoding="utf-8")
        self._stats.sets += 1

    def has(self, key: str) -> bool:
        return self._path(key).exists()

    def get_many(self, keys: Iterable[str]) -> dict[str, dict]:
        out = {}
        for k in keys:
            v = self.get(k)
            if v is not None:
                out[k] = v
        return out

    def set_many(self, items: dict[str, dict]) -> None:
        for k, v in items.items():
            self.set(k, v)

    def delete(self, key: str) -> None:
        path = self._path(key)
        if path.exists():
            path.unlink()

    def stats(self) -> CacheStats:
        n_entries = sum(1 for _ in self.root_dir.glob("*/*.json"))
        return CacheStats(
            hits=self._stats.hits,
            misses=self._stats.misses,
            sets=self._stats.sets,
            n_entries=n_entries,
        )


class FilesystemBlobCache:
    """key (str) -> raw bytes, same sharding scheme as FilesystemJsonCache."""

    def __init__(self, root_dir: str | Path, extension: str = "bin"):
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.extension = extension.lstrip(".")
        self._stats = CacheStats()

    def _path(self, key: str) -> Path:
        return self.root_dir / _shard_prefix(key) / f"{key}.{self.extension}"

    def get(self, key: str) -> bytes | None:
        path = self._path(key)
        if not path.exists():
            self._stats.misses += 1
            return None
        self._stats.hits += 1
        return path.read_bytes()

    def set(self, key: str, value: bytes) -> Path:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value)
        self._stats.sets += 1
        return path

    def has(self, key: str) -> bool:
        return self._path(key).exists()

    def get_many(self, keys: Iterable[str]) -> dict[str, bytes]:
        out = {}
        for k in keys:
            v = self.get(k)
            if v is not None:
                out[k] = v
        return out

    def set_many(self, items: dict[str, bytes]) -> None:
        for k, v in items.items():
            self.set(k, v)

    def delete(self, key: str) -> None:
        path = self._path(key)
        if path.exists():
            path.unlink()

    def stats(self) -> CacheStats:
        n_entries = sum(1 for _ in self.root_dir.glob(f"*/*.{self.extension}"))
        size_bytes = sum(p.stat().st_size for p in self.root_dir.glob(f"*/*.{self.extension}"))
        return CacheStats(
            hits=self._stats.hits,
            misses=self._stats.misses,
            sets=self._stats.sets,
            n_entries=n_entries,
            size_bytes=size_bytes,
        )


class NpzEmbeddingCache:
    """key (str) -> np.ndarray, sharded across NPZ files
    (root_dir/embeddings_shard_<prefix>.npz) so a single write only touches
    the entries in one shard, not the entire embedding history.
    """

    def __init__(self, root_dir: str | Path):
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self._stats = CacheStats()
        self._lock = threading.Lock()
        self._shard_cache: dict[str, dict[str, np.ndarray]] = {}

    def _shard_path(self, prefix: str) -> Path:
        return self.root_dir / f"embeddings_shard_{prefix}.npz"

    def _load_shard(self, prefix: str) -> dict[str, np.ndarray]:
        if prefix in self._shard_cache:
            return self._shard_cache[prefix]
        path = self._shard_path(prefix)
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                shard = {k: data[k] for k in data.files}
        else:
            shard = {}
        self._shard_cache[prefix] = shard
        return shard

    def _write_shard(self, prefix: str) -> None:
        shard = self._shard_cache.get(prefix, {})
        path = self._shard_path(prefix)
        if shard:
            np.savez(path, **shard)

    def get(self, key: str) -> np.ndarray | None:
        prefix = _shard_prefix(key)
        with self._lock:
            shard = self._load_shard(prefix)
            if key in shard:
                self._stats.hits += 1
                return shard[key]
            self._stats.misses += 1
            return None

    def set(self, key: str, value: np.ndarray) -> None:
        prefix = _shard_prefix(key)
        with self._lock:
            shard = self._load_shard(prefix)
            shard[key] = value
            self._write_shard(prefix)
            self._stats.sets += 1

    def has(self, key: str) -> bool:
        return self.get(key) is not None

    def get_many(self, keys: Iterable[str]) -> dict[str, np.ndarray]:
        out = {}
        for k in keys:
            v = self.get(k)
            if v is not None:
                out[k] = v
        return out

    def set_many(self, items: dict[str, np.ndarray]) -> None:
        """Group by shard so each shard is written at most once, regardless
        of how many keys land in it -- this is the batched-write path that
        avoids the old notebook's one-giant-file-rewrite-per-image pattern.
        """
        by_prefix: dict[str, dict[str, np.ndarray]] = {}
        for key, value in items.items():
            by_prefix.setdefault(_shard_prefix(key), {})[key] = value

        with self._lock:
            for prefix, entries in by_prefix.items():
                shard = self._load_shard(prefix)
                shard.update(entries)
                self._write_shard(prefix)
                self._stats.sets += len(entries)

    def delete(self, key: str) -> None:
        prefix = _shard_prefix(key)
        with self._lock:
            shard = self._load_shard(prefix)
            if key in shard:
                del shard[key]
                self._write_shard(prefix)

    def stats(self) -> CacheStats:
        n = 0
        size = 0
        for path in self.root_dir.glob("embeddings_shard_*.npz"):
            size += path.stat().st_size
            with np.load(path) as data:
                n += len(data.files)
        return CacheStats(
            hits=self._stats.hits,
            misses=self._stats.misses,
            sets=self._stats.sets,
            n_entries=n,
            size_bytes=size,
        )
