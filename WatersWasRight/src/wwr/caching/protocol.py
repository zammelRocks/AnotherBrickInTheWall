"""Generic cache protocol.

Every concrete cache in this package (generation, embedding, grading,
surrogate checkpoints) is built on implementations of this protocol, and
business logic elsewhere only ever imports the concrete typed caches --
never raw file I/O. Swapping a filesystem implementation for Redis/Postgres
later means writing a new class that satisfies this same protocol.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Generic, Iterable, Protocol, TypeVar

K = TypeVar("K")
V = TypeVar("V")


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    sets: int = 0
    n_entries: int = 0
    size_bytes: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


class Cache(Protocol, Generic[K, V]):
    def get(self, key: K) -> V | None: ...

    def set(self, key: K, value: V) -> None: ...

    def has(self, key: K) -> bool: ...

    def get_many(self, keys: Iterable[K]) -> dict[K, V]: ...

    def set_many(self, items: dict[K, V]) -> None: ...

    def delete(self, key: K) -> None: ...

    def stats(self) -> CacheStats: ...


@dataclass
class _StatsMixin:
    """Shared counter bookkeeping for filesystem cache implementations."""

    _stats: CacheStats = field(default_factory=CacheStats)

    def stats(self) -> CacheStats:
        return self._stats
