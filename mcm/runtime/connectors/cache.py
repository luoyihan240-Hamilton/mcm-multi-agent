"""In-process TTL cache with single-flight for connector calls.

Why:
  - Semantic Scholar rate-limits free tier at 100 req/5min per IP
  - Crossref is polite-to-nice but still benefits from dedup
  - Concurrent framework steps frequently request the same key (dedup queries
    across parallel subproblems)

Design:
  - async-safe
  - (value, expires_at) tuples
  - single-flight via per-key asyncio.Lock so N concurrent misses collapse
    into ONE upstream call
  - TTL per-connector (scholar: 24h, crossref: 24h, fallback: 1h)
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any


@dataclass
class _Entry:
    value: Any
    expires_at: float


class AsyncTTLCache:
    """Async TTL cache with single-flight.

    Usage:
        cache = AsyncTTLCache(default_ttl=3600)
        result = await cache.get_or_fetch("key", lambda: expensive())
    """

    def __init__(self, *, default_ttl: float = 3600.0) -> None:
        self.default_ttl = default_ttl
        self._store: dict[str, _Entry] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._meta_lock = asyncio.Lock()
        self.hits = 0
        self.misses = 0

    def _get_lock(self, key: str) -> asyncio.Lock:
        lock = self._locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[key] = lock
        return lock

    async def get_or_fetch(
        self,
        key: str,
        fetcher: Callable[[], Awaitable[Any]],
        *,
        ttl: float | None = None,
    ) -> Any:
        # Fast path: fresh cache hit, no lock needed
        now = time.monotonic()
        entry = self._store.get(key)
        if entry is not None and entry.expires_at > now:
            self.hits += 1
            return entry.value

        # Single-flight: acquire per-key lock before fetching
        async with self._meta_lock:
            lock = self._get_lock(key)

        async with lock:
            # Re-check inside lock (another coroutine may have filled it)
            now = time.monotonic()
            entry = self._store.get(key)
            if entry is not None and entry.expires_at > now:
                self.hits += 1
                return entry.value

            self.misses += 1
            value = await fetcher()
            effective_ttl = self.default_ttl if ttl is None else ttl
            self._store[key] = _Entry(value=value, expires_at=now + effective_ttl)
            return value

    def invalidate(self, key: str) -> None:
        self._store.pop(key, None)

    def clear(self) -> None:
        self._store.clear()
        self.hits = 0
        self.misses = 0

    def size(self) -> int:
        return len(self._store)
