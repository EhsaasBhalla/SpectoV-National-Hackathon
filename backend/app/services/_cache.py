"""Thread-safe bounded LRU cache utility with O(1) get, set, and eviction."""

from __future__ import annotations

from collections import OrderedDict
import threading
from typing import Callable, Generic, Hashable, Optional, TypeVar

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")


class BoundedLRU(Generic[K, V]):
    """O(1) thread-safe bounded Least-Recently-Used cache."""

    def __init__(self, max_size: int = 64):
        self.max_size = max(1, int(max_size))
        self._lock = threading.RLock()
        self._store: OrderedDict[K, V] = OrderedDict()

    def get(self, key: K) -> Optional[V]:
        with self._lock:
            val = self._store.get(key)
            if val is not None:
                self._store.move_to_end(key)
            return val

    def put(self, key: K, value: V) -> None:
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
                self._store[key] = value
                return
            self._store[key] = value
            while len(self._store) > self.max_size:
                self._store.popitem(last=False)

    def get_or_load(self, key: K, loader: Callable[[], V]) -> V:
        existing = self.get(key)
        if existing is not None:
            return existing
        loaded = loader()
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
                return self._store[key]
            self._store[key] = loaded
            while len(self._store) > self.max_size:
                self._store.popitem(last=False)
        return loaded

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)
