"""Simple timing helpers for stage-level latency profiling."""

from __future__ import annotations

import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field


@dataclass(slots=True)
class RollingMetric:
    window_size: int = 100
    values: deque[float] = field(default_factory=deque)

    def add(self, value: float) -> None:
        self.values.append(value)
        if len(self.values) > self.window_size:
            self.values.popleft()

    @property
    def avg(self) -> float:
        if not self.values:
            return 0.0
        return sum(self.values) / len(self.values)


@contextmanager
def time_block(store: dict[str, float], key: str):
    start = time.perf_counter()
    try:
        yield
    finally:
        end = time.perf_counter()
        store[key] = (end - start) * 1000.0
