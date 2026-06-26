"""Synthetic workload request generator (reproducible)."""
from __future__ import annotations

import random
from itertools import count


class WorkloadGenerator:
    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)
        self._ids = count(1)

    def next(self) -> dict:
        n = next(self._ids)
        return {
            "id": f"sim-wl-{n:05d}",
            "priority": self.rng.choices(
                ["low", "normal", "high"], weights=[2, 5, 1]
            )[0],
            "est_cpu": round(self.rng.uniform(0.05, 0.60), 2),
            "est_mem_mb": self.rng.choice([64, 128, 256, 512]),
            "est_runtime_minutes": self.rng.choice([5, 10, 20, 60]),
        }

    def batch(self, n: int) -> list[dict]:
        return [self.next() for _ in range(n)]
