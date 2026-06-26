"""Synthetic cluster CPU + memory + pod load."""
from __future__ import annotations

import math
import random


class ClusterLoadSimulator:
    """Slow drift + occasional spikes — mimics a real Minikube cluster."""

    def __init__(self, seed: int = 42, base_cpu: float = 0.45, base_mem: float = 0.55):
        self.rng = random.Random(seed)
        self.base_cpu = base_cpu
        self.base_mem = base_mem

    def next(self, tick: int) -> dict:
        # Day-night-ish modulation, period 48 ticks.
        wave = math.sin(2 * math.pi * (tick % 48) / 48.0) * 0.1
        cpu_jitter = self.rng.gauss(0, 0.07)
        mem_jitter = self.rng.gauss(0, 0.05)
        spike = 0.25 if (tick % 23 == 0) else 0.0

        cpu = max(0.05, min(0.99, self.base_cpu + wave + cpu_jitter + spike))
        mem = max(0.05, min(0.99, self.base_mem + 0.5 * wave + mem_jitter + 0.5 * spike))

        return {
            "cpu_utilization": round(cpu, 3),
            "memory_utilization": round(mem, 3),
            "pods_running": self.rng.randint(2, 8),
            "pods_pending": int(spike > 0),
            "pods_failed": 0,
            "nodes_ready": 1,
            "workload_request_rate": round(self.rng.uniform(0.0, 5.0), 2),
            "source": "simulation",
        }
