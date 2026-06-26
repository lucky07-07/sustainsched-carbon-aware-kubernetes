"""Track how often the agent migrates workloads and which pool they end up in."""
from __future__ import annotations

from collections import Counter


class MigrationSimulator:
    def __init__(self):
        self.action_counts: Counter[str] = Counter()
        self.target_counts: Counter[str] = Counter()
        self.transitions: list[tuple[str, str]] = []  # (prev_pool, new_pool)
        self._current_pool = "primary"

    def observe(self, decision: dict) -> None:
        action = str(decision.get("action", "")).lower()
        self.action_counts[action] += 1
        target = str(decision.get("target_cluster", self._current_pool))

        if action == "migrate":
            new_pool = target or "secondary"
            self.transitions.append((self._current_pool, new_pool))
            self._current_pool = new_pool
            self.target_counts[new_pool] += 1
        elif action == "deploy":
            self.target_counts[self._current_pool] += 1

    def summary(self) -> dict:
        return {
            "current_pool": self._current_pool,
            "action_counts": dict(self.action_counts),
            "target_pool_counts": dict(self.target_counts),
            "migration_count": self.action_counts.get("migrate", 0),
            "recent_transitions": self.transitions[-10:],
        }
