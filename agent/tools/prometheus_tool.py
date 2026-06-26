"""Prometheus query tool.

We hit the HTTP API directly with `requests` — no extra client lib needed.
The queries are written defensively: if a metric is missing (e.g. when KSM
isn't port-forwarded yet) the result returns 0.0 with a `source: "fallback"`
flag so the graph can keep flowing instead of crashing.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import requests

from agent.utils.config import (
    KUBE_NAMESPACE,
    PROMETHEUS_TIMEOUT_S,
    PROMETHEUS_URL,
)
from agent.utils.logging_setup import get_logger

logger = get_logger("agent.prometheus")


# ---------------------------------------------------------------------------
# Low-level
# ---------------------------------------------------------------------------
def query_instant(promql: str, base_url: str = PROMETHEUS_URL) -> list[dict]:
    """Run an instant query and return the raw `result` list."""
    try:
        r = requests.get(
            f"{base_url}/api/v1/query",
            params={"query": promql},
            timeout=PROMETHEUS_TIMEOUT_S,
        )
        r.raise_for_status()
        body = r.json()
        if body.get("status") != "success":
            logger.warning("Prometheus query failed: %s", body)
            return []
        return body["data"].get("result", [])
    except requests.RequestException as exc:
        logger.warning("Prometheus unreachable (%s) — using fallback", exc)
        return []


def first_value(result: list[dict], default: float = 0.0) -> float:
    if not result:
        return default
    try:
        v = float(result[0]["value"][1])
        return v if math.isfinite(v) else default
    except (KeyError, IndexError, TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# Convenience queries
# ---------------------------------------------------------------------------
@dataclass
class ClusterMetrics:
    cpu_utilization: float          # 0..1 (fraction of cluster CPU in use)
    memory_utilization: float       # 0..1 (fraction)
    pods_running: int
    pods_pending: int
    pods_failed: int
    nodes_ready: int
    workload_request_rate: float    # req/s averaged over 1m
    source: str = "prometheus"      # or "fallback"
    raw: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "cpu_utilization": self.cpu_utilization,
            "memory_utilization": self.memory_utilization,
            "pods_running": self.pods_running,
            "pods_pending": self.pods_pending,
            "pods_failed": self.pods_failed,
            "nodes_ready": self.nodes_ready,
            "workload_request_rate": self.workload_request_rate,
            "source": self.source,
        }


# PromQL templates — kept inline so a reader can map each line to a panel.
_QUERIES = {
    "cpu_util": (
        'sum(rate(container_cpu_usage_seconds_total{{namespace="{ns}"}}[1m])) '
        '/ scalar(count(kube_node_info))'
    ),
    "mem_util": (
        'sum(container_memory_working_set_bytes{{namespace="{ns}"}}) '
        '/ scalar(sum(machine_memory_bytes) > bool 0 or sum(kube_node_status_allocatable{{resource="memory"}}))'
    ),
    "pods_running": 'sum(kube_pod_status_phase{{namespace="{ns}",phase="Running"}})',
    "pods_pending": 'sum(kube_pod_status_phase{{namespace="{ns}",phase="Pending"}})',
    "pods_failed": 'sum(kube_pod_status_phase{{namespace="{ns}",phase="Failed"}})',
    "nodes_ready": 'sum(kube_node_status_condition{{condition="Ready",status="true"}})',
    "request_rate": 'sum(rate(workload_requests_total[1m]))',
}


class PrometheusTool:
    def __init__(self, namespace: str = KUBE_NAMESPACE, base_url: str = PROMETHEUS_URL):
        self.namespace = namespace
        self.base_url = base_url

    def health(self) -> bool:
        try:
            r = requests.get(f"{self.base_url}/-/ready", timeout=3)
            return r.status_code == 200
        except requests.RequestException:
            return False

    def snapshot(self) -> ClusterMetrics:
        """Return one ClusterMetrics snapshot. Falls back to 0s on errors."""
        raw: dict[str, float] = {}
        for name, tpl in _QUERIES.items():
            raw[name] = first_value(query_instant(tpl.format(ns=self.namespace), self.base_url))

        # Clamp ratios into [0, 1] — a bogus PromQL value should not break scoring.
        cpu = min(max(raw["cpu_util"], 0.0), 1.0)
        mem = min(max(raw["mem_util"], 0.0), 1.0)

        source = "prometheus"
        # Treat "all zeros" as a fallback rather than a real cluster state.
        if all(v == 0 for v in raw.values()):
            source = "fallback"
            logger.warning("All Prometheus metrics returned 0 — is the stack running?")

        return ClusterMetrics(
            cpu_utilization=cpu,
            memory_utilization=mem,
            pods_running=int(raw["pods_running"]),
            pods_pending=int(raw["pods_pending"]),
            pods_failed=int(raw["pods_failed"]),
            nodes_ready=int(raw["nodes_ready"]),
            workload_request_rate=float(raw["request_rate"]),
            source=source,
            raw=raw,
        )


def run_metrics() -> dict:
    return PrometheusTool().snapshot().to_dict()


if __name__ == "__main__":
    import json

    print(json.dumps(run_metrics(), indent=2))
