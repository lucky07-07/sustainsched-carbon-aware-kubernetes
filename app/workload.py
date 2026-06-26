"""Sample workload that exposes Prometheus metrics + a carbon-aware decision.

Endpoints:
    GET /          -> health
    GET /work      -> simulate CPU work, increment counters
    GET /metrics   -> Prometheus exposition format

This is intentionally lightweight (CPU-only, no GPU) for an RTX 2060 / Minikube
laptop setup. It is the canonical workload referenced by Kubernetes manifests
and the Grafana dashboard in Phase 1.
"""
from __future__ import annotations

import math
import os
import time

from flask import Flask, jsonify
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

app = Flask(__name__)

REQUESTS = Counter(
    "workload_requests_total",
    "Total HTTP requests handled by the workload",
    ["endpoint"],
)
WORK_LATENCY = Histogram(
    "workload_request_latency_seconds",
    "Latency of /work in seconds",
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)
CARBON_INTENSITY_GAUGE = Gauge(
    "workload_assumed_carbon_intensity_gco2_per_kwh",
    "Most recent carbon intensity value seen by the workload (gCO2/kWh)",
)
# Seed with a moderate baseline so the metric appears in Prometheus from boot.
CARBON_INTENSITY_GAUGE.set(180)


def burn_cpu(iterations: int = 200_000) -> float:
    """Tiny synthetic CPU workload — keeps the metric meaningful without melting laptops."""
    acc = 0.0
    for i in range(1, iterations + 1):
        acc += math.sqrt(i) * math.sin(i)
    return acc


@app.route("/")
def health():
    REQUESTS.labels(endpoint="/").inc()
    return jsonify(status="ok", service="carbon-workload")


@app.route("/work")
def do_work():
    REQUESTS.labels(endpoint="/work").inc()
    start = time.perf_counter()
    result = burn_cpu()
    elapsed = time.perf_counter() - start
    WORK_LATENCY.observe(elapsed)
    return jsonify(elapsed_seconds=elapsed, result=result)


@app.route("/metrics")
def metrics():
    return generate_latest(), 200, {"Content-Type": CONTENT_TYPE_LATEST}


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    app.run(host="0.0.0.0", port=port)
