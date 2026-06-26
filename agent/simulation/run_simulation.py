"""Lightweight simulation harness.

Generates synthetic workload requests AND synthetic cluster/forecast snapshots,
runs them through the same scoring + LLM pipeline as production, and writes
every decision to the SQLite store + JSONL log.

This lets you exercise the agent end-to-end on a laptop without a live
Minikube, live Ollama, or fresh historical CSV. Pass `--use-live` to mix in
live tools instead.
"""
from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass

from agent.memory.store import MemoryStore
from agent.reasoning.llm_reasoner import Reasoner
from agent.scheduler.decision_engine import (
    compute_scores,
    reconcile,
    rule_recommend,
)
from agent.tools.ollama_client import OllamaClient
from agent.utils.logging_setup import get_logger

logger = get_logger("agent.sim")


# ---------------------------------------------------------------------------
# Synthetic generators
# ---------------------------------------------------------------------------
@dataclass
class SimSnapshot:
    forecast: dict
    metrics: dict
    workload: dict
    k8s_health: dict


def _band(v: float) -> str:
    if v < 100:
        return "very low"
    if v < 200:
        return "low"
    if v < 300:
        return "moderate"
    if v < 400:
        return "high"
    return "very high"


def synth_snapshot(step: int, rng: random.Random) -> SimSnapshot:
    """Slowly varying carbon + load with the occasional spike."""
    base_carbon = 180 + 60 * (0.5 - abs(0.5 - (step % 48) / 48.0))  # daily-ish cycle
    noise = rng.gauss(0, 35)
    intensity = max(20.0, base_carbon + noise + (120 if step % 20 == 0 else 0))

    cpu = max(0.05, min(0.99, rng.gauss(0.45, 0.15)))
    mem = max(0.05, min(0.99, rng.gauss(0.55, 0.10)))

    workload = {
        "id": f"sim-{step:04d}",
        "priority": rng.choices(["low", "normal", "high"], weights=[2, 5, 1])[0],
        "est_cpu": round(rng.uniform(0.05, 0.6), 2),
        "est_mem_mb": rng.choice([64, 128, 256, 512]),
        "est_runtime_minutes": rng.choice([5, 10, 20, 60]),
    }

    forecast = {
        "model_name": "sim",
        "predicted_intensity_gco2_per_kwh": round(intensity, 1),
        "predicted_band": _band(intensity),
        "forecast_for": f"step+{step}",
    }
    metrics = {
        "cpu_utilization": round(cpu, 3),
        "memory_utilization": round(mem, 3),
        "pods_running": rng.randint(1, 8),
        "pods_pending": rng.randint(0, 2),
        "pods_failed": 0,
        "nodes_ready": 1,
        "workload_request_rate": round(rng.uniform(0.0, 5.0), 2),
        "source": "simulation",
    }
    k8s_health = {
        "nodes_total": 1,
        "nodes_ready": 1,
        "pods_total": metrics["pods_running"] + metrics["pods_pending"],
        "pods_running": metrics["pods_running"],
        "pods_pending": metrics["pods_pending"],
        "pods_failed": 0,
        "deployments": [{"name": "carbon-workload", "replicas": 2,
                         "available": 2, "ready": 2}],
        "reachable": True,
        "error": None,
    }
    return SimSnapshot(forecast=forecast, metrics=metrics, workload=workload, k8s_health=k8s_health)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def step(reasoner: Reasoner | None, memory: MemoryStore, snap: SimSnapshot, use_llm: bool) -> dict:
    scores = compute_scores(
        predicted_intensity=snap.forecast["predicted_intensity_gco2_per_kwh"],
        cpu=snap.metrics["cpu_utilization"],
        mem=snap.metrics["memory_utilization"],
        workload=snap.workload,
    )
    rule = rule_recommend(scores, snap.workload)

    llm_decision = None
    raw = "<skipped>"
    if use_llm and reasoner is not None:
        llm_decision, raw = reasoner.reason(
            snapshot={
                "workload": snap.workload,
                "forecast": snap.forecast,
                "metrics": snap.metrics,
                "k8s_health": snap.k8s_health,
            },
            rule_recommendation=rule,
            sustainability_score=scores.sustainability_score,
            workload_priority_score=scores.workload_priority_score,
        )
        memory.log_reasoning(
            response=raw, model=reasoner.client.model, ok=llm_decision is not None
        )

    decision = reconcile(rule, llm_decision)
    memory.log_forecast(snap.forecast)
    memory.log_decision(
        decision,
        context={
            "sustainability_score": scores.sustainability_score,
            "workload_priority_score": scores.workload_priority_score,
            "predicted_intensity": snap.forecast["predicted_intensity_gco2_per_kwh"],
            "predicted_band": snap.forecast["predicted_band"],
            "workload_id": snap.workload["id"],
        },
    )
    return {
        "workload": snap.workload,
        "forecast": snap.forecast,
        "metrics": snap.metrics,
        "scores": scores.to_dict(),
        "rule": rule,
        "decision": decision,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Simulate the agent end-to-end")
    p.add_argument("--steps", type=int, default=20, help="How many simulated requests")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-llm", action="store_true", help="Skip Ollama (rule only)")
    p.add_argument("--print-every", type=int, default=1)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    rng = random.Random(args.seed)

    reasoner = None if args.no_llm else Reasoner(OllamaClient())
    if reasoner is not None and not reasoner.client.health():
        logger.warning("Ollama not reachable — running rule-only.")
        reasoner = None

    memory = MemoryStore()
    actions: dict[str, int] = {}

    for i in range(args.steps):
        snap = synth_snapshot(i, rng)
        result = step(reasoner, memory, snap, use_llm=reasoner is not None)
        actions[result["decision"]["action"]] = actions.get(result["decision"]["action"], 0) + 1
        if args.print_every and (i % args.print_every == 0):
            print(f"[{i:03d}] carbon={snap.forecast['predicted_intensity_gco2_per_kwh']:6.1f}  "
                  f"cpu={snap.metrics['cpu_utilization']:.2f}  prio={snap.workload['priority']:6s}  "
                  f"-> {result['decision']['action']:9s}  ({result['decision']['source']})")

    print("\nDecision distribution:")
    for k, v in sorted(actions.items(), key=lambda kv: -kv[1]):
        print(f"  {k:9s} {v}")
    print(json.dumps({"memory_counts": memory.counts()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
