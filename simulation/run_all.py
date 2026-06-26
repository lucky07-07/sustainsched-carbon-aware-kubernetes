"""Drive the four simulators through the real scoring + decision pipeline.

Usage:
    python -m simulation.run_all --steps 50
    python -m simulation.run_all --steps 100 --use-llm
"""
from __future__ import annotations

import argparse
import json

from agent.exporter.sustainability_exporter import get_exporter
from agent.memory.store import MemoryStore
from agent.reasoning.llm_reasoner import Reasoner
from agent.scheduler.decision_engine import compute_scores, reconcile, rule_recommend
from agent.tools.ollama_client import OllamaClient
from agent.utils.logging_setup import get_logger
from simulation.carbon_fluctuation_simulator import CarbonFluctuationSimulator
from simulation.cluster_load_simulator import ClusterLoadSimulator
from simulation.migration_simulator import MigrationSimulator
from simulation.workload_generator import WorkloadGenerator

logger = get_logger("simulation")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 4 simulation harness")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--use-llm", action="store_true", help="Include Ollama in the loop")
    p.add_argument("--print-every", type=int, default=1)
    p.add_argument("--burst", action="store_true",
                   help="Run a tight burst that biases the carbon simulator toward "
                        "saturation + spikes so the dashboard reacts visibly.")
    p.add_argument("--burst-amplitude", type=float, default=120.0,
                   help="When --burst is set, extra gCO2/kWh swing injected on each step.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    workloads = WorkloadGenerator(seed=args.seed)
    carbon = CarbonFluctuationSimulator(seed=args.seed)
    load = ClusterLoadSimulator(seed=args.seed)
    migrations = MigrationSimulator()
    memory = MemoryStore()
    exporter = get_exporter()

    reasoner: Reasoner | None = None
    if args.use_llm:
        c = OllamaClient()
        if c.health() and c.has_model():
            reasoner = Reasoner(c)
        else:
            logger.warning("Ollama not reachable — falling back to rule-only.")

    for tick in range(args.steps):
        wl = workloads.next()
        fc = carbon.next(tick)
        m = load.next(tick)
        # ---- burst mode: inject extra carbon swings + cpu spikes so the
        # dashboard reacts visibly. We modify the synthesised dicts BEFORE
        # they reach the scoring pipeline; no agent-runtime changes needed.
        if args.burst:
            import math
            swing = args.burst_amplitude * math.sin(tick * 0.6)
            fc["predicted_intensity_gco2_per_kwh"] = max(
                10.0, fc["predicted_intensity_gco2_per_kwh"] + swing
            )
            # CPU spike every 4th tick
            if tick % 4 == 0:
                m["cpu_utilization"] = min(0.98, m["cpu_utilization"] + 0.35)
                m["memory_utilization"] = min(0.98, m["memory_utilization"] + 0.20)
        scores = compute_scores(
            predicted_intensity=fc["predicted_intensity_gco2_per_kwh"],
            cpu=m["cpu_utilization"], mem=m["memory_utilization"], workload=wl,
        )
        rule = rule_recommend(scores, wl)
        llm_dec = None
        if reasoner is not None:
            llm_dec, raw = reasoner.reason(
                snapshot={"workload": wl, "forecast": fc, "metrics": m, "k8s_health": {}},
                rule_recommendation=rule,
                sustainability_score=scores.sustainability_score,
                workload_priority_score=scores.workload_priority_score,
            )
            memory.log_reasoning(raw, model=reasoner.client.model, ok=llm_dec is not None)
        decision = reconcile(rule, llm_dec)
        migrations.observe(decision)

        exporter.update_forecast(fc)
        exporter.update_scores(scores.to_dict())
        exporter.observe_decision(decision)
        memory.log_forecast(fc)
        memory.log_decision(
            decision,
            context={
                "sustainability_score": scores.sustainability_score,
                "workload_priority_score": scores.workload_priority_score,
                "predicted_intensity": fc["predicted_intensity_gco2_per_kwh"],
                "predicted_band": fc["predicted_band"],
                "workload_id": wl["id"],
            },
        )

        if args.print_every and tick % args.print_every == 0:
            print(
                f"[{tick:03d}] carbon={fc['predicted_intensity_gco2_per_kwh']:6.1f}  "
                f"cpu={m['cpu_utilization']:.2f}  prio={wl['priority']:6s}  "
                f"-> {decision['action']:9s} ({decision['source']})"
            )

    print("\nMigration summary:")
    print(json.dumps(migrations.summary(), indent=2))
    print("\nMemory counts:", memory.counts())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
