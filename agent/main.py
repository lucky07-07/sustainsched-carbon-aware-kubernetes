"""Continuous Phase 4 runtime.

Loops at a configurable interval:

    1. compose a synthetic workload request (or read one from a queue file)
    2. run the LangGraph workflow (forecast → metrics → k8s → analyze → reason → decide)
    3. apply the decision via DeploymentOrchestrator (dry-run by default)
    4. push everything into the Prometheus exporter so Grafana stays live
    5. heartbeat + structured logging

Graceful shutdown on SIGINT/SIGTERM. Each iteration is wrapped — one transient
error never kills the loop, it just bumps `agent_loop_errors_total`.

Usage:
    python -m agent.main                                # rule + LLM, dry-run
    python -m agent.main --interval 60 --apply          # real cluster mutations
    python -m agent.main --no-llm --interval 15         # offline-safe smoke
"""
from __future__ import annotations

import argparse
import json
import signal
import threading
import time
from datetime import datetime, timezone

from agent.deployment.orchestrator import DeploymentOrchestrator
from agent.exporter.sustainability_exporter import get_exporter
from agent.memory.store import MemoryStore
from agent.reasoning.llm_reasoner import Reasoner
from agent.scheduler.decision_engine import (
    compute_scores,
    reconcile,
    rule_recommend,
)
from agent.scheduler.rationale import compose_rich_rationale
from agent.scheduler.region_ranker import rank as rank_regions_fn
from agent.tools.forecast_tool import ForecastTool
from agent.tools.k8s_tool import KubernetesTool
from agent.tools.ollama_client import OllamaClient
from agent.tools.prometheus_tool import PrometheusTool
from agent.tools.regional_carbon import RegionalCarbonService
from agent.utils.logging_setup import get_logger

logger = get_logger("agent.main")

_SHUTDOWN = threading.Event()


def _install_signal_handlers() -> None:
    def _stop(signum, _frame):  # noqa: ARG001
        logger.info("received signal %d — shutting down gracefully", signum)
        _SHUTDOWN.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _stop)
        except (ValueError, AttributeError):
            # Some platforms (e.g. Windows + non-main thread) reject SIGTERM.
            pass


class AgentRuntime:
    def __init__(self, use_llm: bool = True, dry_run: bool = True):
        self.use_llm = use_llm
        self.dry_run = dry_run

        # Tools are constructed once and re-used. ForecastTool holds the
        # PyTorch model in memory — important for an RTX 2060 not to re-load
        # the weights every tick.
        self.forecast_tool = ForecastTool()
        self.regional_service = RegionalCarbonService()
        self.prom_tool = PrometheusTool()
        self.k8s_tool = KubernetesTool()
        self.orchestrator = DeploymentOrchestrator(self.k8s_tool)
        self.memory = MemoryStore()
        self.exporter = get_exporter()

        self.reasoner: Reasoner | None = None
        if self.use_llm:
            client = OllamaClient()
            if client.health() and client.has_model():
                self.reasoner = Reasoner(client)
                logger.info("LLM enabled: model=%s", client.model)
            else:
                logger.warning("Ollama unhealthy or model missing — running rule-only.")

    # ------------------------------------------------------------------
    # One iteration of the loop
    # ------------------------------------------------------------------
    def step(self, workload: dict) -> dict:
        # ----- Stage 1: FORECAST (Phase-2 best model) -------------------
        self.exporter.mark_stage("forecast")
        forecast = self.forecast_tool.predict().to_dict()
        self.exporter.update_forecast(forecast)
        self.memory.log_forecast(forecast)

        # ----- Stage 2: OBSERVE (multi-region carbon) -------------------
        self.exporter.mark_stage("observe")
        regional_snapshot = self.regional_service.snapshot()
        regional_dict = regional_snapshot.to_dict()

        # ----- Stage 3: COMPARE (Prometheus + K8s context) --------------
        self.exporter.mark_stage("compare")
        metrics = self.prom_tool.snapshot().to_dict()
        k8s_health = self.k8s_tool.health().to_dict()

        # Cluster pressure proxy used by the region ranker.
        cpu = float(metrics.get("cpu_utilization", 0.0))
        mem = float(metrics.get("memory_utilization", 0.0))
        cluster_pressure = max(cpu, mem)

        # ----- Stage 4: RANK (per-region scoring) -----------------------
        self.exporter.mark_stage("rank")
        ranking = rank_regions_fn(regional_snapshot, workload, cluster_pressure=cluster_pressure)
        ranking_dict = ranking.to_dict()
        self.exporter.update_regions(ranking_dict)
        top_ranked = ranking.ranked[0] if ranking.ranked else None
        if top_ranked is not None and top_ranked.state is not None:
            self.exporter.update_forecast_trend(
                current=float(top_ranked.state.current_intensity),
                next_2h_avg=top_ranked.state.next_2h_avg,
            )

        # Use the top region's current intensity to drive the sustainability
        # score: that's the carbon we'd actually pay if we deploy there.
        top_region_intensity = (
            ranking.ranked[0].state.current_intensity
            if ranking.ranked and ranking.ranked[0].state
            else forecast.get("predicted_intensity_gco2_per_kwh", 0.0)
        )
        scores = compute_scores(
            predicted_intensity=top_region_intensity,
            cpu=cpu, mem=mem,
            workload=workload,
        )
        self.exporter.update_scores(scores.to_dict())
        rule = rule_recommend(scores, workload, region_info=ranking_dict)

        # ----- Stage 5: REASON (Ollama / LLM) ---------------------------
        self.exporter.mark_stage("reason")
        llm_decision = None
        if self.reasoner is not None:
            snapshot = {
                "workload": workload,
                "forecast": forecast,
                "metrics": metrics,
                "k8s_health": k8s_health,
                "regions_top5": ranking_dict.get("ranked", [])[:5],
                "selected_region": ranking_dict.get("selected_region"),
                "estimated_reduction_pct": ranking_dict.get("estimated_reduction_pct"),
                "home_region_id": ranking_dict.get("home_region_id"),
            }
            llm_decision, raw = self.reasoner.reason(
                snapshot=snapshot,
                rule_recommendation=rule,
                sustainability_score=scores.sustainability_score,
                workload_priority_score=scores.workload_priority_score,
            )
            self.memory.log_reasoning(
                response=raw,
                model=self.reasoner.client.model,
                ok=llm_decision is not None,
                prompt_hash=self.reasoner.prompt_hash(snapshot),
            )

        # ----- Stage 6: DECIDE (rule + LLM reconciliation) --------------
        self.exporter.mark_stage("decide")
        decision = reconcile(rule, llm_decision)

        # Replace the terse one-line rationale produced by rule_recommend / the
        # LLM with a richer multi-line summary that explains forecast,
        # cluster context, rejected regions, decision, confidence + models.
        # The LLM's own sentence (if any) is preserved as a "Note:" line.
        llm_note = (
            decision.get("rationale")
            if decision.get("source") in ("hybrid", "llm")
            else None
        )
        decision["rationale"] = compose_rich_rationale(
            decision=decision,
            ranking_result=ranking_dict,
            scores=scores.to_dict(),
            forecast=forecast,
            metrics=metrics,
            workload=workload,
            llm_note=llm_note,
        )

        self.exporter.observe_decision(decision)
        region_name = decision.get("target_region") or ranking_dict.get("selected_region") or "unknown"
        self.exporter.observe_regional_decision(region_name, decision["action"])
        # Live AI reasoning card + rejected-region labels.
        self.exporter.update_reasoning(decision, ranking_dict)

        decision_id = self.memory.log_decision(
            decision,
            context={
                "sustainability_score": scores.sustainability_score,
                "workload_priority_score": scores.workload_priority_score,
                "predicted_intensity": forecast.get("predicted_intensity_gco2_per_kwh"),
                "predicted_band": forecast.get("predicted_band"),
                "workload_id": workload.get("id"),
                "selected_region": region_name,
                "selected_region_id": decision.get("target_region_id"),
                "estimated_reduction_pct": decision.get("estimated_reduction_pct"),
                "region_rankings": ranking_dict.get("ranked"),
            },
        )

        # ----- Stage 7: ORCHESTRATE (apply to Kubernetes) ---------------
        self.exporter.mark_stage("orchestrate")
        deployment_result = self.orchestrator.apply(decision, dry_run=self.dry_run)
        self.exporter.observe_deployment(deployment_result.action, deployment_result.outcome)

        # ----- Stage 8: IMPACT TELEMETRY (research-grade signals) -------
        # Cumulative carbon savings, regional avoidance, forecast volatility.
        # All read-only with respect to the orchestration outcome.
        self.exporter.observe_carbon_savings(
            action=decision["action"],
            ranking_result=ranking_dict,
            workload=workload,
        )
        self.exporter.observe_region_avoidance(ranking_dict)
        self.exporter.update_forecast_volatility(regional_dict)

        logger.info(
            "iter %s  action=%s  region=%s  reduction=%+.1f%%  carbon=%.1f  cpu=%.2f  outcome=%s",
            decision_id, decision["action"], region_name,
            float(decision.get("estimated_reduction_pct") or 0.0),
            top_region_intensity, cpu, deployment_result.outcome,
        )

        return {
            "iteration_ts": datetime.now(timezone.utc).isoformat(),
            "workload": workload,
            "forecast": forecast,
            "regional_snapshot": regional_dict,
            "region_ranking": ranking_dict,
            "metrics": metrics,
            "k8s_health": k8s_health,
            "scores": scores.to_dict(),
            "decision": decision,
            "decision_id": decision_id,
            "deployment_result": deployment_result.to_dict(),
        }

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def run_forever(self, interval_s: int = 30, priority_cycle: tuple[str, ...] = ("low", "normal", "high")) -> int:
        _install_signal_handlers()
        logger.info("agent runtime starting (interval=%ss, dry_run=%s)", interval_s, self.dry_run)
        i = 0
        while not _SHUTDOWN.is_set():
            workload = {
                "id": f"runtime-{int(time.time())}",
                "priority": priority_cycle[i % len(priority_cycle)],
                "est_cpu": 0.15,
                "est_mem_mb": 128,
                "est_runtime_minutes": 10,
            }
            try:
                self.step(workload)
                self.exporter.heartbeat(ok=True)
            except Exception as exc:  # noqa: BLE001 — keep the loop alive
                logger.exception("iteration failed: %s", exc)
                self.exporter.heartbeat(ok=False)

            i += 1
            # Sleep in small chunks so SIGINT is responsive.
            slept = 0
            while slept < interval_s and not _SHUTDOWN.is_set():
                time.sleep(min(1.0, interval_s - slept))
                slept += 1

        logger.info("agent runtime stopped after %d iteration(s)", i)
        return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 4 continuous agent runtime")
    p.add_argument("--interval", type=int, default=30, help="Seconds between iterations")
    p.add_argument("--no-llm", action="store_true", help="Skip Ollama (rule-only)")
    p.add_argument("--apply", action="store_true", help="Apply mutations to Kubernetes")
    p.add_argument("--once", action="store_true", help="Run one iteration and exit")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    runtime = AgentRuntime(use_llm=not args.no_llm, dry_run=not args.apply)
    if args.once:
        result = runtime.step({
            "id": f"oneshot-{int(time.time())}",
            "priority": "normal",
            "est_cpu": 0.2,
            "est_mem_mb": 128,
        })
        print(json.dumps(result, indent=2, default=str))
        return 0
    return runtime.run_forever(interval_s=args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
