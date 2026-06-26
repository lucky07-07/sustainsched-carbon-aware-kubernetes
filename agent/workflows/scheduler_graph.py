"""LangGraph scheduling workflow (single-agent).

Node graph:

    START
      │
      ▼
   fetch_forecast      (Phase 2 best model)
      │
      ▼
   fetch_metrics       (Prometheus)
      │
      ▼
   fetch_k8s_state     (Kubernetes API)
      │
      ▼
   analyze             (deterministic scores → rule recommendation)
      │
      ▼
   reason              (Ollama / Llama 3.2 — JSON rationale)
      │
      ▼
   decide              (reconcile rule + LLM, persist to memory)
      │
      ▼
    END
"""
from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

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
from agent.tools.prometheus_tool import PrometheusTool
from agent.tools.regional_carbon import RegionalCarbonService
from agent.exporter.sustainability_exporter import get_exporter
from agent.utils.logging_setup import get_logger

logger = get_logger("agent.graph")


class AgentState(TypedDict, total=False):
    """All node inputs/outputs live here. `total=False` lets nodes write subsets."""

    workload: dict
    forecast: dict
    regional_snapshot: dict       # multi-region carbon snapshot
    region_ranking: dict          # ranked regions + selected_region_id + reduction
    metrics: dict
    k8s_health: dict
    scores: dict
    rule_recommendation: dict
    llm_response_raw: str
    decision: dict
    memory_decision_id: int
    use_llm: bool
    dry_run: bool


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------
def make_nodes(
    forecast_tool: ForecastTool | None = None,
    prom_tool: PrometheusTool | None = None,
    k8s_tool: KubernetesTool | None = None,
    reasoner: Reasoner | None = None,
    memory: MemoryStore | None = None,
    regional_service: RegionalCarbonService | None = None,
):
    """Build closures over external tools — handy for tests + simulation."""
    forecast_tool = forecast_tool or ForecastTool()
    prom_tool = prom_tool or PrometheusTool()
    k8s_tool = k8s_tool or KubernetesTool()
    reasoner = reasoner or Reasoner()
    memory = memory or MemoryStore()
    regional_service = regional_service or RegionalCarbonService()

    def fetch_forecast(state: AgentState) -> AgentState:
        get_exporter().mark_stage("forecast")
        f = forecast_tool.predict().to_dict()
        logger.info("forecast: %.1f gCO2/kWh (%s)",
                    f["predicted_intensity_gco2_per_kwh"], f["predicted_band"])
        memory.log_forecast(f)
        return {"forecast": f}

    def fetch_regional(state: AgentState) -> AgentState:
        """Pull current + 24h forecast for all UK regions (cached server-side)."""
        get_exporter().mark_stage("observe")
        snap = regional_service.snapshot()
        out = snap.to_dict()
        logger.info(
            "regional snapshot: %d region(s) (source=%s)",
            len(out.get("regions", [])), out.get("source"),
        )
        return {"regional_snapshot": out}

    def fetch_metrics(state: AgentState) -> AgentState:
        get_exporter().mark_stage("compare")
        m = prom_tool.snapshot().to_dict()
        logger.info("metrics: cpu=%.2f mem=%.2f pods_running=%s source=%s",
                    m["cpu_utilization"], m["memory_utilization"],
                    m["pods_running"], m["source"])
        return {"metrics": m}

    def fetch_k8s_state(state: AgentState) -> AgentState:
        h = k8s_tool.health().to_dict()
        logger.info("k8s: nodes_ready=%d/%d pods_running=%d reachable=%s",
                    h["nodes_ready"], h["nodes_total"], h["pods_running"], h["reachable"])
        return {"k8s_health": h}

    def rank_regions(state: AgentState) -> AgentState:
        """Rank all schedulable regions for this workload + cluster state."""
        get_exporter().mark_stage("rank")
        snap_dict = state.get("regional_snapshot", {})
        # Rebuild a RegionalSnapshot from the dict so we can call the ranker.
        from agent.tools.regional_carbon import RegionalSnapshot, RegionState
        from agent.regions import by_id

        snap = RegionalSnapshot(fetched_at=snap_dict.get("fetched_at", ""),
                                source=snap_dict.get("source", "fallback"))
        for r in snap_dict.get("regions", []):
            region = by_id(int(r.get("region_id", -1)))
            if region is None:
                continue
            snap.regions[region.region_id] = RegionState(
                region=region,
                current_intensity=float(r.get("current_intensity", 180.0)),
                current_band=str(r.get("current_band", "moderate")),
                next_2h_avg=r.get("next_2h_avg"),
                next_24h_min=r.get("next_24h_min"),
                next_24h_max=r.get("next_24h_max"),
                fetched_at=snap.fetched_at,
            )

        workload = state.get("workload", {})
        metrics = state.get("metrics", {})
        cluster_pressure = 1.0 - max(0.0, min(1.0,
            1.0 - max(metrics.get("cpu_utilization", 0.0),
                      metrics.get("memory_utilization", 0.0))))
        ranking = rank_regions_fn(snap, workload, cluster_pressure=cluster_pressure)
        result = ranking.to_dict()
        top = ranking.ranked[0] if ranking.ranked else None
        logger.info(
            "region ranking: selected=%s reduction=%+.1f%% (top.score=%.3f, source=%s)",
            result.get("selected_region"), result.get("estimated_reduction_pct"),
            top.score if top else 0.0, result.get("snapshot_source"),
        )
        return {"region_ranking": result}

    def analyze(state: AgentState) -> AgentState:
        forecast = state.get("forecast", {})
        metrics = state.get("metrics", {})
        workload = state.get("workload", {})
        region_ranking = state.get("region_ranking") or {}

        # Use the TOP-RANKED region's intensity for the sustainability score when
        # available — that's the carbon we'd actually pay if we deploy there.
        ranked = region_ranking.get("ranked", [])
        if ranked:
            intensity = float(ranked[0].get("current_intensity") or
                              forecast.get("predicted_intensity_gco2_per_kwh", 0.0))
        else:
            intensity = forecast.get("predicted_intensity_gco2_per_kwh", 0.0)

        scores = compute_scores(
            predicted_intensity=intensity,
            cpu=metrics.get("cpu_utilization", 0.0),
            mem=metrics.get("memory_utilization", 0.0),
            workload=workload,
        )
        rule = rule_recommend(scores, workload, region_info=region_ranking)
        logger.info(
            "scores=%s  rule.action=%s  target_region=%s",
            scores.to_dict(), rule["action"], rule.get("target_region"),
        )
        return {"scores": scores.to_dict(), "rule_recommendation": rule}

    def reason(state: AgentState) -> AgentState:
        get_exporter().mark_stage("reason")
        if not state.get("use_llm", True):
            return {"llm_response_raw": "<skipped>"}

        # Pass the regional ranking (top-5 only — keeps the prompt small) to the LLM.
        ranking = state.get("region_ranking") or {}
        top5 = (ranking.get("ranked") or [])[:5]
        snapshot = {
            "workload": state.get("workload", {}),
            "forecast": state.get("forecast", {}),
            "metrics": state.get("metrics", {}),
            "k8s_health": state.get("k8s_health", {}),
            "regions_top5": top5,
            "selected_region": ranking.get("selected_region"),
            "estimated_reduction_pct": ranking.get("estimated_reduction_pct"),
            "home_region_id": ranking.get("home_region_id"),
        }
        decision, raw = reasoner.reason(
            snapshot=snapshot,
            rule_recommendation=state["rule_recommendation"],
            sustainability_score=state["scores"]["sustainability_score"],
            workload_priority_score=state["scores"]["workload_priority_score"],
        )
        memory.log_reasoning(
            response=raw,
            model=reasoner.client.model,
            ok=decision is not None,
            prompt_hash=reasoner.prompt_hash(snapshot),
        )
        update: AgentState = {"llm_response_raw": raw}
        if decision is not None:
            update["decision"] = {**decision, "source": "llm"}
        return update

    def decide(state: AgentState) -> AgentState:
        get_exporter().mark_stage("decide")
        llm_decision = state.get("decision")
        rule = state["rule_recommendation"]
        final = reconcile(rule, llm_decision)

        ranking = state.get("region_ranking") or {}

        # Rich rationale — keep the LLM's own sentence as a Note: line.
        llm_note = (
            final.get("rationale")
            if final.get("source") in ("hybrid", "llm")
            else None
        )
        final["rationale"] = compose_rich_rationale(
            decision=final,
            ranking_result=ranking,
            scores=state.get("scores") or {},
            forecast=state.get("forecast") or {},
            metrics=state.get("metrics") or {},
            workload=state.get("workload") or {},
            llm_note=llm_note,
        )

        context = {
            "sustainability_score": state["scores"]["sustainability_score"],
            "workload_priority_score": state["scores"]["workload_priority_score"],
            "predicted_intensity": state["forecast"].get("predicted_intensity_gco2_per_kwh"),
            "predicted_band": state["forecast"].get("predicted_band"),
            "workload_id": (state.get("workload") or {}).get("id"),
            "selected_region": final.get("target_region") or ranking.get("selected_region"),
            "selected_region_id": final.get("target_region_id") or ranking.get("selected_region_id"),
            "estimated_reduction_pct": final.get("estimated_reduction_pct"),
            "region_rankings": ranking.get("ranked"),
        }
        decision_id = memory.log_decision(final, context=context)

        # Push regional metrics + live reasoning from the same in-process
        # exporter singleton.
        exp = get_exporter()
        if ranking:
            exp.update_regions(ranking)
            # Forecast trend for the SELECTED region — drives the dashboard.
            top = (ranking.get("ranked") or [None])[0]
            if top is not None:
                exp.update_forecast_trend(
                    current=float(top.get("current_intensity") or 0.0),
                    next_2h_avg=top.get("next_2h_avg"),
                )
        region_name = final.get("target_region") or "unknown"
        exp.observe_regional_decision(region_name, final["action"])
        exp.update_reasoning(final, ranking)
        exp.mark_stage("orchestrate")

        logger.info(
            "DECISION #%d  action=%s  region=%s  reduction=%+.1f%%  source=%s  confidence=%.2f",
            decision_id, final["action"], region_name,
            float(final.get("estimated_reduction_pct") or 0.0),
            final["source"], final.get("confidence", 0.0),
        )
        # Optionally annotate the live deployment so kubectl describe shows it.
        if state.get("dry_run", True) is False:
            k8s_tool.annotate_decision("carbon-workload", final, dry_run=False)
        return {"decision": final, "memory_decision_id": decision_id}

    return {
        "fetch_forecast": fetch_forecast,
        "fetch_regional": fetch_regional,
        "fetch_metrics": fetch_metrics,
        "fetch_k8s_state": fetch_k8s_state,
        "rank_regions": rank_regions,
        "analyze": analyze,
        "reason": reason,
        "decide": decide,
    }


# ---------------------------------------------------------------------------
# Compile graph
# ---------------------------------------------------------------------------
def build_graph(**overrides) -> Any:
    nodes = make_nodes(**overrides)
    graph = StateGraph(AgentState)
    for name, fn in nodes.items():
        graph.add_node(name, fn)
    graph.add_edge(START, "fetch_forecast")
    graph.add_edge("fetch_forecast", "fetch_regional")
    graph.add_edge("fetch_regional", "fetch_metrics")
    graph.add_edge("fetch_metrics", "fetch_k8s_state")
    graph.add_edge("fetch_k8s_state", "rank_regions")
    graph.add_edge("rank_regions", "analyze")
    graph.add_edge("analyze", "reason")
    graph.add_edge("reason", "decide")
    graph.add_edge("decide", END)
    return graph.compile()


def run_once(workload: dict | None = None, use_llm: bool = True, dry_run: bool = True) -> dict:
    """Convenience runner used by the CLI and the simulation."""
    workload = workload or {"id": "demo-1", "priority": "normal", "est_cpu": 0.2, "est_mem_mb": 128}
    app = build_graph()
    final_state: AgentState = app.invoke(
        {"workload": workload, "use_llm": use_llm, "dry_run": dry_run}
    )
    return {
        "workload": workload,
        "forecast": final_state.get("forecast"),
        "regional_snapshot": final_state.get("regional_snapshot"),
        "region_ranking": final_state.get("region_ranking"),
        "metrics": final_state.get("metrics"),
        "k8s_health": final_state.get("k8s_health"),
        "scores": final_state.get("scores"),
        "decision": final_state.get("decision"),
        "memory_decision_id": final_state.get("memory_decision_id"),
    }
