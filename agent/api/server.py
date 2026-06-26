"""FastAPI REST surface for the Phase 4 platform.

Endpoints:
    GET  /health         service + subsystem health
    GET  /forecast       current carbon forecast (loads best_model.json)
    GET  /metrics        Prometheus exposition (sustaincloud_* series)
    POST /decision       run one full LangGraph pass for a given workload
    GET  /sustainability latest scores summary
    GET  /deployments    recent decision history + live K8s state
    POST /simulation     kick off N synthetic ticks (rule + optional LLM)
    POST /agent/tick     force a single agent iteration synchronously
    GET  /agent/status   inspect background-runtime state + latest decision

Run with:
    uvicorn agent.api.server:app --host 0.0.0.0 --port 8088

Environment variables:
    AGENT_BACKGROUND      "true" (default) starts the agent loop in a thread
                          inside this same FastAPI process — REQUIRED for the
                          /metrics endpoint to expose live agent state.
    AGENT_INTERVAL_S      seconds between iterations (default: 30)
    AGENT_USE_LLM         "true" (default) — set to "false" to disable Ollama
    AGENT_DRY_RUN         "true" (default) — set to "false" to apply mutations
"""
from __future__ import annotations

import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

from agent.deployment.orchestrator import DeploymentOrchestrator
from agent.exporter.sustainability_exporter import get_exporter
from agent.memory.store import MemoryStore
from agent.reasoning.llm_reasoner import Reasoner
from agent.scheduler.decision_engine import (
    compute_scores,
    reconcile,
    rule_recommend,
)
from agent.scheduler.region_ranker import rank as rank_regions_fn
from agent.tools.forecast_tool import ForecastTool
from agent.tools.k8s_tool import KubernetesTool
from agent.tools.ollama_client import OllamaClient
from agent.tools.prometheus_tool import PrometheusTool
from agent.tools.regional_carbon import RegionalCarbonService
from agent.utils.logging_setup import get_logger

logger = get_logger("agent.api")


# ---------------------------------------------------------------------------
# Background agent runtime — launched in this same process so the
# `/metrics` endpoint exposes the live exporter state (NOT a stale per-process
# singleton). This is the fix for the classic "metrics stuck at 0" bug.
# ---------------------------------------------------------------------------
_AGENT_THREAD: threading.Thread | None = None
_AGENT_RUNTIME = None  # type: ignore[assignment]
_AGENT_STARTED_AT: float | None = None


def _env_bool(name: str, default: bool) -> bool:
    return os.environ.get(name, str(default)).strip().lower() in {"1", "true", "yes", "y", "on"}


def _start_background_agent() -> None:
    """Start the agent loop in a daemon thread inside this FastAPI process."""
    global _AGENT_THREAD, _AGENT_RUNTIME, _AGENT_STARTED_AT
    if _AGENT_THREAD is not None and _AGENT_THREAD.is_alive():
        logger.info("background agent already running — skip")
        return
    if not _env_bool("AGENT_BACKGROUND", True):
        logger.info("AGENT_BACKGROUND=false — not starting the in-process runtime")
        return

    # Lazy import — keeps this module importable in test contexts that just
    # want the FastAPI `app` without spinning up tools.
    from agent.main import AgentRuntime

    use_llm = _env_bool("AGENT_USE_LLM", True)
    dry_run = _env_bool("AGENT_DRY_RUN", True)
    interval = int(os.environ.get("AGENT_INTERVAL_S", "30"))

    try:
        _AGENT_RUNTIME = AgentRuntime(use_llm=use_llm, dry_run=dry_run)
    except Exception as exc:  # noqa: BLE001
        logger.exception("failed to construct AgentRuntime: %s", exc)
        return

    def _loop() -> None:
        try:
            _AGENT_RUNTIME.run_forever(interval_s=interval)
        except Exception as exc:  # noqa: BLE001
            logger.exception("background agent crashed: %s", exc)

    _AGENT_THREAD = threading.Thread(target=_loop, name="agent-runtime", daemon=True)
    _AGENT_THREAD.start()
    _AGENT_STARTED_AT = time.time()
    logger.info(
        "background agent runtime started (interval=%ds dry_run=%s use_llm=%s pid=%d)",
        interval, dry_run, use_llm, os.getpid(),
    )


@asynccontextmanager
async def lifespan(app: FastAPI):  # noqa: ARG001
    _start_background_agent()
    try:
        yield
    finally:
        from agent.main import _SHUTDOWN

        _SHUTDOWN.set()
        logger.info("FastAPI lifespan exit — signalled agent shutdown")


app = FastAPI(
    title="SustainSched API",
    description="Phase 4 — Agentic AI sustainable Kubernetes orchestration",
    version="0.4.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------
class WorkloadRequest(BaseModel):
    id: str = Field(default="api-workload-1")
    priority: str = Field(default="normal", pattern="^(low|normal|high)$")
    est_cpu: float = Field(default=0.2, ge=0.0, le=4.0)
    est_mem_mb: int = Field(default=128, ge=16, le=8192)
    est_runtime_minutes: int = Field(default=10, ge=1, le=1440)


class DecisionRequest(BaseModel):
    workload: WorkloadRequest = Field(default_factory=WorkloadRequest)
    use_llm: bool = True
    apply: bool = False


class SimulationRequest(BaseModel):
    steps: int = Field(default=10, ge=1, le=500)
    seed: int = 42
    use_llm: bool = False


# ---------------------------------------------------------------------------
# Lazy global tools — initialised on first /health or first request.
# ---------------------------------------------------------------------------
class _Tools:
    def __init__(self):
        self.forecast: ForecastTool | None = None
        self.prom = PrometheusTool()
        self.k8s = KubernetesTool()
        self.orchestrator = DeploymentOrchestrator(self.k8s)
        self.memory = MemoryStore()
        self.ollama = OllamaClient()
        self.exporter = get_exporter()
        self.reasoner: Reasoner | None = None
        self.regional = RegionalCarbonService()

    def ensure_forecast(self) -> ForecastTool:
        if self.forecast is None:
            self.forecast = ForecastTool()
        return self.forecast

    def ensure_reasoner(self) -> Reasoner | None:
        if not self.ollama.health() or not self.ollama.has_model():
            return None
        if self.reasoner is None:
            self.reasoner = Reasoner(self.ollama)
        return self.reasoner


_T = _Tools()


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health")
def health() -> dict[str, Any]:
    forecast_ok = True
    forecast_error = None
    try:
        _T.ensure_forecast()
    except Exception as exc:
        forecast_ok = False
        forecast_error = str(exc)

    return {
        "service": "ok",
        "subsystems": {
            "forecast_tool": {"ok": forecast_ok, "error": forecast_error},
            "prometheus": {"ok": _T.prom.health(), "url": _T.prom.base_url},
            "kubernetes": {"ok": _T.k8s.reachable, "namespace": _T.k8s.namespace},
            "ollama": {
                "ok": _T.ollama.health(),
                "model": _T.ollama.model,
                "model_loaded": _T.ollama.has_model(),
            },
        },
        "memory": _T.memory.counts(),
    }


@app.get("/forecast")
def forecast() -> dict[str, Any]:
    try:
        tool = _T.ensure_forecast()
        result = tool.predict().to_dict()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    _T.exporter.update_forecast(result)
    _T.memory.log_forecast(result)
    return result


@app.get("/metrics")
def prom_metrics() -> Response:
    body, content_type = _T.exporter.render()
    return Response(content=body, media_type=content_type)


@app.get("/sustainability")
def sustainability() -> dict[str, Any]:
    """Combine the latest forecast + Prometheus snapshot + scores into one summary."""
    fc = _T.ensure_forecast().predict().to_dict()
    metrics = _T.prom.snapshot().to_dict()
    scores = compute_scores(
        predicted_intensity=fc["predicted_intensity_gco2_per_kwh"],
        cpu=metrics["cpu_utilization"],
        mem=metrics["memory_utilization"],
        workload={"priority": "normal"},
    ).to_dict()
    _T.exporter.update_forecast(fc)
    _T.exporter.update_scores(scores)
    return {"forecast": fc, "metrics": metrics, "scores": scores}


@app.get("/deployments")
def deployments(limit: int = 20) -> dict[str, Any]:
    return {
        "k8s_health": _T.k8s.health().to_dict(),
        "recent_decisions": _T.memory.recent_decisions(limit=limit),
        "counts": _T.memory.counts(),
    }


@app.post("/decision")
def make_decision(req: DecisionRequest) -> dict[str, Any]:
    workload = req.workload.model_dump()
    fc = _T.ensure_forecast().predict().to_dict()
    metrics = _T.prom.snapshot().to_dict()
    k8s_state = _T.k8s.health().to_dict()
    scores = compute_scores(
        predicted_intensity=fc["predicted_intensity_gco2_per_kwh"],
        cpu=metrics["cpu_utilization"],
        mem=metrics["memory_utilization"],
        workload=workload,
    )
    rule = rule_recommend(scores, workload)

    llm_decision = None
    raw = "<skipped>"
    if req.use_llm:
        reasoner = _T.ensure_reasoner()
        if reasoner is not None:
            llm_decision, raw = reasoner.reason(
                snapshot={
                    "workload": workload, "forecast": fc,
                    "metrics": metrics, "k8s_health": k8s_state,
                },
                rule_recommendation=rule,
                sustainability_score=scores.sustainability_score,
                workload_priority_score=scores.workload_priority_score,
            )
            _T.memory.log_reasoning(
                response=raw, model=reasoner.client.model, ok=llm_decision is not None,
            )

    decision = reconcile(rule, llm_decision)
    _T.exporter.update_forecast(fc)
    _T.exporter.update_scores(scores.to_dict())
    _T.exporter.observe_decision(decision)

    decision_id = _T.memory.log_decision(
        decision,
        context={
            "sustainability_score": scores.sustainability_score,
            "workload_priority_score": scores.workload_priority_score,
            "predicted_intensity": fc.get("predicted_intensity_gco2_per_kwh"),
            "predicted_band": fc.get("predicted_band"),
            "workload_id": workload.get("id"),
        },
    )

    deployment = _T.orchestrator.apply(decision, dry_run=not req.apply).to_dict()
    _T.exporter.observe_deployment(deployment["action"], deployment["outcome"])

    return {
        "decision": decision,
        "decision_id": decision_id,
        "rule": rule,
        "scores": scores.to_dict(),
        "forecast": fc,
        "metrics": metrics,
        "deployment": deployment,
    }


@app.post("/simulation")
def run_simulation(req: SimulationRequest) -> dict[str, Any]:
    """Run N synthetic ticks via the simulation suite and return summary stats."""
    from simulation.workload_generator import WorkloadGenerator
    from simulation.carbon_fluctuation_simulator import CarbonFluctuationSimulator
    from simulation.cluster_load_simulator import ClusterLoadSimulator
    from simulation.migration_simulator import MigrationSimulator

    workload_gen = WorkloadGenerator(seed=req.seed)
    carbon_sim = CarbonFluctuationSimulator(seed=req.seed)
    load_sim = ClusterLoadSimulator(seed=req.seed)
    migration_sim = MigrationSimulator()

    actions: dict[str, int] = {}
    reasoner = _T.ensure_reasoner() if req.use_llm else None

    for tick in range(req.steps):
        workload = workload_gen.next()
        forecast = carbon_sim.next(tick)
        metrics = load_sim.next(tick)
        scores = compute_scores(
            predicted_intensity=forecast["predicted_intensity_gco2_per_kwh"],
            cpu=metrics["cpu_utilization"],
            mem=metrics["memory_utilization"],
            workload=workload,
        )
        rule = rule_recommend(scores, workload)
        llm_dec = None
        if reasoner is not None:
            llm_dec, _ = reasoner.reason(
                snapshot={"workload": workload, "forecast": forecast,
                          "metrics": metrics, "k8s_health": {}},
                rule_recommendation=rule,
                sustainability_score=scores.sustainability_score,
                workload_priority_score=scores.workload_priority_score,
            )
        decision = reconcile(rule, llm_dec)
        actions[decision["action"]] = actions.get(decision["action"], 0) + 1
        migration_sim.observe(decision)

        _T.exporter.update_forecast(forecast)
        _T.exporter.update_scores(scores.to_dict())
        _T.exporter.observe_decision(decision)
        _T.memory.log_forecast(forecast)
        _T.memory.log_decision(
            decision,
            context={
                "sustainability_score": scores.sustainability_score,
                "workload_priority_score": scores.workload_priority_score,
                "predicted_intensity": forecast["predicted_intensity_gco2_per_kwh"],
                "predicted_band": forecast["predicted_band"],
                "workload_id": workload["id"],
            },
        )

    return {
        "steps": req.steps,
        "actions": actions,
        "migrations": migration_sim.summary(),
    }


class BurstRequest(BaseModel):
    count: int = Field(default=10, ge=1, le=200,
                       description="How many ticks to run in a tight loop")
    priority: str = Field(default="normal", pattern="^(low|normal|high)$")
    latency_sensitivity: str = Field(default="normal", pattern="^(low|normal|high)$")
    use_llm: bool = Field(default=False,
                          description="If true, each burst tick calls Ollama. "
                                      "Default false so a burst stays snappy.")


@app.post("/agent/burst")
def agent_burst(req: BurstRequest) -> dict[str, Any]:
    """Generate a *visible* spike of agent activity for demos / load testing.

    Fires `count` consecutive `AgentRuntime.step()` calls through the same
    in-process exporter that Prometheus is already scraping — so the burst
    shows up immediately as rate(decisions_total) on every existing panel.
    """
    if _AGENT_RUNTIME is None:
        raise HTTPException(
            status_code=503,
            detail="background agent runtime not active; set AGENT_BACKGROUND=true",
        )
    actions: dict[str, int] = {}
    regions: dict[str, int] = {}
    for i in range(req.count):
        workload = {
            "id": f"burst-{int(time.time())}-{i}",
            "priority": req.priority,
            "latency_sensitivity": req.latency_sensitivity,
            "est_cpu": 0.3,
            "est_mem_mb": 256,
            "est_runtime_minutes": 20,
        }
        # Force-disable LLM for individual ticks if the caller asked for the
        # default (no-LLM) fast path, without mutating the shared runtime.
        prev = _AGENT_RUNTIME.reasoner
        if not req.use_llm:
            _AGENT_RUNTIME.reasoner = None
        try:
            r = _AGENT_RUNTIME.step(workload)
        finally:
            _AGENT_RUNTIME.reasoner = prev
        action = r["decision"]["action"]
        region = r["decision"].get("target_region") or "unknown"
        actions[action] = actions.get(action, 0) + 1
        regions[region] = regions.get(region, 0) + 1
    return {"ticks": req.count, "actions": actions, "regions_picked": regions}


@app.get("/agent/insights")
def agent_insights(limit: int = 50) -> dict[str, Any]:
    """Aggregate recent decision history into a memory-intelligence summary."""
    rows = _T.memory.recent_decisions(limit=limit)
    if not rows:
        return {"count": 0, "summary": {}, "recurring_avoidance": [],
                "action_mix": {}, "source_mix": {}, "regions_by_frequency": []}

    action_mix: dict[str, int] = {}
    source_mix: dict[str, int] = {}
    region_counts: dict[str, int] = {}
    total_reduction = 0.0
    reduction_samples = 0

    for r in rows:
        action_mix[r["action"]] = action_mix.get(r["action"], 0) + 1
        source_mix[r["source"] or "unknown"] = source_mix.get(r["source"] or "unknown", 0) + 1
        reg = r.get("selected_region") or "unknown"
        region_counts[reg] = region_counts.get(reg, 0) + 1
        red = r.get("estimated_reduction_pct")
        if red is not None:
            total_reduction += float(red)
            reduction_samples += 1

    # Regions never chosen in the recent window — "repeated avoidance".
    from agent.regions import schedulable
    chosen = set(region_counts)
    rejected = [r.short_name for r in schedulable() if r.short_name not in chosen]

    return {
        "count": len(rows),
        "summary": {
            "avg_reduction_pct": round(
                total_reduction / reduction_samples if reduction_samples else 0.0, 2
            ),
            "unique_regions_used": len(chosen),
            "most_recent_action": rows[0].get("action"),
            "most_recent_region": rows[0].get("selected_region"),
            "most_recent_rationale": rows[0].get("rationale"),
        },
        "action_mix": action_mix,
        "source_mix": source_mix,
        "regions_by_frequency": sorted(
            region_counts.items(), key=lambda kv: kv[1], reverse=True
        ),
        "recurring_avoidance": rejected,
    }


@app.get("/agent/reasoning")
def agent_reasoning(limit: int = 20) -> dict[str, Any]:
    """Return the most recent reasoning + decision history for live dashboards.

    Reads directly from the SQLite memory store + JSONL mirror so the same
    Phase-3 persistence is the source of truth.
    """
    recent = _T.memory.recent_decisions(limit=limit)
    if not recent:
        return {"latest": None, "history": []}
    latest = recent[0]
    return {
        "latest": {
            "ts": latest.get("ts"),
            "action": latest.get("action"),
            "target_region": latest.get("selected_region"),
            "rationale": latest.get("rationale"),
            "confidence": latest.get("confidence"),
            "source": latest.get("source"),
            "estimated_reduction_pct": latest.get("estimated_reduction_pct"),
        },
        "history": [
            {
                "ts": r.get("ts"),
                "action": r.get("action"),
                "target_region": r.get("selected_region"),
                "rationale": r.get("rationale"),
                "confidence": r.get("confidence"),
                "source": r.get("source"),
            }
            for r in recent
        ],
    }


@app.get("/regions")
def regions_snapshot(force_refresh: bool = False) -> dict[str, Any]:
    """Current carbon intensity + 24h forecast for all UK regions (cached)."""
    snap = _T.regional.snapshot(force_refresh=force_refresh)
    return snap.to_dict()


@app.get("/regions/ranking")
def regions_ranking(
    priority: str = "normal",
    latency_sensitivity: str = "normal",
) -> dict[str, Any]:
    """Rank regions for a workload with the given priority + latency profile."""
    workload = {
        "priority": priority,
        "latency_sensitivity": latency_sensitivity,
        "est_cpu": 0.2,
        "est_mem_mb": 128,
    }
    snap = _T.regional.snapshot()
    cluster_metrics = _T.prom.snapshot().to_dict()
    pressure = max(cluster_metrics.get("cpu_utilization", 0.0),
                   cluster_metrics.get("memory_utilization", 0.0))
    ranking = rank_regions_fn(snap, workload, cluster_pressure=pressure)
    result = ranking.to_dict()
    # Push to the live exporter so /metrics reflects this view.
    _T.exporter.update_regions(result)
    return result


@app.get("/regions/{region_id}")
def region_detail(region_id: int) -> dict[str, Any]:
    """Detail for a single region."""
    snap = _T.regional.snapshot()
    state = snap.regions.get(int(region_id))
    if state is None:
        raise HTTPException(status_code=404, detail=f"region {region_id} not found")
    return state.to_dict()


@app.post("/agent/tick")
def agent_tick(req: DecisionRequest | None = None) -> dict[str, Any]:
    """Force one synchronous iteration of the background agent runtime.

    Handy for demos: lets you tick the platform on demand instead of waiting
    for the interval. Falls back to a one-shot construction if the background
    runtime is not active.
    """
    workload = (req.workload.model_dump() if req else WorkloadRequest().model_dump())
    if _AGENT_RUNTIME is not None:
        return _AGENT_RUNTIME.step(workload)

    # Fallback path — build a transient runtime to honor the request.
    from agent.main import AgentRuntime

    rt = AgentRuntime(use_llm=(req.use_llm if req else True),
                      dry_run=not (req.apply if req else False))
    return rt.step(workload)


@app.get("/agent/status")
def agent_status() -> dict[str, Any]:
    """Inspect the background runtime thread + last memory rows."""
    alive = _AGENT_THREAD is not None and _AGENT_THREAD.is_alive()
    started_at = _AGENT_STARTED_AT
    uptime_s = (time.time() - started_at) if started_at else None
    last_decisions = _T.memory.recent_decisions(limit=5)
    return {
        "background_thread_alive": alive,
        "started_at_unixtime": started_at,
        "uptime_seconds": uptime_s,
        "pid": os.getpid(),
        "config": {
            "interval_s": int(os.environ.get("AGENT_INTERVAL_S", "30")),
            "use_llm": _env_bool("AGENT_USE_LLM", True),
            "dry_run": _env_bool("AGENT_DRY_RUN", True),
        },
        "memory_counts": _T.memory.counts(),
        "recent_decisions": last_decisions,
    }


# ---------------------------------------------------------------------------
# Convenience: `python -m agent.api.server` launches uvicorn directly.
# ---------------------------------------------------------------------------
if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run("agent.api.server:app", host="0.0.0.0", port=8088, reload=False)
