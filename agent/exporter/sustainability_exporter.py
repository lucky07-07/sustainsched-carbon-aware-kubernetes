"""Live sustainability metrics exporter.

Exposes the agent's internal state (last forecast, last scores, decision
counters) on a Prometheus exposition endpoint. Designed to be mounted as a
FastAPI route at `/metrics` AND also served standalone via
`start_standalone_server(port)` for quick local testing.

All metrics share the `sustaincloud_` prefix so they stand out next to the
existing Phase 1 `workload_*` and `kube_*` series.

CRITICAL: this exporter is a Python-module-level singleton. That means it is
shared by every import inside the SAME process — but NOT across processes.
Anyone updating these metrics must run in the same Python process as the
HTTP server that serves `/metrics`. The Phase 4 design enforces this by
starting the agent runtime loop as a background thread inside the FastAPI
process (see `agent/api/server.py` lifespan).
"""
from __future__ import annotations

import threading
import time
from typing import Iterable

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
    start_http_server,
)

from agent.scheduler.decision_engine import ALLOWED_ACTIONS
from agent.utils.logging_setup import get_logger

logger = get_logger("agent.exporter")


# ---------------------------------------------------------------------------
# Carbon baseline used by the reduction-estimate gauge.
# 230 gCO2/kWh is the UK 2022-2023 grid annual average — anything below that
# is treated as a "saving" relative to a naive non-carbon-aware deployment.
# ---------------------------------------------------------------------------
CARBON_BASELINE_GCO2 = 230.0


class SustainabilityExporter:
    """Thread-safe holder for all `sustaincloud_*` Prometheus series."""

    def __init__(self, registry: CollectorRegistry | None = None):
        self.registry = registry or CollectorRegistry()
        self._lock = threading.Lock()

        # --- Forecast ---------------------------------------------------
        self.predicted_intensity = Gauge(
            "sustaincloud_predicted_carbon_intensity_gco2_per_kwh",
            "Most recent predicted UK carbon intensity (gCO2/kWh)",
            registry=self.registry,
        )
        self.forecast_age_seconds = Gauge(
            "sustaincloud_forecast_age_seconds",
            "Seconds since the most recent forecast was produced",
            registry=self.registry,
        )
        self.forecast_model = Gauge(
            "sustaincloud_forecast_model_info",
            "Which forecasting model is currently selected (label-only metric)",
            ["model_name"],
            registry=self.registry,
        )
        self.forecast_confidence = Gauge(
            "sustaincloud_forecast_confidence",
            "Confidence proxy for the active forecast model (1 - normalized RMSE)",
            registry=self.registry,
        )
        self.carbon_reduction_estimate = Gauge(
            "sustaincloud_carbon_reduction_estimate_pct",
            "Estimated % carbon reduction vs the UK 230 gCO2/kWh baseline; "
            "positive = cleaner than average, negative = dirtier.",
            registry=self.registry,
        )

        # --- Scores -----------------------------------------------------
        self.sustainability_score = Gauge(
            "sustaincloud_sustainability_score",
            "0 = bad, 1 = clean carbon window",
            registry=self.registry,
        )
        self.cluster_headroom_score = Gauge(
            "sustaincloud_cluster_headroom_score",
            "0 = saturated cluster, 1 = idle",
            registry=self.registry,
        )
        self.workload_priority_score = Gauge(
            "sustaincloud_workload_priority_score",
            "Mapped workload priority (low/normal/high) to 0..1",
            registry=self.registry,
        )
        self.combined_score = Gauge(
            "sustaincloud_combined_score",
            "Weighted blend that drives the rule recommendation",
            registry=self.registry,
        )
        self.workload_pressure = Gauge(
            "sustaincloud_workload_pressure",
            "Synthetic load pressure: cpu_util * (1 + priority_weight) — bigger = busier",
            registry=self.registry,
        )

        # --- Decisions --------------------------------------------------
        self.decisions_total = Counter(
            "sustaincloud_decisions_total",
            "Number of scheduling decisions emitted, by action + source",
            ["action", "source"],
            registry=self.registry,
        )
        # Initialize known label combinations so the panel never shows "no data".
        for action in ALLOWED_ACTIONS:
            for source in ("rule", "hybrid", "llm"):
                self.decisions_total.labels(action=action, source=source)

        self.last_decision_confidence = Gauge(
            "sustaincloud_last_decision_confidence",
            "Confidence of the most recent decision (0..1)",
            registry=self.registry,
        )
        self.active_policy_mode = Gauge(
            "sustaincloud_active_policy_mode",
            "1 if LLM (Ollama) reasoning is currently active, 0 if rule-only",
            registry=self.registry,
        )
        # Convenience info labels — set by observe_decision so Grafana stat
        # panels with "labels in legend" show the latest action / source.
        self.last_action_info = Gauge(
            "sustaincloud_last_action_info",
            "Label-only gauge: 1 for the most recent action; 0 for the rest.",
            ["action"],
            registry=self.registry,
        )
        for action in ALLOWED_ACTIONS:
            self.last_action_info.labels(action=action).set(0.0)
        self.last_source_info = Gauge(
            "sustaincloud_last_source_info",
            "Label-only gauge: 1 for the most recent decision source; 0 for the rest.",
            ["source"],
            registry=self.registry,
        )
        for source in ("rule", "hybrid", "llm"):
            self.last_source_info.labels(source=source).set(0.0)

        # --- Deployment / orchestration outcomes ----------------------
        self.deployment_results = Counter(
            "sustaincloud_deployment_results_total",
            "Outcomes of orchestration actions applied to Kubernetes",
            ["action", "outcome"],  # outcome in {success, failure, dry_run}
            registry=self.registry,
        )
        # Compatibility alias requested by Phase 4 spec — same data, simpler name.
        self.orchestration_actions = Counter(
            "sustaincloud_orchestration_actions_total",
            "Total orchestration actions taken by the agent, by action",
            ["action"],
            registry=self.registry,
        )
        for action in ALLOWED_ACTIONS:
            self.orchestration_actions.labels(action=action)

        # --- Runtime liveness -----------------------------------------
        self.agent_loop_iterations = Counter(
            "sustaincloud_agent_loop_iterations_total",
            "Number of completed runtime iterations of agent/main.py",
            registry=self.registry,
        )
        self.agent_loop_errors = Counter(
            "sustaincloud_agent_loop_errors_total",
            "Number of iterations that ended in an exception",
            registry=self.registry,
        )
        self.last_iteration_timestamp = Gauge(
            "sustaincloud_last_iteration_unixtime",
            "Unix timestamp of the last successful iteration",
            registry=self.registry,
        )

        # --- Multi-region orchestration -------------------------------
        # NOTE: 14 schedulable regions x O(1) values each = bounded cardinality.
        self.region_carbon_intensity = Gauge(
            "sustaincloud_region_carbon_intensity_gco2_per_kwh",
            "Current carbon intensity per UK region",
            ["region_id", "region"],
            registry=self.registry,
        )
        self.region_next_2h_avg = Gauge(
            "sustaincloud_region_next_2h_avg_gco2_per_kwh",
            "Forecasted average carbon intensity over the next 2 hours per region",
            ["region_id", "region"],
            registry=self.registry,
        )
        self.region_sustainability_score = Gauge(
            "sustaincloud_region_sustainability_score",
            "Per-region sustainability score (0=bad, 1=clean)",
            ["region_id", "region"],
            registry=self.registry,
        )
        self.region_score = Gauge(
            "sustaincloud_region_score",
            "Combined per-region score used to pick the deployment region",
            ["region_id", "region"],
            registry=self.registry,
        )
        self.region_rank = Gauge(
            "sustaincloud_region_rank",
            "Per-region rank: 1 = best deployment target, 14 = worst",
            ["region_id", "region"],
            registry=self.registry,
        )
        self.selected_region_info = Gauge(
            "sustaincloud_selected_region_info",
            "Label-only gauge: 1 for the currently selected deployment region",
            ["region_id", "region"],
            registry=self.registry,
        )
        self.best_region_score = Gauge(
            "sustaincloud_best_region_score",
            "Score of the top-ranked region (what the agent picked)",
            registry=self.registry,
        )
        self.estimated_carbon_reduction = Gauge(
            "sustaincloud_estimated_carbon_reduction_pct",
            "Estimated % carbon reduction by deploying to the selected region "
            "vs the agent's home region",
            registry=self.registry,
        )
        self.regional_migrations_total = Counter(
            "sustaincloud_regional_migrations_total",
            "Number of region migrations performed, by source/target region",
            ["from_region", "to_region"],
            registry=self.registry,
        )
        self.regional_decisions_total = Counter(
            "sustaincloud_regional_decisions_total",
            "Decisions emitted, broken down by selected region + action",
            ["region", "action"],
            registry=self.registry,
        )
        self.regional_snapshot_source = Gauge(
            "sustaincloud_regional_snapshot_source_info",
            "Label-only gauge: 1 for the source of the most recent regional snapshot "
            "(live / cache / cache-stale / fallback).",
            ["source"],
            registry=self.registry,
        )
        for s in ("live", "cache", "cache-stale", "fallback"):
            self.regional_snapshot_source.labels(source=s).set(0.0)

        # State held in-process so we can compute migrations.
        self._last_selected_region: str | None = None

        # --- Live AI reasoning + workflow telemetry ------------------
        # The rationale lives as a Prometheus *label* on a value=1 gauge.
        # We `.clear()` before each write so the series count stays at 1
        # (no cardinality blow-up despite the changing label).
        self.last_reasoning_info = Gauge(
            "sustaincloud_last_reasoning_info",
            "Most recent AI reasoning summary (rationale lives in the label, value is always 1).",
            ["action", "region", "source", "rationale"],
            registry=self.registry,
        )
        # Live timeline of which workflow stage is currently active.
        self.current_workflow_stage = Gauge(
            "sustaincloud_current_workflow_stage",
            "Which stage of the observe -> forecast -> compare -> rank -> reason "
            "-> decide -> orchestrate pipeline is currently executing.",
            ["stage"],
            registry=self.registry,
        )
        for s in (
            "observe", "forecast", "compare", "rank", "reason", "decide", "orchestrate", "idle"
        ):
            self.current_workflow_stage.labels(stage=s).set(0.0)
        # Bumped each time we enter a stage — gives Grafana a rate() series.
        self.workflow_stage_entries_total = Counter(
            "sustaincloud_workflow_stage_entries_total",
            "Cumulative count of how many times each pipeline stage has run.",
            ["stage"],
            registry=self.registry,
        )
        # Forecast trend: signed magnitude in 0..1 — positive = grid getting
        # dirtier in the next 2h, negative = getting cleaner.
        self.forecast_trend = Gauge(
            "sustaincloud_forecast_trend",
            "Direction of the next-2h carbon forecast for the selected region: "
            "+1 = strongly worsening, -1 = strongly improving.",
            registry=self.registry,
        )
        # Rejected regions in the latest decision (rank > 1, top N=4 by rank).
        self.rejected_region_info = Gauge(
            "sustaincloud_rejected_region_info",
            "Label-only gauge: 1 for each region that came up in the ranking "
            "but was NOT selected; rank label gives its position.",
            ["region", "rank", "reason"],
            registry=self.registry,
        )
        # Most recent LLM reasoning latency surfaced as a simple gauge so
        # dashboards do not have to compute histogram quantiles.
        self.llm_reasoning_latency_seconds = Gauge(
            "sustaincloud_llm_reasoning_latency_seconds",
            "Wall-clock duration of the most recent Ollama JSON-reasoning call.",
            registry=self.registry,
        )
        # High-level orchestration state — visible on the dashboard so a viewer
        # can tell at a glance "the agent is running" vs "idle".
        self.orchestration_state = Gauge(
            "sustaincloud_orchestration_state",
            "1 for the active orchestration state at scrape time (label = state).",
            ["state"],
            registry=self.registry,
        )
        for s in ("idle", "running", "degraded"):
            self.orchestration_state.labels(state=s).set(0.0)
        self.orchestration_state.labels(state="idle").set(1.0)

        # --- Research-grade impact metrics ----------------------------
        # Energy assumption used for carbon-avoided math. We expose it so the
        # dashboard can render absolute grams without hiding the assumption.
        self.assumed_kwh_per_deployment = Gauge(
            "sustaincloud_assumed_kwh_per_deployment",
            "Energy assumption (kWh per workload deployment) used to convert "
            "intensity deltas into absolute carbon savings.",
            registry=self.registry,
        )
        self.assumed_kwh_per_deployment.set(0.1)  # 100 Wh per workload run, conservative

        self.carbon_avoided_grams_total = Counter(
            "sustaincloud_carbon_avoided_grams_total",
            "Cumulative gCO2 avoided by selecting a region cleaner than the home region.",
            registry=self.registry,
        )
        self.dirty_carbon_grams_total = Counter(
            "sustaincloud_dirty_carbon_grams_total",
            "Cumulative gCO2 that would have been emitted if every workload had "
            "run in the home region instead of the selected one.",
            registry=self.registry,
        )
        self.green_deployments_total = Counter(
            "sustaincloud_green_deployments_total",
            "Workloads deployed to a region whose current carbon intensity was below CARBON_LOW.",
            registry=self.registry,
        )
        self.dirty_deployments_avoided_total = Counter(
            "sustaincloud_dirty_deployments_avoided_total",
            "Decisions where the agent migrated away from a home region that was above CARBON_HIGH.",
            registry=self.registry,
        )
        # Avoidance tracking — how often each region was offered but rejected.
        self.region_avoidance_total = Counter(
            "sustaincloud_region_avoidance_total",
            "Cumulative count of decisions in which this region was ranked but NOT chosen.",
            ["region"],
            registry=self.registry,
        )
        # Per-region forecast volatility (max - min) over the 24h horizon.
        self.forecast_volatility = Gauge(
            "sustaincloud_forecast_volatility_gco2_per_kwh",
            "Forecast volatility per region: 24h forecast max minus min, gCO2/kWh.",
            ["region"],
            registry=self.registry,
        )
        self.forecast_stability_score = Gauge(
            "sustaincloud_forecast_stability_score",
            "0 = chaotic forecast, 1 = rock-steady forecast across all regions.",
            registry=self.registry,
        )
        # Autonomy: EMA of how often a decision was influenced by the LLM.
        self.autonomy_score = Gauge(
            "sustaincloud_autonomy_score",
            "EMA over recent decisions: 0 = pure rule-engine, 1 = LLM-driven on every iteration.",
            registry=self.registry,
        )
        # Internal EMA state used by observe_decision.
        self._autonomy_ema: float = 0.0
        self._autonomy_alpha: float = 0.2

        # --- LLM observability ---------------------------------------
        self.llm_response_seconds = Histogram(
            "sustaincloud_llm_response_seconds",
            "Latency of Ollama JSON-reasoning calls",
            buckets=(0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 13.0, 21.0, 34.0),
            registry=self.registry,
        )
        self.llm_calls_total = Counter(
            "sustaincloud_llm_calls_total",
            "Total LLM reasoning calls, by outcome (ok / error)",
            ["outcome"],
            registry=self.registry,
        )
        for o in ("ok", "error"):
            self.llm_calls_total.labels(outcome=o)

        self._last_forecast_at: float | None = None

    # ------------------------------------------------------------------
    # Updaters used by agent/main.py
    # ------------------------------------------------------------------
    def update_forecast(self, forecast: dict) -> None:
        with self._lock:
            value = float(forecast.get("predicted_intensity_gco2_per_kwh", 0.0))
            self.predicted_intensity.set(value)
            self._last_forecast_at = time.time()

            # The label-only gauge: set value to 1 for the active model, 0 for others.
            name = str(forecast.get("model_name", "unknown"))
            for known in ("lstm", "gru", "xgboost", "sim", "unknown"):
                self.forecast_model.labels(model_name=known).set(1.0 if known == name else 0.0)

            # Carbon reduction estimate vs the UK 230 gCO2/kWh baseline.
            #   > 0   cleaner than average  -> sustainability win
            #   < 0   dirtier than average  -> sustainability cost
            if value > 0:
                pct = (CARBON_BASELINE_GCO2 - value) / CARBON_BASELINE_GCO2 * 100.0
                self.carbon_reduction_estimate.set(pct)
            else:
                self.carbon_reduction_estimate.set(0.0)

            # Forecast confidence proxy: 1 - normalised RMSE on the test set.
            # Anything not present is silently skipped.
            metrics = forecast.get("test_metrics") or {}
            rmse = metrics.get("rmse")
            if rmse is not None and value > 0:
                try:
                    self.forecast_confidence.set(
                        max(0.0, min(1.0, 1.0 - float(rmse) / max(value, 1.0)))
                    )
                except (TypeError, ValueError):
                    pass

            logger.debug(
                "exporter.update_forecast value=%.2f model=%s reduction_pct=%.2f",
                value, name, (CARBON_BASELINE_GCO2 - value) / CARBON_BASELINE_GCO2 * 100.0,
            )

    def update_scores(self, scores: dict) -> None:
        with self._lock:
            sus = float(scores.get("sustainability_score", 0.0))
            head = float(scores.get("cluster_headroom_score", 0.0))
            prio = float(scores.get("workload_priority_score", 0.0))
            comb = float(scores.get("combined_score", 0.0))
            self.sustainability_score.set(sus)
            self.cluster_headroom_score.set(head)
            self.workload_priority_score.set(prio)
            self.combined_score.set(comb)
            # cpu_util is encoded in headroom indirectly. We use (1-head) as the
            # cpu proxy here, multiplied by priority for a simple "pressure" signal.
            self.workload_pressure.set((1.0 - head) * (1.0 + prio))
            logger.debug(
                "exporter.update_scores sus=%.3f head=%.3f prio=%.3f comb=%.3f",
                sus, head, prio, comb,
            )

    def observe_decision(self, decision: dict) -> None:
        with self._lock:
            action = str(decision.get("action", "unknown"))
            source = str(decision.get("source", "rule"))
            self.decisions_total.labels(action=action, source=source).inc()
            try:
                conf = float(decision.get("confidence", 0.0))
                self.last_decision_confidence.set(conf)
            except (TypeError, ValueError):
                conf = 0.0

            # active_policy_mode: 1 when the LLM influenced this decision.
            self.active_policy_mode.set(1.0 if source in ("hybrid", "llm") else 0.0)

            # Autonomy score = EMA over the active_policy_mode signal.
            sample = 1.0 if source in ("hybrid", "llm") else 0.0
            self._autonomy_ema = (
                self._autonomy_alpha * sample
                + (1.0 - self._autonomy_alpha) * self._autonomy_ema
            )
            self.autonomy_score.set(self._autonomy_ema)

            # last_action_info / last_source_info — winner takes 1, others 0.
            for a in ALLOWED_ACTIONS:
                self.last_action_info.labels(action=a).set(1.0 if a == action else 0.0)
            for s in ("rule", "hybrid", "llm"):
                self.last_source_info.labels(source=s).set(1.0 if s == source else 0.0)

            logger.debug(
                "exporter.observe_decision action=%s source=%s confidence=%.2f",
                action, source, conf,
            )

    def observe_deployment(self, action: str, outcome: str) -> None:
        with self._lock:
            self.deployment_results.labels(action=action, outcome=outcome).inc()
            self.orchestration_actions.labels(action=action).inc()
            logger.debug(
                "exporter.observe_deployment action=%s outcome=%s", action, outcome
            )

    def observe_llm_call(self, duration_s: float, ok: bool) -> None:
        with self._lock:
            duration = max(0.0, float(duration_s))
            self.llm_response_seconds.observe(duration)
            self.llm_calls_total.labels(outcome="ok" if ok else "error").inc()
            self.llm_reasoning_latency_seconds.set(duration)
            logger.debug(
                "exporter.observe_llm_call duration=%.2fs ok=%s", duration, ok
            )

    # ------------------------------------------------------------------
    # Workflow stage / state tracking (live AI pipeline visibility)
    # ------------------------------------------------------------------
    _KNOWN_STAGES = (
        "observe", "forecast", "compare", "rank", "reason", "decide", "orchestrate", "idle"
    )

    def mark_stage(self, stage: str) -> None:
        """Mark `stage` as the currently-active pipeline step (others -> 0)."""
        with self._lock:
            stage = stage if stage in self._KNOWN_STAGES else "idle"
            for s in self._KNOWN_STAGES:
                self.current_workflow_stage.labels(stage=s).set(1.0 if s == stage else 0.0)
            self.workflow_stage_entries_total.labels(stage=stage).inc()
            # The whole platform is considered "running" once we have entered any
            # non-idle stage at least once.
            if stage != "idle":
                for s in ("idle", "running", "degraded"):
                    self.orchestration_state.labels(state=s).set(1.0 if s == "running" else 0.0)
            logger.debug("exporter.mark_stage stage=%s", stage)

    def mark_orchestration_state(self, state: str) -> None:
        with self._lock:
            if state not in ("idle", "running", "degraded"):
                state = "idle"
            for s in ("idle", "running", "degraded"):
                self.orchestration_state.labels(state=s).set(1.0 if s == state else 0.0)

    # ------------------------------------------------------------------
    # Live reasoning (rationale lives in a Prometheus label)
    # ------------------------------------------------------------------
    @staticmethod
    def _truncate(text: str, n: int = 1500) -> str:
        """Trim long rationales while *preserving* newlines.

        The Prometheus exposition format escapes `\\n` so Grafana receives
        real newline characters and the table cell wraps them when
        `cellOptions.wrapText` is true.
        """
        text = (text or "").strip()
        return (text[: n - 3] + "...") if len(text) > n else text

    def update_reasoning(
        self,
        decision: dict,
        ranking_result: dict | None = None,
    ) -> None:
        """Refresh the live reasoning card + rejected-region label set.

        We `.clear()` the gauges first so only one current series exists per
        metric — the rationale changes every iteration and we MUST avoid
        unbounded label-cardinality growth.
        """
        with self._lock:
            self.last_reasoning_info.clear()
            self.rejected_region_info.clear()

            action = str(decision.get("action", "unknown"))
            source = str(decision.get("source", "rule"))
            region = str(
                decision.get("target_region")
                or (ranking_result or {}).get("selected_region")
                or "current"
            )
            rationale = self._truncate(str(decision.get("rationale", "")))
            self.last_reasoning_info.labels(
                action=action, region=region, source=source, rationale=rationale or "(no rationale)"
            ).set(1.0)

            # Up to the top 4 non-selected regions become "rejected".
            ranked = (ranking_result or {}).get("ranked") or []
            for r in ranked[:5]:
                if r.get("rank", 0) == 1:
                    continue
                rid = str(r.get("region_id"))
                rname = str(r.get("short_name") or rid)
                intensity = r.get("current_intensity")
                reason = (
                    "tier-penalty"
                    if (r.get("latency_score", 1.0) < 0.5)
                    else f"carbon={intensity:.0f}gCO2/kWh"
                    if intensity is not None
                    else "lower-score"
                )
                self.rejected_region_info.labels(
                    region=rname,
                    rank=str(r.get("rank")),
                    reason=reason,
                ).set(1.0)

            logger.debug(
                "exporter.update_reasoning action=%s region=%s source=%s rationale=%r",
                action, region, source, rationale[:60],
            )

    def update_forecast_trend(self, current: float, next_2h_avg: float | None) -> None:
        """Compute a -1..+1 trend signal for the selected region's grid.

        Positive = grid getting dirtier in the next 2h
        Negative = grid getting cleaner
        Normalised by 100 gCO2/kWh so a half-band swing maxes the meter.
        """
        with self._lock:
            if next_2h_avg is None or current <= 0:
                self.forecast_trend.set(0.0)
                return
            delta = (float(next_2h_avg) - float(current)) / 100.0
            self.forecast_trend.set(max(-1.0, min(1.0, delta)))

    def update_regions(self, ranking_result: dict) -> None:
        """Update per-region metric series from a `RankingResult.to_dict()` blob."""
        with self._lock:
            selected_id = ranking_result.get("selected_region_id")
            selected_name = ranking_result.get("selected_region")
            ranked = ranking_result.get("ranked", [])

            for r in ranked:
                rid = str(r.get("region_id"))
                rname = str(r.get("short_name") or r.get("display_name") or rid)
                intensity = r.get("current_intensity")
                if intensity is not None:
                    self.region_carbon_intensity.labels(region_id=rid, region=rname).set(float(intensity))
                next_2h = r.get("next_2h_avg")
                if next_2h is not None:
                    self.region_next_2h_avg.labels(region_id=rid, region=rname).set(float(next_2h))
                cs = r.get("carbon_score")
                if cs is not None:
                    self.region_sustainability_score.labels(region_id=rid, region=rname).set(float(cs))
                score = r.get("score")
                if score is not None:
                    self.region_score.labels(region_id=rid, region=rname).set(float(score))
                rank = r.get("rank")
                if rank is not None:
                    self.region_rank.labels(region_id=rid, region=rname).set(float(rank))
                # selected-region indicator
                is_sel = 1.0 if r.get("region_id") == selected_id else 0.0
                self.selected_region_info.labels(region_id=rid, region=rname).set(is_sel)

            # Aggregate gauges
            if ranked:
                top = ranked[0]
                self.best_region_score.set(float(top.get("score", 0.0)))
            reduction = ranking_result.get("estimated_reduction_pct")
            if reduction is not None:
                self.estimated_carbon_reduction.set(float(reduction))

            # Migration tracking — fire ONLY when the selected region changes.
            if selected_name and selected_name != self._last_selected_region:
                prev = self._last_selected_region or "<initial>"
                self.regional_migrations_total.labels(
                    from_region=prev, to_region=selected_name
                ).inc()
                logger.debug(
                    "exporter.migration recorded prev=%s next=%s", prev, selected_name
                )
                self._last_selected_region = selected_name

            # Snapshot source indicator
            src = ranking_result.get("snapshot_source", "fallback")
            for s in ("live", "cache", "cache-stale", "fallback"):
                self.regional_snapshot_source.labels(source=s).set(1.0 if s == src else 0.0)

            logger.debug(
                "exporter.update_regions selected=%s reduction_pct=%s ranked=%d source=%s",
                selected_name, reduction, len(ranked), src,
            )

    def observe_carbon_savings(
        self,
        action: str,
        ranking_result: dict,
        workload: dict,
    ) -> None:
        """Convert the per-iteration intensity delta into absolute carbon
        avoidance using the published per-deployment kWh assumption.

        Increments:
            carbon_avoided_grams_total              if selected < home
            dirty_carbon_grams_total                "what we WOULD have emitted at home"
            green_deployments_total                 selected intensity < CARBON_LOW
            dirty_deployments_avoided_total         action == migrate AND home > CARBON_HIGH
        """
        from agent.scheduler.decision_engine import CARBON_HIGH, CARBON_LOW

        with self._lock:
            ranked = ranking_result.get("ranked") or []
            if not ranked:
                return

            home_id = ranking_result.get("home_region_id")
            sel = ranked[0]
            sel_intensity = float(sel.get("current_intensity") or 0.0)
            home = next(
                (r for r in ranked if r.get("region_id") == home_id),
                None,
            )
            home_intensity = float(
                (home or {}).get("current_intensity") or sel_intensity
            )

            # Per-workload energy: cpu cores * runtime hours * 100W (0.1 kW).
            est_cpu = float(workload.get("est_cpu") or 0.2)
            runtime_min = float(workload.get("est_runtime_minutes") or 10.0)
            kwh = max(0.001, est_cpu * (runtime_min / 60.0) * 0.1)

            delta = home_intensity - sel_intensity  # positive = savings
            if delta > 0:
                self.carbon_avoided_grams_total.inc(delta * kwh)
            # Dirty baseline counter — what home would have emitted regardless.
            if home_intensity > 0:
                self.dirty_carbon_grams_total.inc(home_intensity * kwh)

            if action == "deploy" and sel_intensity < CARBON_LOW:
                self.green_deployments_total.inc()
            if action == "migrate" and home_intensity > CARBON_HIGH:
                self.dirty_deployments_avoided_total.inc()

            logger.debug(
                "exporter.observe_carbon_savings action=%s delta=%.1f kwh=%.4f green<%.0f dirty>%.0f",
                action, delta, kwh, CARBON_LOW, CARBON_HIGH,
            )

    def observe_region_avoidance(self, ranking_result: dict) -> None:
        """For every ranked-but-not-selected region, tick the avoidance counter.
        Over time this surfaces regions the agent consistently rejects.
        """
        with self._lock:
            for r in (ranking_result.get("ranked") or []):
                if r.get("rank") == 1:
                    continue
                name = str(r.get("short_name") or r.get("display_name") or r.get("region_id"))
                self.region_avoidance_total.labels(region=name).inc()

    def update_forecast_volatility(self, regional_snapshot: dict) -> None:
        """Per-region 24h forecast volatility (max - min) plus an aggregate
        stability score in [0, 1]: 1 = every region's forecast is flat,
        0 = wildly varying grid across the next 24h.
        """
        with self._lock:
            volatilities: list[float] = []
            for r in regional_snapshot.get("regions", []):
                mx = r.get("next_24h_max")
                mn = r.get("next_24h_min")
                if mx is None or mn is None:
                    continue
                vol = max(0.0, float(mx) - float(mn))
                name = str(r.get("short_name") or r.get("display_name") or r.get("region_id"))
                self.forecast_volatility.labels(region=name).set(vol)
                volatilities.append(vol)
            if volatilities:
                avg_vol = sum(volatilities) / len(volatilities)
                # Normalise: 200 gCO2/kWh of swing = chaotic (0), 0 = perfect.
                stability = max(0.0, min(1.0, 1.0 - avg_vol / 200.0))
                self.forecast_stability_score.set(stability)
                logger.debug(
                    "exporter.update_forecast_volatility avg_vol=%.1f stability=%.3f regions=%d",
                    avg_vol, stability, len(volatilities),
                )

    def observe_regional_decision(self, region_name: str, action: str) -> None:
        with self._lock:
            self.regional_decisions_total.labels(region=region_name, action=action).inc()
            logger.debug(
                "exporter.observe_regional_decision region=%s action=%s",
                region_name, action,
            )

    def heartbeat(self, ok: bool) -> None:
        with self._lock:
            if ok:
                self.agent_loop_iterations.inc()
                self.last_iteration_timestamp.set(time.time())
            else:
                self.agent_loop_errors.inc()
            logger.debug("exporter.heartbeat ok=%s", ok)

    def tick_forecast_age(self) -> None:
        if self._last_forecast_at is None:
            return
        self.forecast_age_seconds.set(time.time() - self._last_forecast_at)

    # ------------------------------------------------------------------
    # Output
    # ------------------------------------------------------------------
    def render(self) -> tuple[bytes, str]:
        self.tick_forecast_age()
        return generate_latest(self.registry), CONTENT_TYPE_LATEST


# ---------------------------------------------------------------------------
# Singleton — anywhere in the codebase that needs to touch metrics imports
# `get_exporter()` so all modules write into the same registry.
# CRITICAL: same Python process = same singleton; different processes do NOT
# share state. See module docstring.
# ---------------------------------------------------------------------------
_SINGLETON: SustainabilityExporter | None = None


def get_exporter() -> SustainabilityExporter:
    global _SINGLETON
    if _SINGLETON is None:
        _SINGLETON = SustainabilityExporter()
        logger.info("created SustainabilityExporter singleton (pid=%d)", _pid())
    return _SINGLETON


def _pid() -> int:
    import os

    return os.getpid()


def start_standalone_server(port: int = 9095) -> None:
    """For quick local debugging — `python -m agent.exporter.sustainability_exporter`."""
    exp = get_exporter()
    start_http_server(port, registry=exp.registry)
    print(f"sustainability exporter listening on :{port}/metrics")


if __name__ == "__main__":
    start_standalone_server()
    while True:
        time.sleep(60)
