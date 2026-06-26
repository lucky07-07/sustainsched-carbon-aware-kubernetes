"""Rich multi-line rationale composer.

Takes the same state that already exists at decide-time (decision, ranking,
scores, forecast, metrics, workload) and produces a presentation-ready
rationale block. The text is what the existing pipeline already persists to
SQLite + `decisions.jsonl` and exposes as the `rationale` label on
`sustaincloud_last_reasoning_info` — no new architecture, just a richer
formatter for the same data.

Target format (5 blocks separated by blank lines):

    London forecast rising from 154 -> 220 gCO2/kWh.
    N Wales & Mersey remains stable at 18 gCO2/kWh with low volatility.

    Cluster pressure low (25%) and workload priority normal.
    Migration risk acceptable (estimated +87% reduction).

    Rejected:
      South Wales (unstable trend),
      London (high projected carbon).

    Decision:
      Migrate to N Wales & Mersey.

    Confidence: 0.91 | Source: hybrid
    Models: XGBoost + Llama3.2
"""
from __future__ import annotations

from typing import Any


_ACTION_VERB = {
    "deploy": "Deploy",
    "delay": "Delay",
    "migrate": "Migrate",
    "rebalance": "Rebalance",
}


def _find_region(ranked: list[dict], region_id: int | None) -> dict | None:
    if region_id is None:
        return None
    return next((r for r in ranked if r.get("region_id") == region_id), None)


def _volatility_label(next_24h_min: float | None, next_24h_max: float | None) -> str:
    if next_24h_min is None or next_24h_max is None:
        return "stable"
    band = float(next_24h_max) - float(next_24h_min)
    if band < 50:
        return "low volatility"
    if band < 150:
        return "moderate volatility"
    return "high volatility"


def _rejection_reason(region: dict) -> str:
    """One-phrase reason a region was not selected."""
    cur = region.get("current_intensity")
    nxt = region.get("next_2h_avg")
    lat = region.get("latency_score")
    if cur is not None and nxt is not None and abs(float(nxt) - float(cur)) > 30:
        return "unstable trend"
    if cur is not None and float(cur) > 250:
        return "high projected carbon"
    if lat is not None and float(lat) < 0.5:
        return "high latency cost"
    return "lower combined score"


def compose_rich_rationale(
    *,
    decision: dict,
    ranking_result: dict,
    scores: dict,
    forecast: dict,
    metrics: dict,
    workload: dict,
    llm_note: str | None = None,
) -> str:
    """Build the multi-line rationale string."""
    ranked: list[dict] = ranking_result.get("ranked") or []
    selected_id = ranking_result.get("selected_region_id")
    home_id = ranking_result.get("home_region_id")
    selected_name = (
        ranking_result.get("selected_region")
        or (decision.get("target_region") or "current")
    )

    sel = _find_region(ranked, selected_id)
    home = _find_region(ranked, home_id)

    out: list[str] = []

    # ----- Block 1: forecast trend (home + selected) ----------------
    if home is not None:
        cur_home = float(home.get("current_intensity") or 0.0)
        nxt_home = home.get("next_2h_avg")
        if nxt_home is not None and abs(float(nxt_home) - cur_home) > 5:
            direction = "rising" if float(nxt_home) > cur_home else "falling"
            out.append(
                f"{home['short_name']} forecast {direction} from "
                f"{cur_home:.0f} -> {float(nxt_home):.0f} gCO2/kWh."
            )
        elif cur_home > 0:
            out.append(
                f"{home['short_name']} forecast stable around {cur_home:.0f} gCO2/kWh."
            )

    if sel is not None and sel.get("region_id") != home_id:
        cur_sel = float(sel.get("current_intensity") or 0.0)
        vol = _volatility_label(sel.get("next_24h_min"), sel.get("next_24h_max"))
        out.append(
            f"{sel['short_name']} remains stable at {cur_sel:.0f} gCO2/kWh with {vol}."
        )

    # ----- Block 2: cluster + workload + action risk ----------------
    if out:
        out.append("")
    cpu = float(metrics.get("cpu_utilization") or 0.0)
    mem = float(metrics.get("memory_utilization") or 0.0)
    pressure = max(cpu, mem)
    pressure_label = "low" if pressure < 0.5 else "moderate" if pressure < 0.8 else "high"
    priority = (workload.get("priority") or "normal").lower()
    sus = float(scores.get("sustainability_score") or 0.0)

    out.append(
        f"Cluster pressure {pressure_label} ({pressure * 100:.0f}%) "
        f"and workload priority {priority}."
    )

    action = decision.get("action", "deploy")
    reduction = float(decision.get("estimated_reduction_pct") or 0.0)
    if action == "migrate":
        risk = "acceptable" if reduction >= 20 else "marginal"
        out.append(
            f"Migration risk {risk} (estimated {reduction:+.0f}% reduction)."
        )
    elif action == "delay":
        out.append("Delay justified by predicted carbon trajectory.")
    elif action == "rebalance":
        out.append("Rebalance needed due to cluster saturation.")
    else:  # deploy
        out.append(f"Conditions favorable (sustainability score {sus:.2f}).")

    # ----- Block 3: rejected regions --------------------------------
    rejected = [r for r in ranked if r.get("region_id") != selected_id][:3]
    if rejected:
        out.append("")
        out.append("Rejected:")
        for i, r in enumerate(rejected):
            name = r.get("short_name") or r.get("display_name") or "?"
            reason = _rejection_reason(r)
            sep = "," if i < len(rejected) - 1 else "."
            out.append(f"  {name} ({reason}){sep}")

    # ----- Block 4: decision ----------------------------------------
    out.append("")
    verb = _ACTION_VERB.get(action, action.capitalize())
    out.append("Decision:")
    out.append(f"  {verb} to {selected_name}.")
    if llm_note and llm_note.strip():
        snip = " ".join(llm_note.strip().split())
        if len(snip) > 140:
            snip = snip[:137] + "..."
        out.append(f'  Note: "{snip}"')

    # ----- Block 5: confidence + source + models --------------------
    out.append("")
    conf = float(decision.get("confidence") or 0.0)
    source = str(decision.get("source") or "rule")
    out.append(f"Confidence: {conf:.2f} | Source: {source}")

    forecast_model = (forecast.get("model_name") or "").lower()
    models: list[str] = []
    if forecast_model == "xgboost":
        models.append("XGBoost")
    elif forecast_model in ("lstm", "gru"):
        models.append(forecast_model.upper())
    elif forecast_model:
        models.append(forecast_model)
    if source in ("hybrid", "llm"):
        models.append("Llama3.2")
    if models:
        out.append(f"Models: {' + '.join(models)}")

    return "\n".join(out)
