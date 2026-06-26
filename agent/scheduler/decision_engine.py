"""Hybrid rule + LLM decision engine.

Strategy:
    1. Compute deterministic scores (sustainability, workload priority,
       cluster headroom). These are explainable and always available, even
       when Ollama is offline.
    2. Use the scores to produce a *rule_recommendation* — a safe default
       action that the LLM is expected to either confirm or refine with a
       short rationale.
    3. The LLM is treated as a *post-hoc validator*: it sees the rule output
       and the snapshot, and may swap the action only inside a constrained
       set. If the LLM is unavailable, we ship the rule recommendation as-is.

This keeps decisions transparent and safe even when running offline.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

from agent.utils.config import (
    CARBON_HIGH,
    CARBON_LOW,
    CARBON_MODERATE,
    CPU_HEADROOM_OK,
    CPU_HEADROOM_TIGHT,
    MEM_HEADROOM_OK,
    MEM_HEADROOM_TIGHT,
)
from agent.utils.logging_setup import get_logger

logger = get_logger("agent.decide")


@dataclass
class Scores:
    sustainability_score: float  # 1.0 = very low carbon, 0.0 = very high
    cluster_headroom_score: float  # 1.0 = idle, 0.0 = saturated
    workload_priority_score: float  # 1.0 = high priority, 0.0 = low
    combined_score: float           # weighted blend used for the rule

    def to_dict(self) -> dict:
        return asdict(self)


def sustainability_score(predicted_intensity: float) -> float:
    """Piecewise *monotonic* score using the UK API bands.

    The piecewise-linear shape keeps the deterministic interpretation
    ("80% means a low-carbon hour") AND avoids saturating between very
    clean grids (Scotland 40 gCO2/kWh) and merely clean grids (SW England
    95 gCO2/kWh) — critical for multi-region ranking.

      v=0       -> 1.00
      v=100     -> 0.85
      v=200     -> 0.55
      v=300     -> 0.30
      v=400     -> 0.10
      v>400     -> 0.05
    """
    v = max(0.0, float(predicted_intensity))
    if v < CARBON_LOW:
        # 0..100 -> 1.00..0.85 (continuous, so cleaner regions still win)
        return 1.0 - (v / CARBON_LOW) * (1.0 - 0.85)
    if v < CARBON_MODERATE:
        return 0.85 - (v - CARBON_LOW) / (CARBON_MODERATE - CARBON_LOW) * (0.85 - 0.55)
    if v < CARBON_HIGH:
        return 0.55 - (v - CARBON_MODERATE) / (CARBON_HIGH - CARBON_MODERATE) * (0.55 - 0.30)
    if v < 400:
        return 0.30 - (v - CARBON_HIGH) / (400 - CARBON_HIGH) * (0.30 - 0.10)
    return 0.05


def cluster_headroom_score(cpu: float, mem: float) -> float:
    """Penalise tight CPU OR memory; reward both being roomy."""
    def axis(u: float, ok: float, tight: float) -> float:
        u = max(0.0, min(1.0, u))
        if u <= ok:
            return 1.0
        if u >= tight:
            return 0.1
        return 1.0 - (u - ok) / (tight - ok) * 0.9

    return min(axis(cpu, CPU_HEADROOM_OK, CPU_HEADROOM_TIGHT),
               axis(mem, MEM_HEADROOM_OK, MEM_HEADROOM_TIGHT))


def workload_priority_score(workload: dict) -> float:
    priority = (workload.get("priority") or "normal").lower()
    return {"low": 0.25, "normal": 0.55, "high": 0.95}.get(priority, 0.55)


def compute_scores(predicted_intensity: float, cpu: float, mem: float, workload: dict) -> Scores:
    sus = sustainability_score(predicted_intensity)
    head = cluster_headroom_score(cpu, mem)
    prio = workload_priority_score(workload)
    # Weighting: priority slightly outranks sustainability and headroom.
    combined = 0.4 * sus + 0.3 * head + 0.3 * prio
    return Scores(
        sustainability_score=sus,
        cluster_headroom_score=head,
        workload_priority_score=prio,
        combined_score=combined,
    )


# ---------------------------------------------------------------------------
# Rule recommendation
# ---------------------------------------------------------------------------
ALLOWED_ACTIONS = ("deploy", "delay", "migrate", "rebalance")


def rule_recommend(
    scores: Scores,
    workload: dict,
    cluster_id: str = "minikube-local",
    region_info: dict | None = None,
) -> dict:
    """Pick an action using only the deterministic scores.

    Optionally consume `region_info` from the region ranker to:
      * Promote a `migrate` recommendation when a much cleaner region exists.
      * Attach `target_region` + `target_region_id` to every recommendation.
    """
    prio = scores.workload_priority_score
    sus = scores.sustainability_score
    head = scores.cluster_headroom_score

    # Defaults — same single-region behaviour as before when no region data.
    selected_region = None
    selected_region_id = None
    reduction = 0.0
    runner_up_id = None
    if region_info:
        selected_region = region_info.get("selected_region")
        selected_region_id = region_info.get("selected_region_id")
        reduction = float(region_info.get("estimated_reduction_pct", 0.0))
        runner_up_id = region_info.get("runner_up_region_id")

    def _wrap(decision: dict) -> dict:
        decision.setdefault("target_region", selected_region or "current")
        decision.setdefault("target_region_id", selected_region_id)
        decision.setdefault("estimated_reduction_pct", round(reduction, 2))
        decision.setdefault("runner_up_region_id", runner_up_id)
        return decision

    # High-priority workloads run now; never delay them on carbon alone.
    if prio >= 0.9:
        if head < 0.4:
            return _wrap({"action": "rebalance", "target_cluster": cluster_id,
                          "rationale": "High-priority workload but cluster is saturated."})
        if sus < 0.3:
            return _wrap({"action": "migrate", "target_cluster": "secondary",
                          "rationale": (
                              f"High priority + dirty grid; migrate"
                              f"{f' to {selected_region}' if selected_region else ''}."
                          )})
        return _wrap({"action": "deploy", "target_cluster": cluster_id,
                      "rationale": "High priority; deploy immediately."})

    # Normal / low priority — sustainability + region delta are decisive.
    # If a substantially cleaner region exists (>= 25% reduction), favour migration.
    if region_info and reduction >= 25.0 and prio < 0.9:
        return _wrap({"action": "migrate", "target_cluster": cluster_id,
                      "rationale": (
                          f"{selected_region} is materially cleaner "
                          f"(~{reduction:.0f}% reduction vs home)."
                      )})

    if sus >= 0.7 and head >= 0.5:
        return _wrap({"action": "deploy", "target_cluster": cluster_id,
                      "rationale": "Carbon is clean and cluster has headroom."})
    if sus < 0.4:
        return _wrap({"action": "delay", "target_cluster": cluster_id,
                      "rationale": "Predicted carbon intensity is high; wait for a cleaner window."})
    if head < 0.4:
        return _wrap({"action": "rebalance", "target_cluster": cluster_id,
                      "rationale": "Cluster headroom is low; rebalance before deploying."})
    return _wrap({"action": "deploy", "target_cluster": cluster_id,
                  "rationale": "Conditions acceptable; deploy."})


# ---------------------------------------------------------------------------
# Hybrid: rule + LLM
# ---------------------------------------------------------------------------
def reconcile(rule_decision: dict, llm_decision: dict | None) -> dict:
    """Take the LLM output only if it is well-formed and uses a legal action.

    Else fall back to the rule. Carry a `source` field so the memory log makes
    the provenance obvious.
    """
    if not llm_decision or not isinstance(llm_decision, dict):
        return {**rule_decision, "source": "rule", "confidence": 0.75}

    action = str(llm_decision.get("action", "")).strip().lower()
    if action not in ALLOWED_ACTIONS:
        logger.warning("LLM proposed illegal action %r — falling back to rule", action)
        return {**rule_decision, "source": "rule", "confidence": 0.7}

    target = llm_decision.get("target_cluster") or rule_decision["target_cluster"]
    rationale = (llm_decision.get("rationale") or rule_decision["rationale"]).strip()
    try:
        confidence = float(llm_decision.get("confidence", 0.8))
    except (TypeError, ValueError):
        confidence = 0.8
    confidence = max(0.0, min(1.0, confidence))

    # Region info: trust the LLM if it picked a region, else carry the rule's.
    target_region = llm_decision.get("target_region") or rule_decision.get("target_region")
    target_region_id = (
        llm_decision.get("target_region_id")
        if llm_decision.get("target_region_id") is not None
        else rule_decision.get("target_region_id")
    )
    reduction = rule_decision.get("estimated_reduction_pct", 0.0)
    if "estimated_reduction_pct" in llm_decision:
        try:
            reduction = float(llm_decision["estimated_reduction_pct"])
        except (TypeError, ValueError):
            pass

    return {
        "action": action,
        "target_cluster": target,
        "target_region": target_region,
        "target_region_id": target_region_id,
        "estimated_reduction_pct": round(float(reduction), 2),
        "runner_up_region_id": rule_decision.get("runner_up_region_id"),
        "rationale": rationale,
        "confidence": confidence,
        "source": "hybrid",
    }
