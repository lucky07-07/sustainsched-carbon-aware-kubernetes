"""One-shot dashboard merge: ai_orchestration + regional_orchestration ->
command_center. Intended to run ONCE; safe to re-run because it reads from
both sources OR from a checked-in backup if the sources have already been
removed (in which case nothing to merge — just exits).

This is a build-time utility, not part of the runtime path.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

ROOT = Path("monitoring/grafana/dashboards")
SRC_AI = ROOT / "ai_orchestration.json"
SRC_REG = ROOT / "regional_orchestration.json"
OUT = ROOT / "command_center.json"


def main() -> int:
    if not SRC_AI.exists() or not SRC_REG.exists():
        print(f"merge already applied (sources missing). nothing to do.")
        return 0

    ai = json.load(SRC_AI.open(encoding="utf-8"))
    reg = json.load(SRC_REG.open(encoding="utf-8"))

    ai_by_id = {p["id"]: p for p in ai["panels"] if p["type"] != "row"}
    reg_by_id = {p["id"]: p for p in reg["panels"] if p["type"] != "row"}

    panels: list[dict] = []
    _next = [1]

    def add_panel(src_dict, src_id, x, y, w, h=None, title=None):
        p = copy.deepcopy(src_dict[src_id])
        p["id"] = _next[0]
        _next[0] += 1
        p["gridPos"] = {
            "h": (h if h is not None else p["gridPos"]["h"]),
            "w": w,
            "x": x,
            "y": y,
        }
        if title:
            p["title"] = title
        panels.append(p)
        return p

    def add_row(title, y, collapsed=False):
        p = {
            "type": "row",
            "id": _next[0],
            "title": title,
            "gridPos": {"h": 1, "w": 24, "x": 0, "y": y},
            "collapsed": collapsed,
            "panels": [],
        }
        _next[0] += 1
        panels.append(p)
        return p

    # =====================================================================
    # 1 - Executive AI Overview
    # =====================================================================
    y = 0
    add_row("[1] Executive AI Overview - Selected Region / Decision / Autonomy / Sustainability", y)
    y += 1
    add_panel(reg_by_id, 1, 0, y, 5)        # AI Selected Region
    add_panel(ai_by_id, 30, 5, y, 5)        # Current AI Decision
    add_panel(ai_by_id, 111, 10, y, 4)      # Autonomy Score gauge
    add_panel(ai_by_id, 20, 14, y, 4)       # Sustainability Score gauge
    add_panel(reg_by_id, 2, 18, y, 4, title="Carbon Reduction vs Home Region")
    add_panel(ai_by_id, 46, 22, y, 2)       # Orchestration State
    y += 5

    # =====================================================================
    # 2 - Live AI Cognition
    # =====================================================================
    add_row("[2] Live AI Cognition - Reasoning / Rejected Regions / Confidence / LLM / Decision Mix", y)
    y += 1
    add_panel(ai_by_id, 32, 0, y, 4, h=5)     # Decision Confidence gauge
    add_panel(ai_by_id, 31, 4, y, 4, h=5)     # Decision Source
    add_panel(ai_by_id, 45, 8, y, 4, h=5)     # LLM Reasoning Latency
    add_panel(ai_by_id, 41, 12, y, 4, h=5)    # LLM Success Rate
    add_panel(ai_by_id, 112, 16, y, 8, h=5)   # AI vs Rule Mix donut
    y += 5
    add_panel(ai_by_id, 42, 0, y, 16, h=5)    # Live AI Reasoning table
    add_panel(reg_by_id, 51, 16, y, 8, h=5)   # Regions REJECTED table
    y += 5
    add_panel(ai_by_id, 115, 0, y, 24, h=6)   # Decision Mix Rate timeseries
    y += 6

    # =====================================================================
    # 3 - Regional Intelligence
    # =====================================================================
    add_row("[3] Regional Intelligence - UK Heatmap / Leaderboard / Ranking / Migration Flows", y)
    y += 1
    add_panel(reg_by_id, 10, 0, y, 12, h=10)   # Carbon intensity per region bar gauge
    add_panel(reg_by_id, 11, 12, y, 12, h=10)  # Sustainability leaderboard
    y += 10
    add_panel(reg_by_id, 30, 0, y, 16, h=11)   # Live Region Rank table
    add_panel(reg_by_id, 3, 16, y, 8, h=4)     # Best Region Score
    add_panel(reg_by_id, 42, 16, y + 4, 8, h=7)  # Migration Endpoints
    y += 11
    add_panel(reg_by_id, 111, 0, y, 12, h=9)   # Migration Flow
    add_panel(reg_by_id, 112, 12, y, 12, h=9)  # Most-Avoided Regions
    y += 9

    # =====================================================================
    # 4 - XGBoost Forecasting Intelligence
    # =====================================================================
    add_row("[4] XGBoost Forecasting Intelligence - Trend / Confidence / Stability / Bands", y)
    y += 1
    add_panel(ai_by_id, 10, 0, y, 8, h=6)      # Predicted Carbon Intensity gauge
    add_panel(ai_by_id, 44, 8, y, 4, h=6)      # Forecast Trend
    add_panel(ai_by_id, 13, 12, y, 4, h=6)     # Forecast Confidence
    add_panel(ai_by_id, 12, 16, y, 4, h=3)     # Active Forecast Model
    add_panel(ai_by_id, 14, 16, y + 3, 4, h=3) # Forecast Age
    add_panel(ai_by_id, 11, 20, y, 4, h=6)     # Carbon Reduction vs 230 baseline
    y += 6
    add_panel(ai_by_id, 15, 0, y, 16, h=8)     # Carbon Intensity Trend timeseries
    add_panel(reg_by_id, 114, 16, y, 8, h=8)   # Aggregate Forecast Stability gauge
    y += 8
    add_panel(reg_by_id, 21, 0, y, 8, h=9)     # Next 2h forecast per region
    add_panel(reg_by_id, 113, 8, y, 16, h=9)   # 24h volatility per region
    y += 9

    # =====================================================================
    # 5 - Kubernetes Orchestration
    # =====================================================================
    add_row("[5] Kubernetes Orchestration - Deployments / Migrations / Cluster Pressure", y)
    y += 1
    add_panel(ai_by_id, 60, 0, y, 4, h=4)      # Pods Running
    add_panel(ai_by_id, 61, 4, y, 4, h=4)      # Pods Pending
    add_panel(ai_by_id, 62, 8, y, 4, h=4)      # Workload Replicas Ready
    add_panel(ai_by_id, 63, 12, y, 4, h=4)     # Workload Req Rate
    add_panel(ai_by_id, 51, 16, y, 4, h=4)     # Workload Pressure
    add_panel(ai_by_id, 52, 20, y, 4, h=4)     # Total Migrations
    y += 4
    add_panel(ai_by_id, 53, 0, y, 6, h=4)      # Total Rebalances
    add_panel(ai_by_id, 54, 6, y, 6, h=4)      # Total Delays
    add_panel(reg_by_id, 40, 12, y, 12, h=4)   # Total Region Migrations
    y += 4
    add_panel(ai_by_id, 50, 0, y, 12, h=8)     # Deployment Outcomes
    add_panel(ai_by_id, 64, 12, y, 12, h=8)    # Pod Phases
    y += 8

    # =====================================================================
    # 6 - Sustainability Impact
    # =====================================================================
    add_row("[6] Sustainability Impact - CO2 Avoided / Green Deployments / Score Trends", y)
    y += 1
    add_panel(ai_by_id, 116, 0, y, 6, h=4)     # CO2 Avoided cumulative
    add_panel(ai_by_id, 113, 6, y, 6, h=4)     # Green Deployments
    add_panel(ai_by_id, 114, 12, y, 6, h=4)    # Dirty Deployments Avoided
    add_panel(ai_by_id, 21, 18, y, 6, h=4)     # Cluster Headroom gauge
    y += 4
    add_panel(ai_by_id, 22, 0, y, 8, h=6)      # Workload Priority gauge
    add_panel(ai_by_id, 23, 8, y, 8, h=6)      # Combined Optimization gauge
    add_panel(ai_by_id, 33, 16, y, 8, h=6)     # Action Distribution donut
    y += 6
    add_panel(ai_by_id, 34, 0, y, 24, h=8)     # Decision Rate by Action timeseries
    y += 8

    # =====================================================================
    # 7 - Workflow Pipeline Visualization
    # =====================================================================
    add_row("[7] Workflow Pipeline - observe -> forecast -> compare -> reason -> decide -> orchestrate", y)
    y += 1
    add_panel(ai_by_id, 1, 0, y, 5, h=4)       # Agent Status
    add_panel(ai_by_id, 2, 5, y, 5, h=4)       # Total Iterations
    add_panel(ai_by_id, 3, 10, y, 4, h=4)      # Iterations / min
    add_panel(ai_by_id, 4, 14, y, 5, h=4)      # Active Policy
    add_panel(ai_by_id, 5, 19, y, 5, h=4)      # Loop Errors
    y += 4
    add_panel(ai_by_id, 43, 0, y, 24, h=4)     # Workflow Stage Timeline
    y += 4
    add_panel(ai_by_id, 47, 0, y, 24, h=5)     # Pipeline Stage Throughput
    y += 5

    # =====================================================================
    # 8 - Research / Simulation Layer
    # =====================================================================
    add_row("[8] Research & Simulation - Adaptation Patterns / LLM Latency / Burst Behavior", y)
    y += 1
    add_panel(ai_by_id, 40, 0, y, 8, h=5)      # LLM p95 Latency histogram
    add_panel(reg_by_id, 4, 8, y, 8, h=5)      # Snapshot Source
    add_panel(ai_by_id, 35, 16, y, 8, h=5)     # Decisions by Source bargauge
    y += 5
    add_panel(reg_by_id, 41, 0, y, 12, h=9)    # Region Selection Rate
    add_panel(reg_by_id, 31, 12, y, 12, h=9)   # Regional Decisions Distribution donut
    y += 9

    out = {
        "annotations": {"list": []},
        "editable": True,
        "graphTooltip": 1,
        "schemaVersion": 39,
        "style": "dark",
        "tags": ["sustaincloud", "command-center", "ai", "flagship"],
        "title": "SustainSched - Autonomous AI Orchestration Command Center",
        "uid": "sustaincloud-command-center",
        "timezone": "browser",
        "time": {"from": "now-1h", "to": "now"},
        "refresh": "15s",
        "panels": panels,
    }

    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT}: {len(panels)} panels")

    SRC_AI.unlink()
    SRC_REG.unlink()
    print("removed ai_orchestration.json + regional_orchestration.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
