"""Validate the rich-rationale composer across four distinct scenarios and
confirm SQLite + JSONL round-trip a multi-line rationale faithfully.

One-shot validation utility — not part of the runtime path.
"""
from __future__ import annotations

import json
import sqlite3
import tempfile
from pathlib import Path

from agent.scheduler.rationale import compose_rich_rationale


def _r(rid, name, cur, nxt2h, mn, mx, lat, carbon, score, rank):
    return {
        "region_id": rid, "short_name": name, "current_intensity": cur,
        "next_2h_avg": nxt2h, "next_24h_min": mn, "next_24h_max": mx,
        "latency_score": lat, "carbon_score": carbon, "score": score, "rank": rank,
    }


SCENARIOS = [
    (
        "A. migrate (London rising 154->220, N.Wales 18 stable, hybrid)",
        dict(
            decision={"action": "migrate", "target_region": "N Wales & Mersey",
                      "target_region_id": 6, "source": "hybrid",
                      "confidence": 0.91, "estimated_reduction_pct": 87.0,
                      "rationale": "placeholder"},
            ranking_result={
                "selected_region_id": 6, "home_region_id": 13,
                "selected_region": "N Wales & Mersey",
                "ranked": [
                    _r(6,  "N Wales & Mersey",   18, 22, 15, 35, 0.8, 0.97, 0.95, 1),
                    _r(13, "London",            154,220,145,270, 1.0, 0.62, 0.60, 2),
                    _r(7,  "South Wales",       110,175,100,220, 0.8, 0.78, 0.70, 3),
                    _r(11, "South West England", 95,100, 80,130, 0.8, 0.86, 0.83, 4),
                ],
            },
            scores={"sustainability_score": 0.97, "cluster_headroom_score": 0.95,
                    "workload_priority_score": 0.55, "combined_score": 0.85},
            forecast={"model_name": "xgboost",
                      "predicted_intensity_gco2_per_kwh": 154,
                      "predicted_band": "low"},
            metrics={"cpu_utilization": 0.25, "memory_utilization": 0.30},
            workload={"id": "wl-1", "priority": "normal", "est_cpu": 0.2,
                      "est_runtime_minutes": 20},
            llm_note=("London projected to exceed 220 gCO2/kWh; clean-energy "
                      "window in N Wales is robust."),
        ),
    ),
    (
        "B. delay (dirty everywhere, low priority, rule-only)",
        dict(
            decision={"action": "delay", "target_region": "London",
                      "target_region_id": 13, "source": "rule",
                      "confidence": 0.75, "estimated_reduction_pct": 0.0},
            ranking_result={
                "selected_region_id": 13, "home_region_id": 13,
                "selected_region": "London",
                "ranked": [
                    _r(13, "London",             320,350,280,380, 1.0, 0.25, 0.41, 1),
                    _r(14, "South East England", 310,340,280,370, 1.0, 0.27, 0.41, 2),
                    _r(12, "South England",      300,330,280,360, 1.0, 0.30, 0.43, 3),
                ],
            },
            scores={"sustainability_score": 0.25, "cluster_headroom_score": 0.80,
                    "workload_priority_score": 0.25, "combined_score": 0.35},
            forecast={"model_name": "xgboost",
                      "predicted_intensity_gco2_per_kwh": 320,
                      "predicted_band": "high"},
            metrics={"cpu_utilization": 0.20, "memory_utilization": 0.15},
            workload={"id": "wl-2", "priority": "low", "est_cpu": 0.1,
                      "est_runtime_minutes": 5},
            llm_note=None,
        ),
    ),
    (
        "C. rebalance (clean grid, saturated cluster, high priority)",
        dict(
            decision={"action": "rebalance", "target_region": "London",
                      "target_region_id": 13, "source": "rule",
                      "confidence": 0.78, "estimated_reduction_pct": 0.0},
            ranking_result={
                "selected_region_id": 13, "home_region_id": 13,
                "selected_region": "London",
                "ranked": [
                    _r(13, "London",             55,52,45,70, 1.0, 0.92, 0.65, 1),
                    _r(14, "South East England", 65,60,50,80, 1.0, 0.90, 0.64, 2),
                ],
            },
            scores={"sustainability_score": 0.92, "cluster_headroom_score": 0.15,
                    "workload_priority_score": 0.95, "combined_score": 0.61},
            forecast={"model_name": "xgboost",
                      "predicted_intensity_gco2_per_kwh": 55,
                      "predicted_band": "very low"},
            metrics={"cpu_utilization": 0.91, "memory_utilization": 0.88},
            workload={"id": "wl-3", "priority": "high", "est_cpu": 0.4,
                      "est_runtime_minutes": 30},
            llm_note=None,
        ),
    ),
    (
        "D. deploy (clean idle cluster, normal priority, hybrid)",
        dict(
            decision={"action": "deploy", "target_region": "North Scotland",
                      "target_region_id": 1, "source": "hybrid",
                      "confidence": 0.88, "estimated_reduction_pct": 35.0},
            ranking_result={
                "selected_region_id": 1, "home_region_id": 13,
                "selected_region": "North Scotland",
                "ranked": [
                    _r(1,  "North Scotland",   40, 42, 35, 55, 0.55, 0.94, 0.93, 1),
                    _r(2,  "South Scotland",   50, 55, 40, 70, 0.55, 0.93, 0.91, 2),
                    _r(13, "London",           62, 65, 55, 85, 1.00, 0.91, 0.90, 3),
                ],
            },
            scores={"sustainability_score": 0.94, "cluster_headroom_score": 0.95,
                    "workload_priority_score": 0.55, "combined_score": 0.84},
            forecast={"model_name": "xgboost",
                      "predicted_intensity_gco2_per_kwh": 40,
                      "predicted_band": "very low"},
            metrics={"cpu_utilization": 0.12, "memory_utilization": 0.18},
            workload={"id": "wl-4", "priority": "normal", "est_cpu": 0.15,
                      "est_runtime_minutes": 10},
            llm_note=("North Scotland combines hydro + wind; carbon stays "
                      "under 50 gCO2/kWh for the next 4 hours."),
        ),
    ),
]


def main() -> int:
    outputs = []
    for label, args in SCENARIOS:
        print("=" * 76)
        print("SCENARIO:", label)
        print("-" * 76)
        text = compose_rich_rationale(**args)
        print(text)
        print()
        outputs.append(text)

    # ---- Diversity check: every rationale must be distinct ---------
    print("=" * 76)
    print("DIVERSITY:")
    distinct = len({t for t in outputs})
    print(f"  distinct rationales / total: {distinct} / {len(outputs)}  "
          f"{'PASS' if distinct == len(outputs) else 'FAIL'}")
    multiline = all(t.count("\n") >= 8 for t in outputs)
    print(f"  every output has >= 8 newlines (multi-line):  "
          f"{'PASS' if multiline else 'FAIL'}")
    has_blocks = all(("Decision:" in t and "Confidence:" in t and "Rejected:" in t
                      and "Models:" in t) for t in outputs)
    print(f"  every output has Decision: + Confidence: + Rejected: + Models: blocks:  "
          f"{'PASS' if has_blocks else 'FAIL'}")
    # Check old terse format is gone
    no_terse = not any(t.strip().startswith("Carbon is clean") for t in outputs)
    print(f"  no one-line carbon-only rationale leaked:  "
          f"{'PASS' if no_terse else 'FAIL'}")

    # ---- Persistence round-trip via SQLite + JSONL -----------------
    print()
    print("=" * 76)
    print("PERSISTENCE round-trip (SQLite + JSONL):")
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "rt.sqlite"
        jsonl = Path(tmp) / "rt.jsonl"

        # SQLite
        con = sqlite3.connect(db)
        con.execute("CREATE TABLE decisions (id INTEGER PRIMARY KEY, rationale TEXT)")
        for i, t in enumerate(outputs, start=1):
            con.execute("INSERT INTO decisions(id, rationale) VALUES (?, ?)", (i, t))
        con.commit()
        rows = [r[0] for r in con.execute("SELECT rationale FROM decisions ORDER BY id")]
        con.close()
        sqlite_ok = all(rows[i] == outputs[i] for i in range(len(outputs)))
        print(f"  SQLite round-trip preserves newlines:  {'PASS' if sqlite_ok else 'FAIL'}")
        print(f"    sample line breaks per row: {[t.count(chr(10)) for t in rows]}")

        # JSONL
        with jsonl.open("w", encoding="utf-8") as f:
            for t in outputs:
                f.write(json.dumps({"rationale": t}) + "\n")
        recovered = [json.loads(line)["rationale"] for line in jsonl.read_text(encoding="utf-8").splitlines()]
        jsonl_ok = recovered == outputs
        print(f"  JSONL round-trip preserves newlines:  {'PASS' if jsonl_ok else 'FAIL'}")

    overall = distinct == len(outputs) and multiline and has_blocks and no_terse and sqlite_ok and jsonl_ok
    print()
    print("OVERALL:", "PASS" if overall else "FAIL")
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
