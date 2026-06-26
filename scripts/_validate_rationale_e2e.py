"""End-to-end: drive AgentRuntime.step() twice with synthetic regional data,
confirm the rich rationale flows to (a) Prometheus exposition, (b) SQLite,
(c) decisions.jsonl, and (d) the dashboard panel still references the right
metric.
"""
from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("PROMETHEUS_TIMEOUT_S", "1")
os.environ.setdefault("OLLAMA_TIMEOUT_S", "2")

from agent.exporter.sustainability_exporter import get_exporter
from agent.main import AgentRuntime
from agent.regions import by_id
from agent.tools.regional_carbon import RegionalCarbonService, RegionalSnapshot, RegionState
from agent.utils.config import DECISIONS_JSONL, MEMORY_DB


def _build_snap(intensities):
    snap = RegionalSnapshot(
        fetched_at=datetime.now(timezone.utc).isoformat(), source="live"
    )
    for rid, v in intensities.items():
        r = by_id(rid)
        if r is None:
            continue
        snap.regions[rid] = RegionState(
            region=r, current_intensity=v, current_band="moderate",
            next_2h_avg=v * 0.85 if v > 100 else v * 1.1,
            next_24h_min=max(10.0, v * 0.6),
            next_24h_max=v * 1.4,
            fetched_at=snap.fetched_at,
        )
    return snap


class FakeService(RegionalCarbonService):
    def __init__(self) -> None:
        super().__init__()
        self.tick = 0

    def snapshot(self, force_refresh: bool = False) -> RegionalSnapshot:
        # 2 sharply different scenarios to force a clearly different rationale
        scenarios = [
            # 1. London 320 dirty rising, N Wales 18 clean stable
            {1: 45, 2: 60, 3: 180, 6: 18, 7: 110, 11: 95, 12: 270,
             13: 320, 14: 290, 10: 250, 9: 200, 8: 210, 4: 170, 5: 165},
            # 2. London 55 clean stable, Scotland dirty
            {1: 400, 2: 380, 13: 55, 14: 60, 12: 80, 10: 90,
             11: 240, 7: 250, 3: 200, 8: 190, 9: 210, 4: 220, 5: 230, 6: 245},
        ]
        snap = _build_snap(scenarios[self.tick % len(scenarios)])
        self.tick += 1
        return snap


def main() -> int:
    rt = AgentRuntime(use_llm=False, dry_run=True)
    rt.regional_service = FakeService()
    exp = get_exporter()

    # Run 2 ticks
    rationales = []
    for i in range(2):
        out = rt.step({
            "id": f"e2e-{i}", "priority": "normal", "latency_sensitivity": "low",
            "est_cpu": 0.2, "est_mem_mb": 128, "est_runtime_minutes": 20,
        })
        rationales.append(out["decision"]["rationale"])

    print("=== rationale from tick 0 (London dirty -> migrate to N Wales/Scotland) ===")
    print(rationales[0])
    print()
    print("=== rationale from tick 1 (Scotland dirty, London clean) ===")
    print(rationales[1])
    print()

    # --- Check 1: distinct multi-line text in each tick ---
    print("--- structural checks ---")
    distinct_ok = rationales[0] != rationales[1]
    multiline_ok = all(r.count("\n") >= 8 for r in rationales)
    blocks_ok = all(
        all(b in r for b in ("Decision:", "Confidence:", "Models:"))
        for r in rationales
    )
    print(f"  [{'PASS' if distinct_ok else 'FAIL'}] tick 0 != tick 1 (rationale changes under different state)")
    print(f"  [{'PASS' if multiline_ok else 'FAIL'}] every rationale has >= 8 newlines")
    print(f"  [{'PASS' if blocks_ok else 'FAIL'}] every rationale has Decision:/Confidence:/Models: blocks")

    # --- Check 2: Prometheus exposition contains the rich text ---
    body, _ = exp.render()
    text = body.decode()
    rationale_line = next(
        (ln for ln in text.splitlines()
         if ln.startswith("sustaincloud_last_reasoning_info{") and not ln.startswith("# ")),
        None,
    )
    print()
    print("--- Prometheus exposition ---")
    print(f"  matched line length: {len(rationale_line) if rationale_line else 'None'} chars")
    # The label value should contain escaped newlines (\\n in the wire format)
    contains_escaped_newlines = bool(rationale_line and "\\n" in rationale_line)
    print(f"  [{'PASS' if contains_escaped_newlines else 'FAIL'}] rationale label contains escaped newlines")
    # Also check it contains key phrases
    has_blocks_in_label = all(
        b in rationale_line for b in ("Decision:", "Confidence:", "Models:")
    ) if rationale_line else False
    print(f"  [{'PASS' if has_blocks_in_label else 'FAIL'}] rationale label contains structural blocks")

    # --- Check 3: SQLite has the rich text in decisions.rationale ---
    con = sqlite3.connect(MEMORY_DB)
    con.row_factory = sqlite3.Row
    row = con.execute(
        "SELECT rationale FROM decisions ORDER BY id DESC LIMIT 1"
    ).fetchone()
    con.close()
    sqlite_text = row["rationale"]
    sqlite_ok = (
        sqlite_text == rationales[-1]
        and sqlite_text.count("\n") >= 8
        and "Decision:" in sqlite_text
    )
    print()
    print("--- SQLite persistence ---")
    print(f"  rationale lines stored: {sqlite_text.count(chr(10))}")
    print(f"  [{'PASS' if sqlite_ok else 'FAIL'}] SQLite preserved the multi-line rich rationale")

    # --- Check 4: JSONL has the rich text ---
    last = None
    for line in DECISIONS_JSONL.read_text(encoding="utf-8").splitlines()[-5:]:
        try:
            obj = json.loads(line)
            if "rationale" in obj:
                last = obj
        except json.JSONDecodeError:
            pass
    jsonl_ok = (
        last is not None
        and last["rationale"].count("\n") >= 8
        and "Decision:" in last["rationale"]
    )
    print()
    print("--- decisions.jsonl persistence ---")
    print(f"  last rationale lines: {last['rationale'].count(chr(10)) if last else 'None'}")
    print(f"  [{'PASS' if jsonl_ok else 'FAIL'}] JSONL preserved the multi-line rich rationale")

    # --- Check 5: dashboard panel correctly references the metric + wrapText ---
    cc = json.loads(
        Path("monitoring/grafana/dashboards/command_center.json").read_text(encoding="utf-8")
    )
    panel = next(
        (p for p in cc["panels"]
         if p.get("title") == "Live AI Reasoning (latest iteration)"),
        None,
    )
    print()
    print("--- Grafana dashboard panel ---")
    if panel is None:
        print("  [FAIL] panel not found")
    else:
        expr_ok = any(
            t.get("expr") == "sustaincloud_last_reasoning_info"
            for t in panel.get("targets", [])
        )
        h_ok = panel["gridPos"]["h"] >= 9
        # find AI Rationale override + verify wrapText
        wrap_ok = False
        for ovr in panel.get("fieldConfig", {}).get("overrides", []):
            if ovr.get("matcher", {}).get("options") == "AI Rationale":
                for prop in ovr["properties"]:
                    if prop["id"] == "custom.cellOptions" and prop["value"].get("wrapText"):
                        wrap_ok = True
        print(f"  [{'PASS' if expr_ok else 'FAIL'}] expr = sustaincloud_last_reasoning_info")
        print(f"  [{'PASS' if h_ok else 'FAIL'}] gridPos.h >= 9 (=={panel['gridPos']['h']})")
        print(f"  [{'PASS' if wrap_ok else 'FAIL'}] AI Rationale column has cellOptions.wrapText=true")

    overall = all([
        distinct_ok, multiline_ok, blocks_ok,
        contains_escaped_newlines, has_blocks_in_label,
        sqlite_ok, jsonl_ok,
        expr_ok if panel else False,
        h_ok if panel else False,
        wrap_ok if panel else False,
    ])
    print()
    print("OVERALL:", "PASS" if overall else "FAIL")
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
