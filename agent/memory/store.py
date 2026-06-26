"""Lightweight SQLite memory for the agent.

Three tables, no migrations, no ORM:
    decisions       — every action emitted by the scheduler
    forecasts       — every forecast snapshot the agent saw
    reasoning       — raw LLM rationale + token usage (when available)

Also mirrors each decision into `agent/logs/decisions.jsonl` for easy tailing
and Grafana JSON-datasource integration if needed later.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent.utils.config import DECISIONS_JSONL, MEMORY_DB
from agent.utils.logging_setup import get_logger

logger = get_logger("agent.memory")

_SCHEMA = [
    """CREATE TABLE IF NOT EXISTS decisions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts TEXT NOT NULL,
        action TEXT NOT NULL,
        target_cluster TEXT,
        rationale TEXT,
        confidence REAL,
        sustainability_score REAL,
        workload_priority_score REAL,
        predicted_intensity REAL,
        predicted_band TEXT,
        workload_id TEXT,
        source TEXT,
        selected_region TEXT,
        selected_region_id INTEGER,
        estimated_reduction_pct REAL,
        region_rankings_json TEXT
    )""",
    """CREATE TABLE IF NOT EXISTS forecasts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts TEXT NOT NULL,
        model_name TEXT NOT NULL,
        predicted_intensity REAL NOT NULL,
        predicted_band TEXT,
        forecast_for TEXT
    )""",
    """CREATE TABLE IF NOT EXISTS reasoning (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts TEXT NOT NULL,
        prompt_hash TEXT,
        response TEXT NOT NULL,
        model TEXT,
        ok INTEGER
    )""",
    """CREATE TABLE IF NOT EXISTS regional_snapshots (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts TEXT NOT NULL,
        source TEXT,
        selected_region TEXT,
        snapshot_json TEXT NOT NULL
    )""",
]

# Lightweight "ALTER TABLE" migrations for installs that still have the
# pre-multi-region schema. Each statement is best-effort and idempotent.
_MIGRATIONS = [
    "ALTER TABLE decisions ADD COLUMN selected_region TEXT",
    "ALTER TABLE decisions ADD COLUMN selected_region_id INTEGER",
    "ALTER TABLE decisions ADD COLUMN estimated_reduction_pct REAL",
    "ALTER TABLE decisions ADD COLUMN region_rankings_json TEXT",
]


class MemoryStore:
    def __init__(self, db_path: Path | str | None = None):
        self.db_path = Path(db_path) if db_path else MEMORY_DB
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            for stmt in _SCHEMA:
                conn.execute(stmt)
            # Apply best-effort migrations for older databases. SQLite raises
            # OperationalError on a duplicate-column ALTER — swallow that case.
            for stmt in _MIGRATIONS:
                try:
                    conn.execute(stmt)
                except sqlite3.OperationalError as exc:
                    if "duplicate column" not in str(exc).lower():
                        raise
            conn.commit()

    # ------------------------------------------------------------------
    # Writers
    # ------------------------------------------------------------------
    def log_decision(self, decision: dict, context: dict | None = None) -> int:
        ctx = context or {}
        region_rankings = ctx.get("region_rankings")
        row = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "action": decision.get("action", "unknown"),
            "target_cluster": decision.get("target_cluster"),
            "rationale": decision.get("rationale", ""),
            "confidence": float(decision.get("confidence", 0.0)),
            "sustainability_score": float(ctx.get("sustainability_score", 0.0)),
            "workload_priority_score": float(ctx.get("workload_priority_score", 0.0)),
            "predicted_intensity": ctx.get("predicted_intensity"),
            "predicted_band": ctx.get("predicted_band"),
            "workload_id": ctx.get("workload_id"),
            "source": decision.get("source", "agent"),
            "selected_region": ctx.get("selected_region") or decision.get("target_region"),
            "selected_region_id": (
                ctx.get("selected_region_id") or decision.get("target_region_id")
            ),
            "estimated_reduction_pct": (
                ctx.get("estimated_reduction_pct")
                if ctx.get("estimated_reduction_pct") is not None
                else decision.get("estimated_reduction_pct")
            ),
            "region_rankings_json": (
                json.dumps(region_rankings) if region_rankings is not None else None
            ),
        }
        with self._connect() as conn:
            cur = conn.execute(
                """INSERT INTO decisions
                   (ts, action, target_cluster, rationale, confidence,
                    sustainability_score, workload_priority_score,
                    predicted_intensity, predicted_band, workload_id, source,
                    selected_region, selected_region_id, estimated_reduction_pct,
                    region_rankings_json)
                   VALUES (:ts, :action, :target_cluster, :rationale, :confidence,
                           :sustainability_score, :workload_priority_score,
                           :predicted_intensity, :predicted_band, :workload_id, :source,
                           :selected_region, :selected_region_id, :estimated_reduction_pct,
                           :region_rankings_json)""",
                row,
            )
            conn.commit()
            decision_id = cur.lastrowid

        # JSONL mirror — append-only, easy to tail.
        with DECISIONS_JSONL.open("a", encoding="utf-8") as f:
            f.write(json.dumps({**row, "id": decision_id}) + "\n")
        return decision_id

    def log_forecast(self, forecast: dict) -> int:
        row = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "model_name": forecast.get("model_name"),
            "predicted_intensity": float(forecast.get("predicted_intensity_gco2_per_kwh", 0.0)),
            "predicted_band": forecast.get("predicted_band"),
            "forecast_for": forecast.get("forecast_for"),
        }
        with self._connect() as conn:
            cur = conn.execute(
                """INSERT INTO forecasts (ts, model_name, predicted_intensity, predicted_band, forecast_for)
                   VALUES (:ts, :model_name, :predicted_intensity, :predicted_band, :forecast_for)""",
                row,
            )
            conn.commit()
            return cur.lastrowid

    def log_reasoning(self, response: str, model: str, ok: bool, prompt_hash: str | None = None) -> int:
        row = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "prompt_hash": prompt_hash,
            "response": response,
            "model": model,
            "ok": 1 if ok else 0,
        }
        with self._connect() as conn:
            cur = conn.execute(
                """INSERT INTO reasoning (ts, prompt_hash, response, model, ok)
                   VALUES (:ts, :prompt_hash, :response, :model, :ok)""",
                row,
            )
            conn.commit()
            return cur.lastrowid

    # ------------------------------------------------------------------
    # Readers
    # ------------------------------------------------------------------
    def recent_decisions(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM decisions ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    def counts(self) -> dict[str, int]:
        with self._connect() as conn:
            out = {}
            for tbl in ("decisions", "forecasts", "reasoning"):
                out[tbl] = conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
        return out
