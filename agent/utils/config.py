"""Phase 3 configuration.

All defaults can be overridden via environment variables so the same code
runs both in a local laptop (Minikube + docker-compose) and in a CI sandbox.
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# ---- Forecast artifacts ----------------------------------------------------
# Prefer the Phase 3 location, fall back to the Phase 2 artifacts dir.
_BEST_MODEL_CANDIDATES = (
    PROJECT_ROOT / "models" / "best_model" / "best_model.json",
    PROJECT_ROOT / "models" / "artifacts" / "best_model.json",
)

def best_model_json_path() -> Path:
    for p in _BEST_MODEL_CANDIDATES:
        if p.exists():
            return p
    # Default to Phase 2 location when nothing exists yet — the loader
    # will produce a clear "FileNotFoundError" with both candidates listed.
    return _BEST_MODEL_CANDIDATES[1]


# ---- External services -----------------------------------------------------
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2:3b")
OLLAMA_TIMEOUT_S = int(os.environ.get("OLLAMA_TIMEOUT_S", "60"))

PROMETHEUS_URL = os.environ.get("PROMETHEUS_URL", "http://localhost:9090")
PROMETHEUS_TIMEOUT_S = int(os.environ.get("PROMETHEUS_TIMEOUT_S", "10"))

# kubeconfig — when running outside the cluster (most users), the python
# client picks ~/.kube/config automatically. KUBE_NAMESPACE matches Phase 1.
KUBE_NAMESPACE = os.environ.get("KUBE_NAMESPACE", "sustaincloud")


# ---- Scoring thresholds (tunable, no rebuild required) ---------------------
# Carbon intensity (gCO2/kWh). Aligns with the UK Carbon Intensity API bands.
CARBON_LOW = float(os.environ.get("CARBON_LOW", "100"))
CARBON_MODERATE = float(os.environ.get("CARBON_MODERATE", "200"))
CARBON_HIGH = float(os.environ.get("CARBON_HIGH", "300"))

# Cluster CPU utilization (fraction, 0..1).
CPU_HEADROOM_OK = float(os.environ.get("CPU_HEADROOM_OK", "0.70"))   # below = healthy
CPU_HEADROOM_TIGHT = float(os.environ.get("CPU_HEADROOM_TIGHT", "0.85"))

# Memory utilization (fraction, 0..1).
MEM_HEADROOM_OK = float(os.environ.get("MEM_HEADROOM_OK", "0.75"))
MEM_HEADROOM_TIGHT = float(os.environ.get("MEM_HEADROOM_TIGHT", "0.90"))


# ---- Paths used by memory + logs ------------------------------------------
LOG_DIR = PROJECT_ROOT / "agent" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
MEMORY_DB = LOG_DIR / "agent_memory.sqlite"
DECISIONS_JSONL = LOG_DIR / "decisions.jsonl"
