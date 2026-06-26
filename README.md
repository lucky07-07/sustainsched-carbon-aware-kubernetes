# SustainSched — Carbon-Aware Kubernetes Orchestration

> An autonomous AI agent for carbon-aware Kubernetes orchestration with multi-region telemetry.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.3.1-EE4C2C?logo=pytorch&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.1.1-189FDD)
![LangGraph](https://img.shields.io/badge/LangGraph-0.2.34-1C3C3C)
![Ollama](https://img.shields.io/badge/Ollama-Llama%203.2%203B-000000?logo=ollama&logoColor=white)
![Kubernetes](https://img.shields.io/badge/Kubernetes-Minikube-326CE5?logo=kubernetes&logoColor=white)
![Prometheus](https://img.shields.io/badge/Prometheus-monitoring-E6522C?logo=prometheus&logoColor=white)
![Grafana](https://img.shields.io/badge/Grafana-dashboards-F46800?logo=grafana&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115.0-009688?logo=fastapi&logoColor=white)

---

## Project Overview

Most Kubernetes schedulers optimize for CPU and memory pressure and treat every
second of compute as carbon-equivalent. In reality, electricity grids vary by hour
and by region — the same job can emit several times less CO₂ when it runs at a
cleaner time or in a cleaner region.

**SustainSched** is a lightweight autonomous AI agent that schedules Kubernetes
workloads with explicit awareness of regional grid carbon intensity. It combines:

- an **offline forecasting model** (XGBoost, selected against LSTM and GRU) trained
  on historical UK grid data,
- **live multi-region carbon data** from the UK National Grid ESO Carbon Intensity API,
- a **local Llama 3.2 3B** model served through Ollama for explainable reasoning, and
- a single-agent **LangGraph** workflow that observes the cluster, ranks fourteen UK
  distribution regions, reconciles rule-based scores with the LLM rationale, and emits
  transparent scheduling decisions.

Decisions are persisted to SQLite (mirrored to JSONL) and exposed through Prometheus,
so a unified Grafana command-center renders live reasoning, sustainability impact,
and pipeline-stage telemetry. The whole system is designed to run on a laptop-class
machine (RTX 2060, 6 GB VRAM).

The project is organized in four phases:

| Phase | Theme | What it delivers |
|-------|-------|------------------|
| **1** | Infrastructure foundation | Carbon Intensity API fetchers → CSV, Minikube cluster (`sustaincloud` namespace) with a Flask demo workload, Prometheus + Grafana monitoring |
| **2** | Forecasting intelligence | LSTM / GRU / XGBoost forecasters; winner persisted to `best_model.json` |
| **3** | Agentic scheduling | LangGraph pipeline (forecast → metrics → k8s → rank → reason → decide) with Ollama / Llama 3.2 |
| **4** | Integrated runtime | Continuous agent loop, FastAPI REST API, Prometheus exporter, deployment orchestrator, simulation suite, unified dashboards |

---

## Dashboards

The agent's live state is rendered in a unified Grafana command center backed by the
`sustaincloud_*` Prometheus series.

**Autonomous AI Orchestration Command Center** — live decision, selected region,
autonomy and sustainability scores, decision confidence, and the AI-vs-rule decision mix.

![Command center](assets/screenshots/01-command-center.png)

**Live AI Reasoning** — the explainable rationale (XGBoost forecast + Llama 3.2) behind
each decision, alongside the regions the agent rejected and why.

![AI reasoning](assets/screenshots/02-ai-reasoning.png)

**Regional Intelligence** — current carbon intensity per UK region and the sustainability
leaderboard used to pick the deployment target.

![Regional heatmap](assets/screenshots/03-regional-heatmap.png)

**Sustainability Impact** — cumulative CO₂ avoided, green deployments, combined
optimization score, and the action distribution.

![Sustainability impact](assets/screenshots/04-sustainability-impact.png)

---

## System Architecture

```
   UK Carbon Intensity API ──► scripts/fetch_*.py ──► data/raw/*.csv
   (National Grid ESO)                                      │
                                                            ▼
                                              models/  (LSTM · GRU · XGBoost)
                                                            │
                                                 best_model.json + scalers
                                                            │
   ┌────────────────────────────────────────────────────────────────────┐
   │ agent/main.py  — continuous runtime (signal-handled loop)           │
   │   forecast → observe regions → compare (Prometheus + K8s) →         │
   │   rank 14 regions → reason (Ollama) → decide → orchestrate          │
   └─────────────────┬──────────────────────────────────────────────────┘
                     │
       ┌─────────────┼───────────────────┬────────────────────┐
       ▼             ▼                   ▼                    ▼
   SQLite +      Prometheus          Kubernetes           FastAPI
   decisions.jsonl  exporter          (annotate /          REST API
   (audit trail)  (sustaincloud_*)    scale / patch)       (:8088)
                     │
                     ▼
                 Prometheus (:9090) ──► Grafana (:3000) — 3 dashboards
```

The LangGraph workflow (`agent/workflows/scheduler_graph.py`) backs the same stages
the runtime drives. Allowed scheduling actions are **`deploy`**, **`delay`**,
**`migrate`**, and **`rebalance`**; each decision records a `source` of `rule`,
`hybrid`, or `llm` depending on whether the LLM path contributed.

---

## Features

- **Carbon-aware scheduling** across fourteen UK distribution regions, trading off
  grid carbon-cleanness against a hand-curated latency tier (`agent/regions.py`).
- **Three forecasters, one winner** — LSTM, GRU, and XGBoost are trained and compared;
  the best by the chosen metric is persisted for the agent to consume.
- **Explainable LLM reasoning** — a local Llama 3.2 3B model produces a structured
  rationale that is reconciled with deterministic rule scores; illegal LLM actions
  fall back to the rule.
- **Persistent agent memory** — every decision, forecast, and reasoning step is written
  to SQLite with a JSONL mirror for a tamper-evident audit trail.
- **Full observability** — a Prometheus exporter publishes `sustaincloud_*` series and
  three auto-provisioned Grafana dashboards (Phase 1, Agent Decisions, Phase 4 Overview).
- **REST API** — FastAPI surface for forecasts, decisions, region rankings, insights,
  on-demand ticks, and demo bursts.
- **Simulation suite** — synthetic workload, cluster-load, carbon-fluctuation, and
  migration simulators drive the same pipeline offline.
- **One-command bring-up** on Windows via `scripts/start_all.ps1` and a `validate_phase4`
  smoke test for all subsystems.

---

## Tech Stack

| Layer | Technologies |
|-------|--------------|
| Language | Python 3.11+ |
| Forecasting / ML | PyTorch 2.3.1 (LSTM, GRU), XGBoost 2.1.1, scikit-learn 1.5.0, joblib 1.4.2 |
| Agent / LLM | LangGraph 0.2.34, langchain-core 0.3.10, Ollama (Llama 3.2 3B) |
| API / runtime | FastAPI 0.115.0, Uvicorn 0.30.6, Pydantic 2.9.2 |
| Workload / data | Flask 3.0.3, pandas 2.2.2, numpy 1.26.4, requests 2.32.3 |
| Orchestration | Kubernetes (Minikube), `kubernetes` Python client 31.0.0, Docker, kube-state-metrics |
| Observability | Prometheus, Grafana, prometheus-client 0.20.0 |
| Memory | SQLite + JSONL |
| Notebooks / viz | Jupyter, matplotlib 3.9.0, seaborn 0.13.2 |
| Data source | UK National Grid ESO Carbon Intensity API |

---

## Repository Structure

```
.
├── agent/                          # Agentic scheduling + integrated runtime
│   ├── main.py                     # continuous runtime loop (Phase 4)
│   ├── run.py                      # one-shot CLI
│   ├── regions.py                  # UK Carbon Intensity API region catalogue (17 regions)
│   ├── api/server.py               # FastAPI application
│   ├── workflows/scheduler_graph.py# LangGraph nodes + compile
│   ├── tools/                      # forecast, prometheus, k8s, ollama, regional carbon
│   ├── scheduler/                  # decision engine, region ranker, rationale
│   ├── reasoning/llm_reasoner.py   # prompt → structured JSON
│   ├── memory/store.py             # SQLite + decisions.jsonl
│   ├── exporter/                   # sustaincloud_* Prometheus exporter
│   ├── deployment/orchestrator.py  # decisions → Kubernetes patches
│   ├── validation/healthcheck.py   # subsystem health checks
│   ├── prompts/                    # system.txt + decision_prompt.txt
│   └── logs/                       # SQLite + JSONL (runtime)
├── models/                         # Forecasting layer
│   ├── train.py                    # CLI orchestrator; writes best_model.json
│   ├── lstm_model.py / gru_model.py / xgboost_model.py
│   ├── preprocessing.py / evaluation.py / utils.py
│   ├── artifacts/                  # best_model.json + scalers (*.joblib)
│   └── plots/                      # training curves, predictions, comparison
├── app/workload.py                 # Flask + Prometheus demo workload
├── scripts/                        # API fetchers, validation, start/stop helpers
├── simulation/                     # workload / cluster / carbon / migration simulators
├── notebooks/                      # 01 exploration → 04 model comparison
├── kubernetes/                     # namespace, workload deploy/service, kube-state-metrics
├── monitoring/                     # prometheus.yml + grafana provisioning & dashboards
├── data/                           # raw/ + processed/ (CSV from the Carbon Intensity API)
├── paper/                          # SustainSched_IEEE.docx + build_paper.py
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## Data Sources

All grid data comes from the **UK National Grid ESO Carbon Intensity API**
(`https://api.carbonintensity.org.uk/`), fetched by the scripts in `scripts/`:

| Script | Output | Contents |
|--------|--------|----------|
| `scripts.fetch_realtime` | `data/raw/realtime_carbon.csv` | One national snapshot per run |
| `scripts.fetch_historical --days N` | `data/raw/historical_carbon.csv` | Half-hourly national history (~48 rows/day) |
| `scripts.fetch_regional` | `data/raw/regional_carbon.csv` | One row per DNO region per run |

The region catalogue (`agent/regions.py`) maps the 17 API regions, of which the 14
distribution regions are schedulable (the England / Scotland / Wales rollups are
excluded to avoid double-counting). Sample CSVs (`data/raw/sample_*.csv`) are included
so the pipeline can be exercised without first hitting the live API.

---

## Installation

```powershell
# From the project root
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` pins the CPU build of `torch==2.3.1` by default. To use an
RTX 2060 GPU instead:

```powershell
pip uninstall -y torch
pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cu121
```

**Prerequisites**

| Tool | Tested version |
|------|----------------|
| Python | 3.11+ |
| Docker | 24+ (Docker Desktop) |
| Minikube | 1.33+ |
| kubectl | 1.29+ |
| Ollama | with `llama3.2:3b` pulled (~2 GB) |

---

## Running the System

### 1. Fetch carbon data and train the forecasters

```powershell
python -m scripts.fetch_historical --days 30
python -m models.train --epochs 30 --seq-len 24 --selection-metric rmse
```

Training writes `models/artifacts/{lstm.pt, gru.pt, xgboost.joblib}`, the feature /
target scalers, `best_model.json`, and comparison plots under `models/plots/`.

### 2. Bring up infrastructure

```powershell
docker compose up -d                      # Prometheus + Grafana
minikube start --driver=docker
kubectl apply -f kubernetes/
kubectl -n sustaincloud port-forward svc/carbon-workload 8000:8000
kubectl -n sustaincloud port-forward svc/kube-state-metrics 8080:8080
ollama serve                              # in its own shell
```

### 3. Run the agent

```powershell
# One-shot decision
python -m agent.run --priority normal

# Continuous runtime (dry-run by default; --apply to mutate the cluster)
python -m agent.main --interval 30

# REST API
uvicorn agent.api.server:app --host 0.0.0.0 --port 8088
```

On Windows, `pwsh -File scripts/start_all.ps1` brings the whole stack up in labeled
terminals, and `python -m scripts.validate_phase4` runs a 7-subsystem smoke test.

### 4. Simulation (offline)

```powershell
python -m simulation.run_all --steps 50            # rule-only
python -m simulation.run_all --steps 30 --use-llm  # include Ollama
```

---

## Forecasting Models & Results

Three forecasters are trained on the historical half-hourly series and evaluated on a
held-out test set. The winner (selected by RMSE) is persisted to
`models/artifacts/best_model.json` for the agent to load. Snapshot from
`best_model.json` (generated 2026-05-15):

| Model | MAE | RMSE | MAPE | R² |
|-------|-----|------|------|-----|
| LSTM | 10.04 | 12.31 | 11.54% | 0.854 |
| GRU | 8.35 | 10.69 | 9.34% | 0.890 |
| **XGBoost** ✅ | **7.16** | **9.29** | **9.03%** | **0.917** |

- **Selection metric:** RMSE · **Sequence length:** 24 · **Features:** 23 (temporal
  sin/cos, lag, and rolling-window features).
- **Selected best model:** XGBoost.

Comparison and diagnostic plots are saved to `models/plots/` (`model_comparison.png`,
per-model prediction and training-curve plots, and `xgboost_feature_importance.png`).

---

## REST API

Base URL: `http://localhost:8088`

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Per-subsystem health + last memory counts |
| GET | `/forecast` | Next-step carbon forecast (intensity, band, model name) |
| GET | `/sustainability` | Consolidated forecast + metrics + scores snapshot |
| GET | `/metrics` | Prometheus text exposition (`sustaincloud_*`) |
| GET | `/deployments` | Live K8s health + recent decisions |
| POST | `/decision` | Run one decision (`workload`, `use_llm`, `apply`) |
| POST | `/simulation` | Run an N-step simulation; per-action counts |
| POST | `/agent/burst` | Fire a visible spike of agent activity for demos / load tests |
| POST | `/agent/tick` | Force one synchronous runtime iteration |
| GET | `/agent/status` | Background runtime thread + last memory rows |
| GET | `/agent/insights` | Aggregate recent decision history (action / source / region mix) |
| GET | `/agent/reasoning` | Most recent reasoning + decision history |
| GET | `/regions` | Current carbon intensity + 24 h forecast for all UK regions |
| GET | `/regions/ranking` | Rank regions for a given priority + latency profile |
| GET | `/regions/{region_id}` | Detail for a single region |

---

## Grafana Dashboards

Three dashboards are auto-provisioned under **Sustainable Cloud**:

- **Phase 1** — carbon intensity, workload pods, cluster nodes, request rate, latency, CPU/memory.
- **Agent Decisions (Phase 3)** — forecasted intensity, cluster utilization, pods, request rate.
- **Phase 4 Overview** — predicted intensity, sustainability / headroom / priority / combined
  scores, decisions by action and source, deployment outcomes, loop iterations and error rate.

---

## License

No license file is currently included in this repository; all rights are reserved by
the author by default. This is an academic project (M.Tech, Cloud Computing).
