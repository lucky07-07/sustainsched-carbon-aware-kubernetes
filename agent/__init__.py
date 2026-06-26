"""Phase 3 — Agentic AI Scheduling Layer.

A single-agent LangGraph pipeline that:
  1. fetches a carbon forecast from the Phase 2 best model,
  2. fetches live Kubernetes + Prometheus signals,
  3. scores sustainability and workload priority,
  4. asks Llama 3.2 (via Ollama) for an explainable rationale,
  5. emits a structured scheduling decision and writes it to SQLite memory.

Designed to run locally on an RTX 2060 (or CPU). No external APIs apart from
the local Ollama server and the local Prometheus + Kubernetes endpoints.
"""
