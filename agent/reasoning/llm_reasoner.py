"""LLM reasoner: formats the prompt, calls Ollama, parses JSON."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from agent.exporter.sustainability_exporter import get_exporter
from agent.tools.ollama_client import OllamaClient, OllamaError
from agent.utils.logging_setup import get_logger

logger = get_logger("agent.reasoner")

PROMPT_DIR = Path(__file__).resolve().parent.parent / "prompts"


def _read(name: str) -> str:
    return (PROMPT_DIR / name).read_text(encoding="utf-8")


SYSTEM_PROMPT = _read("system.txt")
DECISION_PROMPT_TEMPLATE = _read("decision_prompt.txt")


def _hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


class Reasoner:
    def __init__(self, client: OllamaClient | None = None):
        self.client = client or OllamaClient()

    def reason(
        self,
        snapshot: dict,
        rule_recommendation: dict,
        sustainability_score: float,
        workload_priority_score: float,
    ) -> tuple[dict | None, str]:
        """Return (parsed_decision_or_None, raw_response_text).

        We never let an LLM failure crash the graph — the caller will fall back
        to the rule recommendation. The raw text is returned so memory.store
        can keep a full audit trail.
        """
        prompt = DECISION_PROMPT_TEMPLATE.format(
            snapshot=json.dumps(snapshot, indent=2, default=str),
            rule_recommendation=json.dumps(rule_recommendation, default=str),
            sustainability_score=round(sustainability_score, 3),
            workload_priority_score=round(workload_priority_score, 3),
        )
        start = time.perf_counter()
        try:
            decision = self.client.generate_json(prompt, system=SYSTEM_PROMPT)
            elapsed = time.perf_counter() - start
            get_exporter().observe_llm_call(elapsed, ok=True)
            logger.debug("LLM ok in %.2fs", elapsed)
            return decision, json.dumps(decision)
        except OllamaError as exc:
            elapsed = time.perf_counter() - start
            get_exporter().observe_llm_call(elapsed, ok=False)
            logger.warning("LLM call failed in %.2fs: %s", elapsed, exc)
            return None, str(exc)

    def prompt_hash(self, snapshot: dict) -> str:
        return _hash(json.dumps(snapshot, sort_keys=True, default=str))
