"""Tiny Ollama wrapper.

We talk to the local Ollama HTTP server directly with `requests` — no
LangChain LLM object, no version-pinning headaches, and the same client
works fine when LangGraph calls us inside a node.

Llama 3.2 3B fits comfortably in 6 GB VRAM (RTX 2060). CPU fallback works
out of the box — Ollama itself decides based on the model and hardware.
"""
from __future__ import annotations

import json
from typing import Any

import requests

from agent.utils.config import OLLAMA_BASE_URL, OLLAMA_MODEL, OLLAMA_TIMEOUT_S
from agent.utils.logging_setup import get_logger

logger = get_logger("agent.ollama")


class OllamaError(RuntimeError):
    """Raised when the local Ollama server is unreachable or errors out."""


class OllamaClient:
    def __init__(
        self,
        base_url: str = OLLAMA_BASE_URL,
        model: str = OLLAMA_MODEL,
        timeout_s: int = OLLAMA_TIMEOUT_S,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------
    def health(self) -> bool:
        """Return True if the local Ollama server is reachable."""
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=5)
            r.raise_for_status()
            return True
        except requests.RequestException as exc:
            logger.warning("Ollama health check failed: %s", exc)
            return False

    def has_model(self, model: str | None = None) -> bool:
        model = model or self.model
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=5)
            r.raise_for_status()
            tags = [t.get("name", "") for t in r.json().get("models", [])]
            return any(t == model or t.startswith(f"{model}:") for t in tags)
        except requests.RequestException:
            return False

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------
    def generate(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.2,
        num_predict: int = 256,
    ) -> str:
        """Single-turn completion. Deterministic-ish defaults for scheduling."""
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": num_predict,
                "top_p": 0.9,
            },
        }
        if system:
            payload["system"] = system

        try:
            r = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=self.timeout_s,
            )
            r.raise_for_status()
            data = r.json()
            return (data.get("response") or "").strip()
        except requests.RequestException as exc:
            raise OllamaError(f"generate failed: {exc}") from exc

    def generate_json(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.1,
    ) -> dict:
        """Force JSON output. Falls back to best-effort parse on the raw text."""
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {"temperature": temperature, "top_p": 0.9},
        }
        if system:
            payload["system"] = system
        try:
            r = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=self.timeout_s,
            )
            r.raise_for_status()
            raw = (r.json().get("response") or "").strip()
        except requests.RequestException as exc:
            raise OllamaError(f"generate_json failed: {exc}") from exc

        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            logger.warning("Ollama returned non-JSON despite format=json: %s", raw[:200])
            raise OllamaError(f"could not parse JSON response: {exc}") from exc
