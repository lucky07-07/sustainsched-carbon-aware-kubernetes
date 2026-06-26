"""Shared helpers for the UK Carbon Intensity API.

API base: https://api.carbonintensity.org.uk/
Docs:     https://carbon-intensity.github.io/api-definitions/
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import requests

API_BASE = "https://api.carbonintensity.org.uk"
DEFAULT_TIMEOUT = 15  # seconds
MAX_RETRIES = 3
RETRY_BACKOFF = 2.0  # seconds, exponential

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

logger = logging.getLogger("carbon_api")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


class CarbonAPIError(RuntimeError):
    """Raised when the Carbon Intensity API call ultimately fails."""


def api_get(path: str, params: dict[str, Any] | None = None) -> dict:
    """GET a Carbon Intensity API endpoint with retries + exponential backoff."""
    url = f"{API_BASE}{path}"
    last_exc: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            logger.info("GET %s (attempt %d)", url, attempt)
            resp = requests.get(
                url,
                params=params,
                headers={"Accept": "application/json"},
                timeout=DEFAULT_TIMEOUT,
            )
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as exc:
            last_exc = exc
            wait = RETRY_BACKOFF ** attempt
            logger.warning("Request failed (%s). Retrying in %.1fs", exc, wait)
            time.sleep(wait)
    raise CarbonAPIError(f"Failed to fetch {url} after {MAX_RETRIES} attempts: {last_exc}")


def ensure_raw_dir() -> Path:
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    return RAW_DATA_DIR
