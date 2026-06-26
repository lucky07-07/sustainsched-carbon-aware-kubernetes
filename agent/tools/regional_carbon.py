"""Multi-region carbon intensity fetcher with in-memory caching.

Endpoints used (UK Carbon Intensity API):
    GET /regional                              current intensity, all regions
    GET /regional/intensity/{from}/fw24h       24h forecast, all regions

Both responses are joined into a single `RegionalSnapshot` keyed by region_id.
A simple TTL cache (default 5 min) prevents hammering the public API when
the agent loops at 30s intervals.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Iterable

import requests

from agent.regions import REGIONS, Region, by_id
from agent.utils.logging_setup import get_logger

logger = get_logger("agent.regional_carbon")

API_BASE = "https://api.carbonintensity.org.uk"
DEFAULT_TIMEOUT = 15
CACHE_TTL_S = 300  # 5 minutes


@dataclass
class RegionState:
    region: Region
    current_intensity: float           # gCO2/kWh, "forecast" field for current period
    current_band: str                  # "very low" | "low" | "moderate" | "high" | "very high"
    next_2h_avg: float | None = None   # average of next 4 half-hour forecasts
    next_24h_min: float | None = None  # minimum forecasted intensity over next 24h
    next_24h_max: float | None = None
    fetched_at: str = ""

    def to_dict(self) -> dict:
        return {
            "region_id": self.region.region_id,
            "short_name": self.region.short_name,
            "display_name": self.region.display_name,
            "latency_tier": self.region.latency_tier,
            "current_intensity": self.current_intensity,
            "current_band": self.current_band,
            "next_2h_avg": self.next_2h_avg,
            "next_24h_min": self.next_24h_min,
            "next_24h_max": self.next_24h_max,
            "fetched_at": self.fetched_at,
        }


@dataclass
class RegionalSnapshot:
    regions: dict[int, RegionState] = field(default_factory=dict)
    fetched_at: str = ""
    source: str = "live"  # "live" | "cache" | "fallback"

    def __len__(self) -> int:
        return len(self.regions)

    def to_dict(self) -> dict:
        return {
            "fetched_at": self.fetched_at,
            "source": self.source,
            "regions": [self.regions[k].to_dict() for k in sorted(self.regions)],
        }


# ---------------------------------------------------------------------------
# Low-level HTTP
# ---------------------------------------------------------------------------
def _api_get(path: str) -> dict | None:
    try:
        r = requests.get(f"{API_BASE}{path}", timeout=DEFAULT_TIMEOUT,
                         headers={"Accept": "application/json"})
        r.raise_for_status()
        return r.json()
    except requests.RequestException as exc:
        logger.warning("regional API call %s failed: %s", path, exc)
        return None


def _band_from_intensity(v: float) -> str:
    if v < 100:
        return "very low"
    if v < 200:
        return "low"
    if v < 300:
        return "moderate"
    if v < 400:
        return "high"
    return "very high"


# ---------------------------------------------------------------------------
# RegionalCarbonService — public surface
# ---------------------------------------------------------------------------
class RegionalCarbonService:
    """Cached, fail-soft multi-region carbon snapshot."""

    def __init__(self, ttl_s: int = CACHE_TTL_S):
        self.ttl_s = ttl_s
        self._cached: RegionalSnapshot | None = None
        self._cached_at: float = 0.0

    # ------------------------------------------------------------------
    # Snapshot loaders
    # ------------------------------------------------------------------
    def snapshot(self, force_refresh: bool = False) -> RegionalSnapshot:
        """Return a cached snapshot if still fresh, else hit the API."""
        if not force_refresh and self._cached is not None:
            if time.time() - self._cached_at < self.ttl_s:
                cached = self._cached
                # Mark a copy so callers can tell where the data came from.
                return RegionalSnapshot(
                    regions=cached.regions, fetched_at=cached.fetched_at, source="cache"
                )

        snap = self._fetch_live()
        if snap is not None:
            self._cached = snap
            self._cached_at = time.time()
            return snap

        # Soft fallback — return last known cache (even if stale) or a synthetic one.
        if self._cached is not None:
            stale = RegionalSnapshot(
                regions=self._cached.regions,
                fetched_at=self._cached.fetched_at,
                source="cache-stale",
            )
            logger.warning("returning stale regional snapshot (API unreachable)")
            return stale
        return self._fallback_snapshot()

    def _fallback_snapshot(self) -> RegionalSnapshot:
        """Synthesise a flat 180 gCO2/kWh snapshot so the rest of the pipeline keeps moving."""
        ts = datetime.now(timezone.utc).isoformat()
        snap = RegionalSnapshot(fetched_at=ts, source="fallback")
        for r in REGIONS:
            snap.regions[r.region_id] = RegionState(
                region=r, current_intensity=180.0, current_band="low", fetched_at=ts
            )
        return snap

    # ------------------------------------------------------------------
    # Live fetch — combines /regional with /regional/intensity/{from}/fw24h
    # ------------------------------------------------------------------
    def _fetch_live(self) -> RegionalSnapshot | None:
        ts = datetime.now(timezone.utc).isoformat()
        snap = RegionalSnapshot(fetched_at=ts, source="live")

        # 1) Current intensity for all regions
        current = _api_get("/regional")
        if current is None:
            return None
        try:
            current_slice = current["data"][0]["regions"]
        except (KeyError, IndexError, TypeError):
            logger.warning("unexpected /regional payload shape")
            return None

        for r in current_slice:
            try:
                region_id = int(r["regionid"])
            except (KeyError, ValueError, TypeError):
                continue
            region = by_id(region_id)
            if region is None:
                continue
            intensity = r.get("intensity", {})
            forecast_val = intensity.get("forecast")
            try:
                fval = float(forecast_val) if forecast_val is not None else 180.0
            except (TypeError, ValueError):
                fval = 180.0
            band = intensity.get("index") or _band_from_intensity(fval)
            snap.regions[region_id] = RegionState(
                region=region,
                current_intensity=fval,
                current_band=band,
                fetched_at=ts,
            )

        # 2) 24-hour forecast per region (one call covers all regions)
        # Use the 'from' time aligned to the current half-hour.
        now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
        from_iso = now.strftime("%Y-%m-%dT%H:%MZ")
        forecast_24h = _api_get(f"/regional/intensity/{from_iso}/fw24h")
        if forecast_24h is None:
            # Current data is still useful — return what we have.
            return snap
        try:
            half_hours = forecast_24h["data"]
        except (KeyError, TypeError):
            return snap

        # Aggregate per region.
        per_region_values: dict[int, list[float]] = {}
        next_2h: dict[int, list[float]] = {}
        for i, period in enumerate(half_hours[:48]):
            for r in period.get("regions", []):
                try:
                    region_id = int(r["regionid"])
                except (KeyError, ValueError, TypeError):
                    continue
                try:
                    val = float(r.get("intensity", {}).get("forecast", 180.0))
                except (TypeError, ValueError):
                    val = 180.0
                per_region_values.setdefault(region_id, []).append(val)
                if i < 4:  # next 2h = 4 half-hour slots
                    next_2h.setdefault(region_id, []).append(val)

        for region_id, values in per_region_values.items():
            if region_id not in snap.regions:
                # Region present in forecast but missing from /regional: still record it.
                region = by_id(region_id)
                if region is None:
                    continue
                snap.regions[region_id] = RegionState(
                    region=region,
                    current_intensity=values[0],
                    current_band=_band_from_intensity(values[0]),
                    fetched_at=ts,
                )
            state = snap.regions[region_id]
            state.next_24h_min = float(min(values))
            state.next_24h_max = float(max(values))
            if region_id in next_2h and next_2h[region_id]:
                state.next_2h_avg = float(sum(next_2h[region_id]) / len(next_2h[region_id]))

        logger.info(
            "regional snapshot: %d region(s) current; %d with 24h forecast",
            len(snap.regions),
            sum(1 for s in snap.regions.values() if s.next_24h_min is not None),
        )
        return snap


# ---------------------------------------------------------------------------
# Convenience CLI
# ---------------------------------------------------------------------------
def main() -> int:
    import json
    svc = RegionalCarbonService()
    snap = svc.snapshot(force_refresh=True)
    print(json.dumps(snap.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
