"""Rank UK regions for a given workload using carbon + latency + cluster state.

Per-region score in [0, 1], higher is better, computed as a weighted blend:

    region_score = 0.55 * carbon_score
                 + 0.25 * trend_score
                 + 0.15 * latency_score
                 + 0.05 * (1 - cluster_pressure)

Where:
    carbon_score  = sustainability_score(intensity, current)
    trend_score   = sustainability_score(next_2h_avg)   — stable / improving
    latency_score = 1 - latency_penalty
                    latency_penalty depends on workload latency-sensitivity:
                      high sensitivity -> tier-0 strongly preferred
                      normal           -> tier mildly preferred
                      low (batch)      -> all tiers equal

The ranker also returns an *estimated carbon reduction* for the recommended
region versus the workload's "home" region (the cluster's nominal region,
default London / id=13). Reduction is bounded to [-1.0, 1.0].
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Iterable

from agent.regions import REGIONS, Region, by_id, schedulable
from agent.scheduler.decision_engine import sustainability_score
from agent.tools.regional_carbon import RegionalSnapshot, RegionState
from agent.utils.logging_setup import get_logger

logger = get_logger("agent.region_ranker")

# Home region — where the cluster physically sits. Used as the *baseline*
# against which carbon-reduction estimates are computed. Override with
# `HOME_REGION_ID=NN` env var (e.g. 1 for North Scotland, 13 for London).
HOME_REGION_ID = int(os.environ.get("HOME_REGION_ID", "13"))


@dataclass
class RankedRegion:
    region: Region
    score: float
    carbon_score: float
    trend_score: float
    latency_score: float
    rank: int = 0
    state: RegionState | None = None

    def to_dict(self) -> dict:
        return {
            "region_id": self.region.region_id,
            "short_name": self.region.short_name,
            "display_name": self.region.display_name,
            "score": round(self.score, 4),
            "carbon_score": round(self.carbon_score, 4),
            "trend_score": round(self.trend_score, 4),
            "latency_score": round(self.latency_score, 4),
            "current_intensity": (self.state.current_intensity if self.state else None),
            "current_band": (self.state.current_band if self.state else None),
            "next_2h_avg": (self.state.next_2h_avg if self.state else None),
            "next_24h_min": (self.state.next_24h_min if self.state else None),
            "next_24h_max": (self.state.next_24h_max if self.state else None),
            "rank": self.rank,
        }


@dataclass
class RankingResult:
    ranked: list[RankedRegion]
    selected_region_id: int
    runner_up_region_id: int | None
    estimated_reduction_pct: float
    home_region_id: int
    snapshot_source: str

    def selected(self) -> RankedRegion:
        for r in self.ranked:
            if r.region.region_id == self.selected_region_id:
                return r
        return self.ranked[0]

    def to_dict(self) -> dict:
        return {
            "selected_region_id": self.selected_region_id,
            "selected_region": self.selected().region.short_name,
            "runner_up_region_id": self.runner_up_region_id,
            "estimated_reduction_pct": round(self.estimated_reduction_pct, 2),
            "home_region_id": self.home_region_id,
            "snapshot_source": self.snapshot_source,
            "ranked": [r.to_dict() for r in self.ranked],
        }


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------
def _latency_score(workload: dict, region: Region) -> float:
    """1.0 = perfect locality, 0.0 = unacceptable.

    workload['latency_sensitivity'] in {"low", "normal", "high"}.
    """
    sens = (workload.get("latency_sensitivity") or "normal").lower()
    tier = max(0, min(2, int(region.latency_tier)))
    if sens == "high":
        # Big penalty for non-local regions.
        return [1.0, 0.55, 0.15][tier]
    if sens == "low":
        # Batch / analytics — locality almost doesn't matter.
        return [1.0, 0.95, 0.9][tier]
    # normal — moderate preference for closer regions
    return [1.0, 0.8, 0.55][tier]


def _trend_score(state: RegionState) -> float:
    """If we have a 2h forecast, prefer regions that stay clean. Else use current."""
    target = state.next_2h_avg if state.next_2h_avg is not None else state.current_intensity
    return sustainability_score(target)


def score_region(
    state: RegionState,
    workload: dict,
    cluster_pressure: float = 0.0,
) -> RankedRegion:
    carbon = sustainability_score(state.current_intensity)
    trend = _trend_score(state)
    latency = _latency_score(workload, state.region)
    # Cluster pressure dampens the whole region (we can't help if the cluster is full).
    pressure_term = 1.0 - max(0.0, min(1.0, cluster_pressure))
    score = (
        0.55 * carbon
        + 0.25 * trend
        + 0.15 * latency
        + 0.05 * pressure_term
    )
    return RankedRegion(
        region=state.region,
        score=score,
        carbon_score=carbon,
        trend_score=trend,
        latency_score=latency,
        state=state,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def rank(
    snapshot: RegionalSnapshot,
    workload: dict,
    cluster_pressure: float = 0.0,
    home_region_id: int = HOME_REGION_ID,
    schedulable_only: bool = True,
) -> RankingResult:
    """Rank regions for a workload. Returns RankingResult with selected_region."""
    pool: Iterable[Region] = schedulable() if schedulable_only else REGIONS
    candidates: list[RankedRegion] = []
    for region in pool:
        state = snapshot.regions.get(region.region_id)
        if state is None:
            continue
        candidates.append(score_region(state, workload, cluster_pressure))

    # Sort by score DESC, then by *current intensity ASC* as a tiebreaker so
    # genuinely cleaner regions always beat ties caused by score rounding.
    candidates.sort(
        key=lambda r: (-r.score,
                       r.state.current_intensity if r.state is not None else 9999.0)
    )
    for i, c in enumerate(candidates, start=1):
        c.rank = i

    if not candidates:
        logger.warning("region ranker produced empty result — falling back to home region")
        home = by_id(home_region_id)
        synth = RegionState(region=home, current_intensity=180.0,
                            current_band="low", fetched_at="")
        rr = score_region(synth, workload, cluster_pressure)
        rr.rank = 1
        return RankingResult(
            ranked=[rr],
            selected_region_id=home_region_id,
            runner_up_region_id=None,
            estimated_reduction_pct=0.0,
            home_region_id=home_region_id,
            snapshot_source=snapshot.source,
        )

    selected = candidates[0]
    runner_up = candidates[1] if len(candidates) > 1 else None

    # Reduction estimate: % drop in intensity vs the home region's *current* intensity.
    home_state = snapshot.regions.get(home_region_id)
    home_intensity = (home_state.current_intensity
                      if home_state else 230.0)  # UK 2022/23 avg as last-resort baseline
    sel_intensity = (selected.state.current_intensity
                     if selected.state else home_intensity)
    if home_intensity <= 0:
        reduction = 0.0
    else:
        reduction = (home_intensity - sel_intensity) / home_intensity * 100.0
    # Clamp to plausible range.
    reduction = max(-100.0, min(100.0, reduction))

    return RankingResult(
        ranked=candidates,
        selected_region_id=selected.region.region_id,
        runner_up_region_id=runner_up.region.region_id if runner_up else None,
        estimated_reduction_pct=reduction,
        home_region_id=home_region_id,
        snapshot_source=snapshot.source,
    )
