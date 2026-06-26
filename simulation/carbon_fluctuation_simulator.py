"""Synthetic carbon intensity (gCO2/kWh) with daily seasonality + noise."""
from __future__ import annotations

import math
import random


def _band(v: float) -> str:
    if v < 100:
        return "very low"
    if v < 200:
        return "low"
    if v < 300:
        return "moderate"
    if v < 400:
        return "high"
    return "very high"


class CarbonFluctuationSimulator:
    """Approximates UK grid behaviour — clean overnight, dirtier at peak hours."""

    def __init__(self, seed: int = 42, baseline: float = 200.0):
        self.rng = random.Random(seed)
        self.baseline = baseline

    def next(self, tick: int) -> dict:
        # Two cycles per day: morning peak, evening peak.
        hour_phase = (tick % 48) / 48.0 * 2 * math.pi
        seasonal = (
            self.baseline
            + 60 * math.sin(hour_phase)
            + 30 * math.sin(hour_phase * 2 + 1.5)
        )
        noise = self.rng.gauss(0, 25)
        # Occasional dirty spike (e.g. gas peakers).
        spike = 120 if (tick % 31 == 0) else 0
        v = max(20.0, seasonal + noise + spike)
        return {
            "model_name": "sim",
            "predicted_intensity_gco2_per_kwh": round(v, 1),
            "predicted_band": _band(v),
            "forecast_for": f"tick+{tick}",
        }
