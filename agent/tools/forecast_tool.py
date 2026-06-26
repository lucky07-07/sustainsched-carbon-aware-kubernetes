"""Forecast tool — loads the Phase 2 best model and produces an inference.

Steps:
    1. read `best_model.json` (Phase 3 path, falls back to Phase 2 path)
    2. load fitted scalers (joblib)
    3. load the actual model weights (PyTorch state dict OR XGBoost joblib)
    4. assemble the most recent sliding window from
       data/raw/historical_carbon.csv (single-step next-half-hour forecast)
    5. return a structured forecast dict

The tool is intentionally read-only — it does NOT retrain. Retraining lives
in Phase 2 (`python -m models.train`).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from agent.utils.config import best_model_json_path
from agent.utils.logging_setup import get_logger
# NOTE: LSTM / GRU model classes are imported lazily inside _load_model() so a
# CPU-only environment (or a workflow where best_model = xgboost) does not
# require torch to be installed.
from models.preprocessing import (
    DEFAULT_LAGS,
    DEFAULT_ROLLING,
    engineer_features,
    inverse_target,
    load_historical,
)

logger = get_logger("agent.forecast")


def _carbon_band(value: float) -> str:
    """Map a gCO2/kWh value to the UK API's intensity bands."""
    if value < 100:
        return "very low"
    if value < 200:
        return "low"
    if value < 300:
        return "moderate"
    if value < 400:
        return "high"
    return "very high"


@dataclass
class ForecastResult:
    """Structured forecast handed off to the rest of the agent graph."""

    model_name: str
    predicted_intensity: float
    predicted_band: str
    forecast_for: str  # ISO timestamp the prediction is for
    seq_len: int
    n_features: int
    metrics: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "model_name": self.model_name,
            "predicted_intensity_gco2_per_kwh": self.predicted_intensity,
            "predicted_band": self.predicted_band,
            "forecast_for": self.forecast_for,
            "seq_len": self.seq_len,
            "n_features": self.n_features,
            "test_metrics": self.metrics,
        }


class ForecastTool:
    """Stateful tool — loads model + scalers once, runs many predictions."""

    def __init__(self, best_model_json: Path | None = None):
        self.metadata_path = Path(best_model_json) if best_model_json else best_model_json_path()
        if not self.metadata_path.exists():
            raise FileNotFoundError(
                f"best_model.json not found at {self.metadata_path}. "
                "Run `python -m models.train` (Phase 2) first."
            )
        self.metadata: dict[str, Any] = json.loads(self.metadata_path.read_text())
        self.model_name: str = self.metadata["best_model"]
        self.seq_len: int = int(self.metadata["seq_len"])
        self.feature_names: list[str] = list(self.metadata["feature_names"])

        # Paths inside best_model.json may be absolute and were written on a
        # different machine (e.g. WSL /mnt/d/... vs. Windows D:\...). Resolve
        # them robustly against the project's known artifact directories.
        self.feature_scaler = joblib.load(self._resolve_artifact(
            self.metadata["scalers"]["feature_scaler"]))
        self.target_scaler = joblib.load(self._resolve_artifact(
            self.metadata["scalers"]["target_scaler"]))
        self._model = self._load_model()
        logger.info("ForecastTool ready: model=%s seq_len=%d", self.model_name, self.seq_len)

    # ------------------------------------------------------------------
    # Path helpers
    # ------------------------------------------------------------------
    def _resolve_artifact(self, raw: str) -> Path:
        """Try the path as-is; if missing, fall back to lookup by basename
        in models/best_model/ then models/artifacts/.
        """
        from agent.utils.config import PROJECT_ROOT  # local import — avoids cycles

        p = Path(raw)
        if p.exists():
            return p
        basename = p.name
        for d in (PROJECT_ROOT / "models" / "best_model",
                  PROJECT_ROOT / "models" / "artifacts"):
            candidate = d / basename
            if candidate.exists():
                logger.info("Resolved %s -> %s (basename fallback)", raw, candidate)
                return candidate
        raise FileNotFoundError(
            f"Artifact not found: {raw}; also tried "
            f"models/best_model/{basename} and models/artifacts/{basename}"
        )

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    def _load_model(self):
        info = self.metadata["models"][self.model_name]
        artifact = self._resolve_artifact(info["artifact"])

        if self.model_name in {"lstm", "gru"}:
            import torch  # local import — keeps tool importable when torch is absent
            from models.gru_model import GRUForecaster
            from models.lstm_model import LSTMForecaster

            cls = LSTMForecaster if self.model_name == "lstm" else GRUForecaster
            n_features = int(self.metadata["n_features"])
            model = cls(n_features=n_features, hidden_size=64, num_layers=1, dropout=0.1)
            state = torch.load(artifact, map_location="cpu")
            model.load_state_dict(state)
            model.eval()
            return model

        if self.model_name == "xgboost":
            return joblib.load(artifact)

        raise ValueError(f"Unknown best_model={self.model_name!r}")

    # ------------------------------------------------------------------
    # Building the inference window
    # ------------------------------------------------------------------
    def _latest_window(self, csv_path: Path | None = None) -> tuple[np.ndarray, pd.Timestamp]:
        df = load_historical(csv_path)
        df_feat = engineer_features(df, lags=DEFAULT_LAGS, rolling=DEFAULT_ROLLING)
        if len(df_feat) < self.seq_len:
            raise ValueError(
                f"Need at least {self.seq_len} engineered rows, got {len(df_feat)}. "
                "Run `python -m scripts.fetch_historical --days 14`."
            )
        # Defensive: keep only the columns the model was trained on, in order.
        missing = [c for c in self.feature_names if c not in df_feat.columns]
        if missing:
            raise ValueError(f"Engineered frame is missing trained features: {missing[:5]} …")
        features = df_feat[self.feature_names].to_numpy(dtype=np.float32)
        window = features[-self.seq_len :]
        scaled = self.feature_scaler.transform(window).astype(np.float32)
        last_ts = df_feat["timestamp"].iloc[-1]
        return scaled, last_ts

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def predict(self, csv_path: Path | None = None) -> ForecastResult:
        window, last_ts = self._latest_window(csv_path)

        if self.model_name in {"lstm", "gru"}:
            import torch

            x = torch.from_numpy(window).unsqueeze(0)  # (1, seq_len, n_features)
            with torch.no_grad():
                y_scaled = self._model(x).squeeze().cpu().numpy().reshape(1)
        else:  # xgboost takes flattened windows
            x_flat = window.reshape(1, -1)
            y_scaled = np.asarray(self._model.predict(x_flat)).reshape(1)

        y = float(inverse_target(self.target_scaler, y_scaled)[0])
        # Carbon data is 30-min cadence; predicted target sits one step ahead.
        forecast_for = (last_ts + timedelta(minutes=30)).isoformat()

        return ForecastResult(
            model_name=self.model_name,
            predicted_intensity=y,
            predicted_band=_carbon_band(y),
            forecast_for=forecast_for,
            seq_len=self.seq_len,
            n_features=int(self.metadata["n_features"]),
            metrics=self.metadata["models"][self.model_name].get("metrics", {}),
        )


def run_forecast(csv_path: Path | None = None) -> dict:
    """Convenience function for one-off use (CLI, simulation, tests)."""
    return ForecastTool().predict(csv_path).to_dict()


if __name__ == "__main__":  # quick smoke test
    print(json.dumps(run_forecast(), indent=2))
