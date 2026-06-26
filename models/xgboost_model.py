"""XGBoost regression forecaster (operates on the flattened sliding window)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import xgboost as xgb


@dataclass
class XGBConfig:
    n_estimators: int = 400
    max_depth: int = 5
    learning_rate: float = 0.05
    subsample: float = 0.9
    colsample_bytree: float = 0.9
    reg_lambda: float = 1.0
    early_stopping_rounds: int = 25
    random_state: int = 42
    tree_method: str = "hist"  # CPU-friendly, fast


def build_xgb(config: XGBConfig | None = None) -> xgb.XGBRegressor:
    cfg = config or XGBConfig()
    return xgb.XGBRegressor(
        n_estimators=cfg.n_estimators,
        max_depth=cfg.max_depth,
        learning_rate=cfg.learning_rate,
        subsample=cfg.subsample,
        colsample_bytree=cfg.colsample_bytree,
        reg_lambda=cfg.reg_lambda,
        early_stopping_rounds=cfg.early_stopping_rounds,
        tree_method=cfg.tree_method,
        random_state=cfg.random_state,
        objective="reg:squarederror",
        verbosity=0,
    )


def train_xgb(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    config: XGBConfig | None = None,
) -> xgb.XGBRegressor:
    model = build_xgb(config)
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    return model


def save_xgb(model: xgb.XGBRegressor, path: Path) -> None:
    joblib.dump(model, path)


def load_xgb(path: Path) -> xgb.XGBRegressor:
    return joblib.load(path)


def feature_importance(
    model: xgb.XGBRegressor,
    feature_names: list[str],
    seq_len: int,
    top_n: int = 20,
) -> list[tuple[str, float]]:
    """Map flattened-feature importances back to (feature, lag-step) pairs."""
    importances = model.feature_importances_
    n_features = len(feature_names)
    expected = seq_len * n_features
    if len(importances) != expected:
        raise ValueError(
            f"Expected {expected} importances (seq_len*n_features), got {len(importances)}"
        )
    pairs = []
    for idx, imp in enumerate(importances):
        step = idx // n_features  # 0 = oldest, seq_len-1 = newest
        feat = feature_names[idx % n_features]
        pairs.append((f"{feat}@t-{seq_len - 1 - step}", float(imp)))
    pairs.sort(key=lambda p: p[1], reverse=True)
    return pairs[:top_n]
