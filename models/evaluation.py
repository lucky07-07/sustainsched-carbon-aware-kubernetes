"""Metrics + plots shared by all three model families.

All metrics work on the *original* (unscaled) target scale — call
`preprocessing.inverse_target` before passing arrays in.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


@dataclass
class Metrics:
    mae: float
    rmse: float
    mape: float
    r2: float

    def to_dict(self) -> dict:
        return asdict(self)


def safe_mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-6) -> float:
    """MAPE that ignores rows where the true value is ~0 (avoids divide-by-zero)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.abs(y_true) > eps
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Metrics:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mape = safe_mape(y_true, y_pred)
    r2 = float(r2_score(y_true, y_pred))
    return Metrics(mae=mae, rmse=rmse, mape=mape, r2=r2)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def plot_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str,
    out_path: Path,
    timestamps: np.ndarray | None = None,
    max_points: int = 500,
) -> Path:
    """Line chart of actual vs predicted on the test set."""
    if len(y_true) > max_points:
        y_true = y_true[-max_points:]
        y_pred = y_pred[-max_points:]
        if timestamps is not None:
            timestamps = timestamps[-max_points:]

    fig, ax = plt.subplots(figsize=(10, 4))
    x = timestamps if timestamps is not None else np.arange(len(y_true))
    ax.plot(x, y_true, label="actual", linewidth=1.4)
    ax.plot(x, y_pred, label="predicted", linewidth=1.2, alpha=0.85)
    ax.set_title(title)
    ax.set_ylabel("Carbon intensity (gCO2/kWh)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def plot_training_curves(history: dict, title: str, out_path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(history["train_loss"], label="train")
    ax.plot(history["val_loss"], label="val")
    ax.set_title(title)
    ax.set_xlabel("epoch")
    ax.set_ylabel("MSE (scaled)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def plot_metric_comparison(
    results: dict[str, Metrics], out_path: Path, title: str = "Model comparison"
) -> Path:
    """Grouped bar chart over MAE / RMSE / MAPE / R^2."""
    models = list(results.keys())
    metrics_names = ["mae", "rmse", "mape", "r2"]
    values = {m: [getattr(results[mdl], m) for mdl in models] for m in metrics_names}

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))
    for ax, m in zip(axes, metrics_names):
        ax.bar(models, values[m])
        ax.set_title(m.upper())
        ax.tick_params(axis="x", rotation=20)
        ax.grid(alpha=0.3, axis="y")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def plot_feature_importance(
    pairs: list[tuple[str, float]], out_path: Path, title: str = "XGBoost top features"
) -> Path:
    names = [p[0] for p in pairs][::-1]
    vals = [p[1] for p in pairs][::-1]
    fig, ax = plt.subplots(figsize=(8, max(3, 0.3 * len(pairs))))
    ax.barh(names, vals)
    ax.set_title(title)
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path
