"""End-to-end Phase 2 trainer.

Runs:
    1. preprocessing.prepare(...)
    2. trains LSTM, GRU, XGBoost
    3. computes metrics on the held-out test set
    4. saves per-model artifacts (weights + plots)
    5. writes `models/artifacts/best_model.json` with the winner

CLI:
    python -m models.train
    python -m models.train --epochs 50 --seq-len 24 --no-cuda
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import torch

from models import _torch_common as tc
from models.evaluation import (
    Metrics,
    compute_metrics,
    plot_feature_importance,
    plot_metric_comparison,
    plot_predictions,
    plot_training_curves,
)
from models.gru_model import GRUForecaster
from models.lstm_model import LSTMForecaster
from models.preprocessing import DEFAULT_SEQ_LEN, PreparedData, inverse_target, prepare
from models.utils import ARTIFACTS_DIR, PLOTS_DIR, set_seed
from models.xgboost_model import (
    XGBConfig,
    feature_importance,
    save_xgb,
    train_xgb,
)

LOWER_IS_BETTER = {"mae", "rmse", "mape"}
HIGHER_IS_BETTER = {"r2"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Phase 2 forecasters")
    p.add_argument("--csv", type=str, default=None, help="Path to historical_carbon.csv")
    p.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden-size", type=int, default=64)
    p.add_argument("--num-layers", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--selection-metric", default="rmse", choices=["mae", "rmse", "mape", "r2"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-cuda", action="store_true", help="Force CPU even if CUDA is present")
    return p.parse_args()


def _train_torch(
    name: str,
    model: torch.nn.Module,
    data: PreparedData,
    epochs: int,
    batch_size: int,
    lr: float,
) -> tuple[Metrics, dict]:
    cfg = tc.TrainConfig(epochs=epochs, batch_size=batch_size, lr=lr)
    ckpt = ARTIFACTS_DIR / f"{name}.pt"
    res = tc.train_recurrent(
        model,
        X_train=data.X_train_seq,
        y_train=data.y_train_seq,
        X_val=data.X_val_seq,
        y_val=data.y_val_seq,
        config=cfg,
        checkpoint_path=ckpt,
    )
    plot_training_curves(
        res["history"], f"{name} — training curves", PLOTS_DIR / f"{name}_curves.png"
    )
    y_pred_scaled = tc.predict_recurrent(model, data.X_test_seq)
    y_pred = inverse_target(data.target_scaler, y_pred_scaled)
    y_true = inverse_target(data.target_scaler, data.y_test_seq)
    metrics = compute_metrics(y_true, y_pred)
    plot_predictions(
        y_true,
        y_pred,
        title=f"{name} — test set (gCO2/kWh)",
        out_path=PLOTS_DIR / f"{name}_predictions.png",
        timestamps=np.array(data.timestamps_test),
    )
    print(f"[{name}] {metrics.to_dict()}")
    return metrics, {"checkpoint": str(ckpt)}


def _train_xgb(data: PreparedData) -> tuple[Metrics, dict]:
    name = "xgboost"
    model = train_xgb(
        data.X_train_tab,
        data.y_train_seq,
        data.X_val_tab,
        data.y_val_seq,
        config=XGBConfig(),
    )
    ckpt = ARTIFACTS_DIR / f"{name}.joblib"
    save_xgb(model, ckpt)
    y_pred_scaled = model.predict(data.X_test_tab)
    y_pred = inverse_target(data.target_scaler, y_pred_scaled)
    y_true = inverse_target(data.target_scaler, data.y_test_seq)
    metrics = compute_metrics(y_true, y_pred)

    plot_predictions(
        y_true,
        y_pred,
        title="XGBoost — test set (gCO2/kWh)",
        out_path=PLOTS_DIR / f"{name}_predictions.png",
        timestamps=np.array(data.timestamps_test),
    )
    importances = feature_importance(model, data.feature_names, data.seq_len)
    plot_feature_importance(
        importances, PLOTS_DIR / "xgboost_feature_importance.png"
    )
    print(f"[{name}] {metrics.to_dict()}")
    return metrics, {"checkpoint": str(ckpt), "top_features": importances}


def select_best(results: dict[str, Metrics], metric: str) -> str:
    if metric in LOWER_IS_BETTER:
        return min(results, key=lambda k: getattr(results[k], metric))
    return max(results, key=lambda k: getattr(results[k], metric))


def main() -> int:
    args = parse_args()
    set_seed(args.seed)

    if args.no_cuda:
        # Honor user override before any torch tensor is moved.
        import os

        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    print("Loading + preprocessing data …")
    data = prepare(csv_path=args.csv, seq_len=args.seq_len)
    print(
        f"  shapes: train_seq={data.X_train_seq.shape}  "
        f"val_seq={data.X_val_seq.shape}  test_seq={data.X_test_seq.shape}"
    )
    print(f"  features ({len(data.feature_names)}): {data.feature_names[:6]} …")

    results: dict[str, Metrics] = {}
    extras: dict[str, dict] = {}

    lstm = LSTMForecaster(
        n_features=data.n_features,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
    )
    results["lstm"], extras["lstm"] = _train_torch(
        "lstm", lstm, data, args.epochs, args.batch_size, args.lr
    )

    gru = GRUForecaster(
        n_features=data.n_features,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
    )
    results["gru"], extras["gru"] = _train_torch(
        "gru", gru, data, args.epochs, args.batch_size, args.lr
    )

    results["xgboost"], extras["xgboost"] = _train_xgb(data)

    plot_metric_comparison(results, PLOTS_DIR / "model_comparison.png")

    winner = select_best(results, args.selection_metric)
    metadata = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "selection_metric": args.selection_metric,
        "best_model": winner,
        "seq_len": data.seq_len,
        "n_features": data.n_features,
        "feature_names": data.feature_names,
        "scalers": {
            "feature_scaler": str(ARTIFACTS_DIR / "feature_scaler.joblib"),
            "target_scaler": str(ARTIFACTS_DIR / "target_scaler.joblib"),
        },
        "models": {
            name: {
                "metrics": metrics.to_dict(),
                "artifact": extras[name]["checkpoint"],
            }
            for name, metrics in results.items()
        },
    }
    out = ARTIFACTS_DIR / "best_model.json"
    out.write_text(json.dumps(metadata, indent=2))

    print(f"\nBest model by {args.selection_metric.upper()}: {winner}")
    print(f"Metadata written to: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
