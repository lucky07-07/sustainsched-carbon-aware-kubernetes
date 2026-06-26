"""Carbon intensity preprocessing + feature engineering.

The pipeline (callable from notebooks and the CLI):

    raw CSV  →  parse timestamps  →  temporal features  →  lag features
            →  rolling stats  →  drop NaNs  →  scale  →  sliding windows
                                                              │
                                                              ▼
                              (X_seq, y) ready for LSTM / GRU
                              (X_tab, y) ready for XGBoost

Target column: `actual` (UK national carbon intensity, gCO2/kWh).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from models.utils import ARTIFACTS_DIR, DATA_PROCESSED, DATA_RAW

TARGET_COL = "actual"
DEFAULT_LAGS: tuple[int, ...] = (1, 2, 3, 6, 12, 24, 48)
DEFAULT_ROLLING: tuple[int, ...] = (3, 6, 12, 24)
DEFAULT_SEQ_LEN = 24  # 24 half-hour steps = 12 h history


@dataclass
class PreparedData:
    """Container for everything downstream models need."""

    # Sequence form (for LSTM / GRU): (N, seq_len, n_features)
    X_train_seq: np.ndarray
    y_train_seq: np.ndarray
    X_val_seq: np.ndarray
    y_val_seq: np.ndarray
    X_test_seq: np.ndarray
    y_test_seq: np.ndarray

    # Tabular form (for XGBoost): (N, seq_len * n_features) — flattened windows.
    X_train_tab: np.ndarray
    X_val_tab: np.ndarray
    X_test_tab: np.ndarray

    feature_names: list[str]
    seq_len: int
    target_scaler: MinMaxScaler
    feature_scaler: MinMaxScaler
    timestamps_test: pd.DatetimeIndex = field(default_factory=lambda: pd.DatetimeIndex([]))

    @property
    def n_features(self) -> int:
        return self.X_train_seq.shape[2]


# ---------------------------------------------------------------------------
# Loading + cleaning
# ---------------------------------------------------------------------------
def load_historical(csv_path: Path | str | None = None) -> pd.DataFrame:
    """Load historical carbon CSV produced by `scripts/fetch_historical.py`."""
    path = Path(csv_path) if csv_path else DATA_RAW / "historical_carbon.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python -m scripts.fetch_historical --days 30` first."
        )
    df = pd.read_csv(path)
    # The API uses ISO with a trailing Z; pandas parses it directly.
    df["timestamp"] = pd.to_datetime(df["from"], utc=True)
    df = df.sort_values("timestamp").reset_index(drop=True)
    df = df.drop_duplicates(subset=["timestamp"])
    return df[["timestamp", "forecast", "actual"]].dropna(subset=[TARGET_COL])


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Cyclical encodings of hour / dow + day flags. Cheap and effective."""
    df = df.copy()
    ts = df["timestamp"]
    df["hour"] = ts.dt.hour
    df["dow"] = ts.dt.dayofweek
    df["is_weekend"] = (ts.dt.dayofweek >= 5).astype(int)

    # Cyclical encoding — keeps midnight close to 23:30.
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)
    df["dow_sin"] = np.sin(2 * np.pi * df["dow"] / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * df["dow"] / 7.0)
    return df


def add_lag_features(
    df: pd.DataFrame, lags: Sequence[int] = DEFAULT_LAGS, col: str = TARGET_COL
) -> pd.DataFrame:
    df = df.copy()
    for lag in lags:
        df[f"{col}_lag{lag}"] = df[col].shift(lag)
    return df


def add_rolling_features(
    df: pd.DataFrame,
    windows: Sequence[int] = DEFAULT_ROLLING,
    col: str = TARGET_COL,
) -> pd.DataFrame:
    df = df.copy()
    for w in windows:
        # shift(1) to avoid leaking the current step into the rolling mean.
        df[f"{col}_roll{w}_mean"] = df[col].shift(1).rolling(w).mean()
        df[f"{col}_roll{w}_std"] = df[col].shift(1).rolling(w).std()
    return df


def engineer_features(
    df: pd.DataFrame,
    lags: Sequence[int] = DEFAULT_LAGS,
    rolling: Sequence[int] = DEFAULT_ROLLING,
) -> pd.DataFrame:
    out = add_temporal_features(df)
    out = add_lag_features(out, lags=lags)
    out = add_rolling_features(out, windows=rolling)
    return out.dropna().reset_index(drop=True)


# ---------------------------------------------------------------------------
# Sliding windows + splits
# ---------------------------------------------------------------------------
def make_windows(
    features: np.ndarray, target: np.ndarray, seq_len: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return (X, y) where X[i] is rows [i .. i+seq_len-1] and y[i] is row i+seq_len."""
    if len(features) <= seq_len:
        raise ValueError(f"Not enough samples ({len(features)}) for seq_len={seq_len}")
    xs, ys = [], []
    for i in range(len(features) - seq_len):
        xs.append(features[i : i + seq_len])
        ys.append(target[i + seq_len])
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def chronological_split(
    n: int, val_frac: float = 0.15, test_frac: float = 0.15
) -> tuple[slice, slice, slice]:
    """No shuffling — time series order must be preserved."""
    n_test = int(n * test_frac)
    n_val = int(n * val_frac)
    n_train = n - n_val - n_test
    if min(n_train, n_val, n_test) <= 0:
        raise ValueError(
            f"Not enough samples (n={n}) for val={val_frac}/test={test_frac} split"
        )
    return (
        slice(0, n_train),
        slice(n_train, n_train + n_val),
        slice(n_train + n_val, n),
    )


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------
def prepare(
    csv_path: Path | str | None = None,
    seq_len: int = DEFAULT_SEQ_LEN,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    lags: Sequence[int] = DEFAULT_LAGS,
    rolling: Sequence[int] = DEFAULT_ROLLING,
    save_processed: bool = True,
) -> PreparedData:
    """End-to-end: CSV → scaled sequences ready for training."""
    df = load_historical(csv_path)
    df_feat = engineer_features(df, lags=lags, rolling=rolling)

    feature_cols = [c for c in df_feat.columns if c not in ("timestamp", TARGET_COL)]
    raw_features = df_feat[feature_cols].to_numpy(dtype=np.float32)
    raw_target = df_feat[TARGET_COL].to_numpy(dtype=np.float32).reshape(-1, 1)

    # Fit scalers on the TRAINING portion only to avoid leakage.
    # The training portion is everything before the (val + test) split tail of windows.
    n_rows = len(df_feat)
    train_end_row = int(n_rows * (1.0 - val_frac - test_frac))
    feature_scaler = MinMaxScaler().fit(raw_features[:train_end_row])
    target_scaler = MinMaxScaler().fit(raw_target[:train_end_row])

    feats_scaled = feature_scaler.transform(raw_features).astype(np.float32)
    target_scaled = target_scaler.transform(raw_target).astype(np.float32).ravel()

    X_all, y_all = make_windows(feats_scaled, target_scaled, seq_len=seq_len)
    # Track the timestamp that each window's target corresponds to.
    target_timestamps = df_feat["timestamp"].iloc[seq_len:].reset_index(drop=True)

    tr, va, te = chronological_split(len(X_all), val_frac=val_frac, test_frac=test_frac)

    # Tabular form for XGBoost — flatten (seq_len, n_features) → (seq_len*n_features,).
    flat = X_all.reshape(len(X_all), -1)

    prepared = PreparedData(
        X_train_seq=X_all[tr],
        y_train_seq=y_all[tr],
        X_val_seq=X_all[va],
        y_val_seq=y_all[va],
        X_test_seq=X_all[te],
        y_test_seq=y_all[te],
        X_train_tab=flat[tr],
        X_val_tab=flat[va],
        X_test_tab=flat[te],
        feature_names=feature_cols,
        seq_len=seq_len,
        feature_scaler=feature_scaler,
        target_scaler=target_scaler,
        timestamps_test=pd.DatetimeIndex(target_timestamps.iloc[te].values),
    )

    if save_processed:
        df_feat.to_csv(DATA_PROCESSED / "carbon_features.csv", index=False)
        joblib.dump(feature_scaler, ARTIFACTS_DIR / "feature_scaler.joblib")
        joblib.dump(target_scaler, ARTIFACTS_DIR / "target_scaler.joblib")

    return prepared


def inverse_target(target_scaler: MinMaxScaler, y: np.ndarray) -> np.ndarray:
    """Undo the MinMax scaling on the target column."""
    return target_scaler.inverse_transform(y.reshape(-1, 1)).ravel()
