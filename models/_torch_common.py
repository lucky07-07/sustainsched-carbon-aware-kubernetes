"""Shared PyTorch training loop for LSTM and GRU forecasters.

Both models share the same training recipe — single-step regression with MSE
loss, Adam, early stopping on validation loss. Lightweight enough to train in
under a couple of minutes on a CPU for ~7 days of data.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

from models.utils import get_device


@dataclass
class TrainConfig:
    epochs: int = 30
    batch_size: int = 64
    lr: float = 1e-3
    patience: int = 5  # early-stopping patience on val loss
    weight_decay: float = 1e-5
    grad_clip: float | None = 1.0


def _to_loader(
    X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool
) -> DataLoader:
    ds = TensorDataset(torch.from_numpy(X).float(), torch.from_numpy(y).float())
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)


def train_recurrent(
    model: torch.nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    config: TrainConfig | None = None,
    checkpoint_path: Path | None = None,
    verbose: bool = True,
) -> dict:
    """Train an LSTM/GRU and return a history dict + best val loss."""
    config = config or TrainConfig()
    device = get_device()
    model.to(device)

    train_loader = _to_loader(X_train, y_train, config.batch_size, shuffle=True)
    val_loader = _to_loader(X_val, y_val, config.batch_size, shuffle=False)

    optim = torch.optim.Adam(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    loss_fn = torch.nn.MSELoss()

    history = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state: dict | None = None
    stale = 0

    for epoch in range(1, config.epochs + 1):
        model.train()
        train_losses = []
        pbar = train_loader
        if verbose:
            pbar = tqdm(train_loader, desc=f"epoch {epoch:02d}", leave=False)
        for xb, yb in pbar:
            xb, yb = xb.to(device), yb.to(device)
            optim.zero_grad()
            pred = model(xb).squeeze(-1)
            loss = loss_fn(pred, yb)
            loss.backward()
            if config.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optim.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                pred = model(xb).squeeze(-1)
                val_losses.append(loss_fn(pred, yb).item())

        train_loss = float(np.mean(train_losses)) if train_losses else float("nan")
        val_loss = float(np.mean(val_losses)) if val_losses else float("nan")
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if verbose:
            print(f"epoch {epoch:02d}  train_loss={train_loss:.5f}  val_loss={val_loss:.5f}")

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= config.patience:
                if verbose:
                    print(f"early stop at epoch {epoch} (patience={config.patience})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    if checkpoint_path is not None:
        torch.save(model.state_dict(), checkpoint_path)

    return {"history": history, "best_val_loss": best_val}


def predict_recurrent(
    model: torch.nn.Module, X: np.ndarray, batch_size: int = 256
) -> np.ndarray:
    device = get_device()
    model.to(device).eval()
    loader = _to_loader(X, np.zeros(len(X), dtype=np.float32), batch_size, shuffle=False)
    preds = []
    with torch.no_grad():
        for xb, _ in loader:
            preds.append(model(xb.to(device)).squeeze(-1).cpu().numpy())
    return np.concatenate(preds)
