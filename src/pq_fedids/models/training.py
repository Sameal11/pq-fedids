"""
training.py - reusable PyTorch training helpers (centralized baseline now,
local-only baselines and Person B's Flower client later).

    from pq_fedids.models.training import (build_optimizer, train_one_epoch,
                                           predict_logits, predict_proba, EarlyStopping)

    opt = build_optimizer(cfg, model)                       # Adam, lr from cfg.training.lr
    gen = torch.Generator().manual_seed(cfg.seed)           # reproducible shuffling
    loss = train_one_epoch(model, X_train, y_train, loss_fn, opt, batch_size=256, generator=gen)
    proba = predict_proba(model, X_val)                     # (n, num_classes), rows sum to 1

All functions take NumPy arrays (as returned by load_partitions /
load_centralized) or tensors. Models are tabular MLP-style networks that map
(batch, input_dim) float32 to (batch, num_classes) logits.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from torch import nn

OPTIMIZERS = ("adam", "sgd")


def _as_tensor(a: np.ndarray | torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    if isinstance(a, torch.Tensor):
        return a.to(dtype)
    a = np.ascontiguousarray(a)
    if not a.flags.writeable:   # Parquet-backed arrays are read-only; torch wants writable memory
        a = a.copy()
    return torch.from_numpy(a).to(dtype)


def resolve_device(device: str | None = None) -> torch.device:
    """'cpu', 'cuda', or None/'auto' = cuda if available, else cpu."""
    if device in (None, "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"device={device!r} requested but CUDA is not available (use device=cpu)")
    return torch.device(device)


def build_optimizer(cfg: Mapping[str, Any], model: nn.Module) -> torch.optim.Optimizer:
    """Optimizer from cfg.training.{optimizer, lr} (guide Section 6: Adam, lr 0.001)."""
    t = cfg["training"]
    name, lr = str(t.get("optimizer", "adam")).lower(), float(t.get("lr", 1e-3))
    if lr <= 0:
        raise ValueError(f"training.lr must be > 0, got {lr}")
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr)
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=float(t.get("momentum", 0.9)))
    raise ValueError(f"training.optimizer must be one of {OPTIMIZERS}, got {name!r}")


def train_one_epoch(model: nn.Module, X: np.ndarray | torch.Tensor, y: np.ndarray | torch.Tensor,
                    loss_fn: nn.Module, optimizer: torch.optim.Optimizer, batch_size: int = 256,
                    device: str | torch.device | None = "cpu",
                    generator: torch.Generator | None = None) -> float:
    """One pass over (X, y) in shuffled mini-batches. Returns the mean training loss.

    generator: torch.Generator used for the shuffle order. Pass one seeded from
    cfg.seed (and keep it across epochs) so runs are reproducible.
    The returned loss is the batch losses averaged with batch-size weights;
    the model is left in train mode.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    dev = resolve_device(device) if not isinstance(device, torch.device) else device
    Xt, yt = _as_tensor(X, torch.float32), _as_tensor(y, torch.long)
    n = len(yt)
    if n == 0:
        raise ValueError("cannot train on an empty dataset")
    if len(Xt) != n:
        raise ValueError(f"X has {len(Xt)} rows but y has {n}")
    model.to(dev).train()
    loss_fn.to(dev)
    order = torch.randperm(n, generator=generator)
    total = 0.0
    for start in range(0, n, batch_size):
        idx = order[start:start + batch_size]
        xb, yb = Xt[idx].to(dev), yt[idx].to(dev)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(xb), yb)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"loss became {loss.item()} at row {start} (lower the lr?)")
        loss.backward()
        optimizer.step()
        total += loss.item() * len(idx)
    return total / n


@torch.no_grad()
def predict_logits(model: nn.Module, X: np.ndarray | torch.Tensor, batch_size: int = 4096,
                   device: str | torch.device | None = "cpu") -> torch.Tensor:
    """Raw logits for all rows, computed in eval mode (dropout off), on the CPU.
    The model's previous train/eval mode is restored afterwards."""
    dev = resolve_device(device) if not isinstance(device, torch.device) else device
    Xt = _as_tensor(X, torch.float32)
    was_training = model.training
    model.to(dev).eval()
    try:
        parts = [model(Xt[s:s + batch_size].to(dev)).cpu() for s in range(0, len(Xt), batch_size)]
    finally:
        model.train(was_training)
    if not parts:
        raise ValueError("cannot predict on an empty dataset")
    return torch.cat(parts)


def predict_proba(model: nn.Module, X: np.ndarray | torch.Tensor, batch_size: int = 4096,
                  device: str | torch.device | None = "cpu") -> np.ndarray:
    """Class probabilities, shape (n, num_classes), float64 NumPy (softmax of the logits)."""
    return torch.softmax(predict_logits(model, X, batch_size, device).double(), dim=1).numpy()


@torch.no_grad()
def loss_on(loss_fn: nn.Module, logits: torch.Tensor, y: np.ndarray | torch.Tensor) -> float:
    """Loss over a whole set from precomputed logits (e.g. validation loss)."""
    return float(loss_fn.cpu()(logits, _as_tensor(y, torch.long)).item())


class EarlyStopping:
    """Stop when a monitored value has not improved for `patience` epochs, and
    keep a copy of the model weights from the best epoch.

        stopper = EarlyStopping(patience=5, mode="max")
        for epoch in ...:
            improved = stopper.step(val_f1, model, epoch)
            if stopper.should_stop: break
        stopper.restore_best(model)
    """

    def __init__(self, patience: int = 5, mode: str = "max", min_delta: float = 0.0) -> None:
        if patience < 1:
            raise ValueError(f"patience must be >= 1, got {patience}")
        if mode not in ("max", "min"):
            raise ValueError(f"mode must be 'max' or 'min', got {mode!r}")
        if min_delta < 0:
            raise ValueError(f"min_delta must be >= 0, got {min_delta}")
        self.patience, self.mode, self.min_delta = patience, mode, min_delta
        self.best_value: float | None = None
        self.best_epoch: int | None = None
        self.best_state: dict[str, torch.Tensor] | None = None
        self.bad_epochs = 0

    def _better(self, value: float) -> bool:
        if self.best_value is None:
            return True
        if self.mode == "max":
            return value > self.best_value + self.min_delta
        return value < self.best_value - self.min_delta

    def step(self, value: float, model: nn.Module, epoch: int) -> bool:
        """Record one epoch's value; returns True if it is a new best.
        A NaN value never counts as an improvement."""
        if not math.isnan(value) and self._better(value):
            self.best_value, self.best_epoch = float(value), epoch
            self.best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            self.bad_epochs = 0
            return True
        self.bad_epochs += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.bad_epochs >= self.patience

    def restore_best(self, model: nn.Module) -> None:
        """Load the best epoch's weights back into `model`."""
        if self.best_state is None:
            raise RuntimeError("no epoch has been recorded yet")
        model.load_state_dict(self.best_state)
