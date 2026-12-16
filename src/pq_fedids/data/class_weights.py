"""
class_weights.py - balanced class weights with an upper cap, then normalised.

Balanced weight of class c (sklearn "balanced"):  w_c = n / (num_classes * count_c)
  w_c = 1  -> class c has the average frequency n / num_classes
  w_c = 50 -> class c is 50 times rarer than average

Very rare classes get huge weights (one Worms row on a 51,327-row client gives
~5,133), so a handful of rows can dominate a client's loss and destabilise
training. cap_class_weights() therefore:
  1. clips every weight at max_weight (config: model.loss.max_class_weight,
     default 50; null = no cap), then
  2. normalises so the mean weight over the classes that are present (weight
     > 0) is 1. Classes absent from the data keep weight 0.

Note: with reduction="mean", torch's weighted cross-entropy (and FocalLoss in
models/losses.py) divides by the summed weights, so multiplying all weights by
one factor does not change the loss. Only the RATIOS matter - the cap changes
training, the normalisation keeps the numbers readable and scale-safe.

Used for local (per-client) weights by local_class_weights() and for the
global weights in load_partitions(). Lives in data/ so both loader.py and the
models package can import it without a circular import.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

DEFAULT_MAX_CLASS_WEIGHT = 50.0
_MISSING = object()


def cap_class_weights(weights: Sequence[float], max_weight: float | None = DEFAULT_MAX_CLASS_WEIGHT
                      ) -> list[float]:
    """Clip weights at `max_weight` (None = no clipping), then scale so the
    mean of the positive weights is 1. Zero weights stay zero."""
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 1 or w.size == 0:
        raise ValueError(f"weights must be a non-empty 1-D sequence, got shape {w.shape}")
    if not np.all(np.isfinite(w)) or np.any(w < 0):
        raise ValueError(f"weights must be finite and >= 0, got {w.tolist()}")
    if max_weight is not None:
        if not max_weight > 0:
            raise ValueError(f"max_class_weight must be > 0 or null, got {max_weight}")
        w = np.minimum(w, float(max_weight))
    present = w > 0
    if not present.any():
        raise ValueError("all class weights are zero")
    return (w / w[present].mean()).tolist()


def balanced_class_weights_from_labels(y: Sequence[int], num_classes: int) -> np.ndarray:
    """Uncapped balanced weights n / (num_classes * count_c); 0 for absent classes."""
    y = np.asarray(y)
    if y.size == 0:
        raise ValueError("cannot compute class weights from an empty label array")
    if y.min() < 0 or y.max() >= num_classes:
        raise ValueError(f"labels must be in [0, {num_classes - 1}], got min {y.min()}, max {y.max()}")
    counts = np.bincount(y.astype(np.int64), minlength=num_classes)
    return np.where(counts > 0, len(y) / (num_classes * np.maximum(counts, 1)), 0.0)


def local_class_weights(y: Sequence[int], num_classes: int,
                        max_weight: float | None = DEFAULT_MAX_CLASS_WEIGHT) -> list[float]:
    """Class weights from ONE client's labels: balanced, capped at max_weight,
    normalised (mean of present classes = 1). Pass the result to build_loss."""
    return cap_class_weights(balanced_class_weights_from_labels(y, num_classes), max_weight)


def max_class_weight_from_cfg(cfg: Mapping[str, Any]) -> float | None:
    """cfg.model.loss.max_class_weight: missing -> default 50, null -> None (no cap)."""
    model_cfg = cfg.get("model") if hasattr(cfg, "get") else None
    loss_cfg = (model_cfg.get("loss") if model_cfg is not None else None) or {}
    value = loss_cfg.get("max_class_weight", _MISSING)
    if value is _MISSING:
        return DEFAULT_MAX_CLASS_WEIGHT
    return None if value is None else float(value)
