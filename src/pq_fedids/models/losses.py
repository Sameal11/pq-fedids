"""
losses.py - classification losses for imbalanced IDS data (guide Section 6:
"cross-entropy with class weights, or focal loss when attacks are rare").

Both take raw logits of shape (batch, num_classes) and int64 targets, so they
work for binary (2 logits) and multiclass models alike.

    loss_fn = build_loss(cfg, class_weights=meta["class_weights"])
    loss = loss_fn(model(X), y)

Class weights (on for binary, off for multiclass by default) come from training labels only, never from validation or test
data, and are capped at model.loss.max_class_weight then normalised (see
pq_fedids.data.class_weights).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

LOSSES = ("cross_entropy", "focal")


class FocalLoss(nn.Module):
    """Focal loss (Lin et al., 2017): FL = -alpha_y * (1 - p_y)^gamma * log(p_y).

    (1 - p_y)^gamma shrinks the loss of examples the model already gets right
    with high confidence, so training focuses on hard (often rare) ones.
    alpha_y is an optional per-class weight. With reduction="mean" the sum is
    divided by the sum of alpha_y, exactly like torch's weighted
    cross-entropy, so gamma=0 gives the same value as weighted cross-entropy.
    """

    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None,
                 reduction: str = "mean") -> None:
        super().__init__()
        if gamma < 0:
            raise ValueError(f"gamma must be >= 0, got {gamma}")
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(f"reduction must be mean, sum or none, got {reduction!r}")
        self.gamma, self.reduction = float(gamma), reduction
        self.register_buffer("weight", None if weight is None else weight.float())

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        log_p = F.log_softmax(logits, dim=1).gather(1, target.unsqueeze(1)).squeeze(1)
        loss = -((1.0 - log_p.exp()) ** self.gamma) * log_p
        w = self.weight[target] if self.weight is not None else torch.ones_like(loss)
        loss = w * loss
        if self.reduction == "none":
            return loss
        if self.reduction == "sum":
            return loss.sum()
        return loss.sum() / w.sum()


def class_weights_enabled(cfg: Mapping[str, Any]) -> bool:
    """Whether cfg.model.loss.use_class_weights is on for cfg.data.task.

    The setting is either one bool for every task, or a per-task mapping
    such as {binary: true, multiclass: false} (the default in mlp.yaml).
    """
    flag = (cfg["model"].get("loss") or {}).get("use_class_weights", True)
    if isinstance(flag, Mapping):
        task = str(cfg["data"].get("task", "binary"))
        if task not in flag:
            raise ValueError(f"model.loss.use_class_weights has no entry for task {task!r}: {dict(flag)}")
        flag = flag[task]
    if not isinstance(flag, bool):
        raise ValueError(f"model.loss.use_class_weights must be true/false or a per-task mapping, got {flag!r}")
    return flag


def build_loss(cfg: Mapping[str, Any], class_weights: Sequence[float] | None = None) -> nn.Module:
    """Loss from cfg.model.loss: {name, use_class_weights, focal_gamma}.

    class_weights: one weight per class in class-index order, used AS GIVEN
    (already capped and normalised). FL clients: local_class_weights(y_train,
    num_classes, meta["max_class_weight"]); centralized baseline:
    meta["class_weights"]. Ignored (unweighted loss) when class weights are
    off for cfg.data.task - see class_weights_enabled(); by default they are
    on for binary and off for multiclass.
    """
    loss_cfg = dict(cfg["model"].get("loss") or {})
    name = str(loss_cfg.get("name", "cross_entropy"))
    if name not in LOSSES:
        raise ValueError(f"model.loss.name must be one of {LOSSES}, got {name!r}")
    weight = None
    if class_weights_enabled(cfg):
        if class_weights is None:
            raise ValueError("class weights are on for this task but none were given (pass "
                             "meta['class_weights'] / local_class_weights(...), or set "
                             "model.loss.use_class_weights=false)")
        weight = torch.tensor(list(class_weights), dtype=torch.float32)
    if name == "focal":
        return FocalLoss(gamma=float(loss_cfg.get("focal_gamma", 2.0)), weight=weight)
    return nn.CrossEntropyLoss(weight=weight)
