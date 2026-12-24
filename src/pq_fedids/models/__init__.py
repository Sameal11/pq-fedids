"""
pq_fedids.models - IDS models and the helpers Person B's Flower code needs.

    from pq_fedids.models import build_model, get_weights, set_weights, build_loss, local_class_weights

    model = build_model(cfg)                 # nn.Module, sized from the data config
    weights = get_weights(model)             # list[np.ndarray] (Flower format)
    set_weights(model, weights)
    # FL client: weights from its own labels, capped at model.loss.max_class_weight, normalised
    loss_fn = build_loss(cfg, local_class_weights(y_train, meta["num_classes"], meta["max_class_weight"]))

build_model(cfg) reads input_dim and num_classes from the processed metadata
(or the dummy config) for cfg.data.task, so the model always matches the data,
and initialises weights from cfg.seed: the same seed gives identical initial
weights, without changing the caller's global random state.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import torch
from torch import nn

from pq_fedids.data.class_weights import cap_class_weights, local_class_weights
from pq_fedids.data.loader import dataset_dims
from pq_fedids.models.cnn1d import CNN1D
from pq_fedids.models.losses import FocalLoss, build_loss, class_weights_enabled
from pq_fedids.models.mlp import MLP
from pq_fedids.models.weights import get_weights, model_size_report, set_weights

__all__ = ["build_model", "get_weights", "set_weights", "build_loss", "local_class_weights",
           "cap_class_weights", "class_weights_enabled", "FocalLoss", "MLP", "CNN1D", "model_size_report", "MODEL_REGISTRY"]


def _build_mlp(model_cfg: Mapping[str, Any], input_dim: int, num_classes: int) -> nn.Module:
    return MLP(input_dim, num_classes,
               hidden_dims=model_cfg.get("hidden_dims", (256, 128, 64)),
               dropout=float(model_cfg.get("dropout", 0.2)),
               norm=str(model_cfg.get("norm", "none")))


def _build_cnn1d(model_cfg: Mapping[str, Any], input_dim: int, num_classes: int) -> nn.Module:
    return CNN1D(input_dim, num_classes,
                 channels=model_cfg.get("channels", (32, 64, 96)),
                 kernel_sizes=model_cfg.get("kernel_sizes", (5, 5, 3)),
                 pool_sizes=model_cfg.get("pool_sizes", (2, 2, 1)),
                 head_dim=int(model_cfg.get("head_dim", 144)),
                 dropout=float(model_cfg.get("dropout", 0.2)),
                 global_pool=str(model_cfg.get("global_pool", "avgmax")))


MODEL_REGISTRY: dict[str, Callable[[Mapping[str, Any], int, int], nn.Module]] = {
    "mlp": _build_mlp,
    "cnn1d": _build_cnn1d,
}
PLANNED = {"autoencoder": "Phase 9"}
# Centralized-only baselines: not PyTorch models, so never built here (FL needs nn.Module).
CENTRALIZED_ONLY = {"xgboost": "pq_fedids.models.xgb_baseline (scripts/train_centralized.py model=xgboost)"}


def build_model(cfg: Mapping[str, Any], seed: int | None = None) -> nn.Module:
    """Create the model named in cfg.model.name for cfg.data / cfg.data.task.

    Args:
        cfg:  Hydra config (or dict) with `model`, `data`, `paths` and `seed`.
        seed: overrides cfg.seed for weight initialisation.
    """
    name = str(cfg["model"]["name"])
    if name in CENTRALIZED_ONLY:
        raise ValueError(f"model={name} is a centralized baseline, not a PyTorch model, so build_model() "
                         f"does not build it (federated code needs nn.Module). Use {CENTRALIZED_ONLY[name]}.")
    if name not in MODEL_REGISTRY:
        when = f" (planned for {PLANNED[name]})" if name in PLANNED else ""
        raise ValueError(f"Model {name!r} is not implemented yet{when}. Available: {sorted(MODEL_REGISTRY)}")
    dims = dataset_dims(cfg)
    init_seed = int(cfg["seed"] if seed is None else seed)
    # fork_rng: seed only inside this block, then restore the global RNG state.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(init_seed)
        model = MODEL_REGISTRY[name](cfg["model"], dims["input_dim"], dims["num_classes"])
    model.task, model.classes, model.init_seed = dims["task"], dims["classes"], init_seed
    return model
