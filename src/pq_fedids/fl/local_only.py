"""Local-only training: the lower bound for federated learning (Person B).

Every client starts from the same weights and does the same local training as in
the federated run (same rounds, epochs and seeds), but keeps its own weights
instead of receiving an average. So the only difference to FedAvg is the sharing.

Each client's model is tested on the global test set, and the reported scores
are the plain mean over the clients.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from typing import Any

import numpy as np
from omegaconf import DictConfig

from pq_fedids.evaluation.metrics import SCALAR_KEYS, evaluate
from pq_fedids.fl.client import local_train
from pq_fedids.models import build_model, get_weights, set_weights

log = logging.getLogger(__name__)


def run_local_only(cfg: DictConfig, clients: Sequence, meta: dict[str, Any],
                   test_set: tuple[np.ndarray, np.ndarray]) -> dict[str, Any]:
    """Returns history, test and state_dict in the same form as a federated run."""
    if cfg.fl.rounds < 1:
        raise ValueError(f"fl.rounds must be >= 1, got {cfg.fl.rounds}")
    if cfg.pq != "off":
        raise ValueError("fl=local_only sends nothing, so there is nothing to protect: use pq=off")
    if cfg.attack.name != "none":
        raise ValueError("fl=local_only shares nothing, so an attack cannot spread: use attack=none")
    model = build_model(cfg)
    weights = [get_weights(model) for _ in clients]
    rows = [len(c.y_train) for c in clients]
    history = []
    for r in range(1, cfg.fl.rounds + 1):
        start = time.perf_counter()
        results = [local_train(cfg, c, meta, weights[k], r, k) for k, c in enumerate(clients)]
        weights = [w for w, _ in results]
        loss = float(np.average([value for _, value in results], weights=rows))
        history.append({"round": r, "train_loss": loss, "upload_bytes": 0,
                        "train_seconds": time.perf_counter() - start})
        log.info("round %3d | train loss %.4f | %.1fs", r, loss, history[-1]["train_seconds"])

    scores, states = [], []
    for k, w in enumerate(weights):
        set_weights(model, w)
        scores.append(evaluate(model, *test_set, device=cfg.device))
        states.append({name: tensor.clone() for name, tensor in model.state_dict().items()})
        log.info("client %d alone: test macro F1 %.4f", k, scores[-1]["f1_macro"])
    test = {key: float(np.mean([s[key] for s in scores])) for key in SCALAR_KEYS}
    return {"history": history, "state_dict": states, "test": {**test, "clients": scores}}
