"""Flower server (Person B).

Sends the global model to the clients, lets a strategy (strategies.py) check and
combine their updates, and tests the final model on the global test set.

Progress is followed on the clients' validation rows. The test set is used once,
after the last round, so it cannot influence any choice.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from flwr.app import ArrayRecord, Context
from flwr.serverapp import Grid, ServerApp
from omegaconf import DictConfig

from pq_fedids.evaluation.metrics import evaluate
from pq_fedids.fl.channel import ServerChannel, build_server_channel
from pq_fedids.fl.strategies import CheckedUpdates, build_strategy
from pq_fedids.models import build_model, get_weights, set_weights
from pq_fedids.utils.seed import set_seed


def serve(cfg: DictConfig, grid: Grid, strategy: CheckedUpdates, channel: ServerChannel, num_clients: int,
          test_set: tuple[np.ndarray, np.ndarray], outcome: dict[str, Any]) -> None:
    """All rounds of one run. Fills `outcome` with history, final weights and test metrics."""
    set_seed(cfg.seed)
    model = build_model(cfg)   # built once; every client starts from these weights
    weights = get_weights(model)
    strategy.setup(channel, num_clients, [w.shape for w in weights], model.classes)
    result = strategy.start(grid=grid, initial_arrays=ArrayRecord.from_numpy_ndarrays(weights),
                            num_rounds=cfg.fl.rounds)
    set_weights(model, result.arrays.to_numpy_ndarrays())
    outcome.update(history=strategy.history, weights=get_weights(model), state_dict=model.state_dict(),
                   test=evaluate(model, *test_set, device=cfg.device))


def make_server_app(cfg: DictConfig, num_clients: int, test_set: tuple[np.ndarray, np.ndarray],
                    outcome: dict[str, Any]) -> ServerApp:
    """The server app. Wrong settings and missing keys fail here, before anything starts."""
    if cfg.fl.rounds < 1:
        raise ValueError(f"fl.rounds must be >= 1, got {cfg.fl.rounds}")
    strategy = build_strategy(cfg, num_clients)
    channel = build_server_channel(cfg, num_clients)
    app = ServerApp()

    @app.main()
    def main(grid: Grid, context: Context) -> None:
        serve(cfg, grid, strategy, channel, num_clients, test_set, outcome)

    return app
