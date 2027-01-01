"""
flower_demo.py - Step 2: one Flower server and 3 clients talking to each other.

Each round:
  1. the server sends the global model weights to every client,
  2. each client trains for one epoch on its own data,
  3. each client sends back its new weights and its number of training rows,
  4. the server averages the weights (FedAvg) and tests the new global model.

Everything runs on this machine: Flower's simulation starts the clients as Ray
worker processes. The data is SYNTHETIC (data=dummy), so the scores only show
that the pieces are connected. Never report them as results.

Usage (from the project root, venv active):
    python scripts/flower_demo.py
    python scripts/flower_demo.py partition.strategy=dirichlet seed=7

This is a learning demo. The real client and server are fl/client.py and
fl/server.py (Step 3).
"""

from __future__ import annotations

import os

# Must be set before flwr is imported. Flower sends anonymous usage data by default.
os.environ.setdefault("FLWR_TELEMETRY_ENABLED", "0")

import sys

import numpy as np
import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg
from flwr.simulation import run_simulation
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from pq_fedids.data.loader import PROJECT_ROOT, load_partitions
from pq_fedids.evaluation.metrics import evaluate
from pq_fedids.models import build_loss, build_model, get_weights, local_class_weights, set_weights
from pq_fedids.models.training import build_optimizer, train_one_epoch
from pq_fedids.utils.seed import set_seed

NUM_CLIENTS = 3
NUM_ROUNDS = 3


def make_client_app(cfg: DictConfig) -> ClientApp:
    """The code every client runs when a message from the server arrives."""
    app = ClientApp()

    @app.train()
    def train(message: Message, context: Context) -> Message:
        # Flower gives each simulated node a number: 0, 1 or 2.
        client_id = int(context.node_config["partition-id"])
        server_round = int(message.content["config"]["server-round"])
        # Different but repeatable randomness for each client and round.
        seed = cfg.seed + 1000 * server_round + client_id
        set_seed(seed)

        # Simulation shortcut: the dummy data is regenerated here and the client
        # keeps only its own part. A real node would only have its own data.
        clients, _, meta = load_partitions(cfg)
        data = clients[client_id]

        # Start from the global weights, never from this client's own weights.
        model = build_model(cfg)
        set_weights(model, message.content["arrays"].to_numpy_ndarrays())

        weights = local_class_weights(data.y_train, meta["num_classes"], meta["max_class_weight"])
        loss = train_one_epoch(model, data.X_train, data.y_train, build_loss(cfg, weights),
                               build_optimizer(cfg, model), batch_size=cfg.training.batch_size,
                               generator=torch.Generator().manual_seed(seed))

        # The reply holds weights and three numbers. No traffic rows are sent.
        reply = RecordDict({
            "arrays": ArrayRecord.from_numpy_ndarrays(get_weights(model)),
            "metrics": MetricRecord({"num-examples": len(data.y_train),   # FedAvg weighs by this
                                     "train-loss": loss, "client-id": client_id}),
        })
        return Message(content=reply, reply_to=message)

    return app


class LoggingFedAvg(FedAvg):
    """Flower's FedAvg, plus a printout and a check of what the clients sent."""

    def aggregate_train(self, server_round, replies):
        replies = list(replies)
        failed = [r.error.reason for r in replies if r.has_error()]
        # Flower would carry on without the missing clients, so stop here instead.
        if failed or len(replies) != NUM_CLIENTS:
            raise RuntimeError(f"round {server_round}: {len(replies) - len(failed)} of "
                               f"{NUM_CLIENTS} clients replied correctly. Errors: {failed}")

        replies.sort(key=lambda r: r.content["metrics"]["client-id"])   # same order every run
        print(f"\nRound {server_round}")
        for r in replies:
            m = r.content["metrics"]
            size = sum(a.nbytes for a in r.content["arrays"].to_numpy_ndarrays())
            print(f"  client {m['client-id']} -> server: {size:,} bytes of weights | "
                  f"{m['num-examples']} rows | train loss {m['train-loss']:.4f}")

        arrays, metrics = super().aggregate_train(server_round, replies)
        self._check_average(replies, arrays)
        return arrays, metrics

    @staticmethod
    def _check_average(replies, arrays) -> None:
        """Work out sum(n_k / n * w_k) ourselves and compare it with Flower's answer."""
        rows = [r.content["metrics"]["num-examples"] for r in replies]
        updates = [r.content["arrays"].to_numpy_ndarrays() for r in replies]
        for i, got in enumerate(arrays.to_numpy_ndarrays()):
            want = sum(n / sum(rows) * u[i] for n, u in zip(rows, updates))
            if not np.allclose(got, want, atol=1e-6):
                raise RuntimeError(f"weight array {i} is not the weighted average of the clients")


def make_server_app(cfg: DictConfig, scores: dict[int, float]) -> ServerApp:
    """The server: owns the global model and runs the rounds. Fills `scores`."""
    app = ServerApp()

    @app.main()
    def main(grid: Grid, context: Context) -> None:
        set_seed(cfg.seed)
        _, (X_test, y_test), _ = load_partitions(cfg)
        model = build_model(cfg)   # built once; clients receive these weights

        def test_global_model(server_round: int, arrays: ArrayRecord) -> MetricRecord:
            set_weights(model, arrays.to_numpy_ndarrays())
            m = evaluate(model, X_test, y_test)
            scores[server_round] = m["f1_macro"]
            when = "before training" if server_round == 0 else f"after round {server_round}"
            print(f"  global model {when}: accuracy {m['accuracy']:.4f} | "
                  f"macro F1 {m['f1_macro']:.4f}  (synthetic data)")
            return MetricRecord({"accuracy": m["accuracy"], "f1-macro": m["f1_macro"]})

        strategy = LoggingFedAvg(fraction_train=1.0,       # every client, every round
                                 fraction_evaluate=0.0,    # the server does the testing
                                 min_train_nodes=NUM_CLIENTS, min_available_nodes=NUM_CLIENTS)
        strategy.start(grid=grid, initial_arrays=ArrayRecord.from_numpy_ndarrays(get_weights(model)),
                       num_rounds=NUM_ROUNDS, train_config=ConfigRecord({}),
                       evaluate_fn=test_global_model)

    return app


def main() -> None:
    with initialize_config_dir(config_dir=str(PROJECT_ROOT / "configs"), version_base="1.3"):
        cfg = compose("default", overrides=["data=dummy", *sys.argv[1:],
                                            f"partition.num_clients={NUM_CLIENTS}"])
    scores: dict[int, float] = {}
    run_simulation(server_app=make_server_app(cfg, scores), client_app=make_client_app(cfg),
                   num_supernodes=NUM_CLIENTS,
                   backend_config={"client_resources": {"num_cpus": 2, "num_gpus": 0.0}})

    if sorted(scores) != list(range(NUM_ROUNDS + 1)):
        raise SystemExit(f"DEMO FAILED: only rounds {sorted(scores)} were scored, see the log above")
    print(f"\nDEMO OK: {NUM_CLIENTS} clients replied in all {NUM_ROUNDS} rounds, "
          "and every average was checked.")


if __name__ == "__main__":
    main()
