"""Aggregation strategies (Person B): how the server combines client updates.

FedAvg averages the client weights, weighted by each client's number of training
rows: w = sum(n_k / n * w_k). FedProx averages in the same way; its penalty is part
of the clients' training (ProximalLoss in client.py). CheckedUpdates adds the security
layer and our checks in front of any Flower strategy, including the
robust ones in robust_aggregation.py.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from typing import Any

import numpy as np
from flwr.app import ArrayRecord, ConfigRecord, MetricRecord
from flwr.serverapp.strategy import FedAvg
from omegaconf import DictConfig

from pq_fedids.evaluation.metrics import find_normal_index
from pq_fedids.fl.channel import (ServerChannel, bytes_to_weights, pack_reply, train_step, unpack_reply,
                                  validate_step, weights_to_bytes)
from pq_fedids.fl.robust_aggregation import ROBUST, robust_settings
from pq_fedids.pq.envelope import SecurityError

log = logging.getLogger(__name__)


def scores_from_confusion(matrix: np.ndarray, classes: Sequence[str]) -> dict[str, float]:
    """Accuracy, macro F1 (over classes that have rows) and false alarm rate."""
    correct, actual, predicted = np.diag(matrix), matrix.sum(axis=1), matrix.sum(axis=0)
    present = actual > 0
    f1 = 2 * correct[present] / (actual + predicted)[present]
    normal = find_normal_index(classes)
    fpr = float("nan")
    if normal is not None and actual[normal] > 0:
        fpr = float(1 - matrix[normal, normal] / actual[normal])
    return {"accuracy": float(correct.sum() / matrix.sum()), "f1_macro": float(f1.mean()), "fpr": fpr}


def check_replies(replies: Sequence, num_clients: int, server_round: int) -> list:
    """Every client must answer exactly once.

    Flower itself would average whoever answered, and the results would quietly
    come from fewer clients.
    """
    errors = [str(r.error.reason) for r in replies if r.has_error()]
    if errors:
        raise RuntimeError(f"round {server_round}: {len(errors)} client(s) failed. First error: {errors[0]}")
    ids = sorted(int(r.content["info"]["client-id"]) for r in replies)
    if ids != list(range(num_clients)):
        raise RuntimeError(f"round {server_round}: expected clients 0 to {num_clients - 1}, got {ids}")
    return list(replies)


def check_weights(weights: Sequence[np.ndarray], shapes: Sequence[tuple[int, ...]]) -> None:
    """Refuse weights that do not fit the model."""
    if [w.shape for w in weights] != list(shapes):
        raise ValueError(f"update has shapes {[w.shape for w in weights]}, expected {list(shapes)}")
    if not all(np.isfinite(w).all() for w in weights):
        raise ValueError("update contains NaN or infinite weights")


class CheckedUpdates:
    """Put in front of any Flower strategy: protects what is sent, opens and checks
    the replies, then lets that strategy aggregate them as usual.

    A reply that fails the security check is left out of the round (agreed with
    Person C), with a warning and a count in the history. Any other problem stops
    the run. Keeps one history row per round.
    """

    def setup(self, channel: ServerChannel, num_clients: int, shapes: Sequence[tuple[int, ...]],
              classes: Sequence[str]) -> None:
        self.channel, self.num_clients = channel, num_clients
        self.shapes, self.classes = list(shapes), list(classes)
        self.history: list[dict[str, Any]] = []
        self._reset_costs()

    def _reset_costs(self) -> None:
        self._costs = {"security_bytes": 0, "server_security_seconds": 0.0,
                       "client_security_seconds": 0.0, "rejected": 0}

    def _send(self, messages, arrays, step: int) -> list:
        """Replace Flower's plain weights by the offer."""
        model = weights_to_bytes(arrays.to_numpy_ndarrays())
        start = time.perf_counter()
        offer = self.channel.offer(step, model)
        self._costs["server_security_seconds"] += time.perf_counter() - start
        messages = list(messages)
        self._costs["security_bytes"] += (len(offer) - len(model)) * len(messages)
        for m in messages:
            if self.arrayrecord_key in m.content:   # Flower may share one content between messages
                del m.content[self.arrayrecord_key]
            m.content["offer"] = ConfigRecord({"bytes": offer})
        return messages

    def _receive(self, server_round: int, replies) -> list[tuple[int, Any, dict[str, Any], bytes]]:
        """(client id, message, metrics, update) of every accepted reply, ordered by client id."""
        accepted = []
        for r in check_replies(list(replies), self.num_clients, server_round):
            claimed, envelope = int(r.content["info"]["client-id"]), r.content["reply"]["envelope"]
            self._costs["client_security_seconds"] += r.content["info"]["security-seconds"]
            start = time.perf_counter()
            try:
                client_id, payload = self.channel.open(envelope, claimed)
            except SecurityError as err:
                log.warning("round %d: reply of client %d refused and left out: %s", server_round, claimed, err)
                self._costs["rejected"] += 1
                continue
            finally:
                self._costs["server_security_seconds"] += time.perf_counter() - start
            self._costs["security_bytes"] += len(envelope) - len(payload)
            try:
                accepted.append((client_id, r, *unpack_reply(payload)))
            except ValueError as err:
                raise RuntimeError(f"round {server_round}, client {client_id}: {err}") from err
        if not accepted:
            raise RuntimeError(f"round {server_round}: no reply passed the security check")
        # A fixed order also makes the floating point sums, and so the run, repeatable.
        return sorted(accepted, key=lambda a: a[0])

    def configure_train(self, server_round, arrays, config, grid):
        self._started = time.perf_counter()
        self._reset_costs()
        return self._send(super().configure_train(server_round, arrays, config, grid), arrays,
                          train_step(server_round))

    def configure_evaluate(self, server_round, arrays, config, grid):
        return self._send(super().configure_evaluate(server_round, arrays, config, grid), arrays,
                          validate_step(server_round))

    def aggregate_train(self, server_round, replies):
        messages, upload = [], 0
        for client_id, r, metrics, update in self._receive(server_round, replies):
            # What the update costs on the wire: the weights and their protection.
            upload += len(r.content["reply"]["envelope"]) - len(pack_reply(metrics))
            try:
                weights = bytes_to_weights(update)
                check_weights(weights, self.shapes)
            except ValueError as err:
                raise RuntimeError(f"round {server_round}, client {client_id}: {err}") from err
            # Flower's strategies expect exactly these two records.
            for key in list(r.content):
                del r.content[key]
            r.content["arrays"] = ArrayRecord.from_numpy_ndarrays(weights)
            r.content["metrics"] = MetricRecord(metrics)
            messages.append(r)
        arrays, metrics = super().aggregate_train(server_round, messages)
        self.history.append({"round": server_round, "train_loss": float(metrics["train-loss"]),
                             "upload_bytes": upload,
                             "train_seconds": time.perf_counter() - self._started})
        return arrays, metrics

    def aggregate_evaluate(self, server_round, replies):
        k = len(self.classes)
        matrix = sum(np.array(metrics["confusion"], dtype=np.int64)
                     for _, _, metrics, _ in self._receive(server_round, replies))
        scores = scores_from_confusion(matrix.reshape(k, k), self.classes)
        row = self.history[-1]
        row.update({f"val_{name}": value for name, value in scores.items()}, **self._costs)
        log.info("round %3d | train loss %.4f | val macro F1 %.4f | val FPR %.4f | %.1fs", server_round,
                 row["train_loss"], row["val_f1_macro"], row["val_fpr"], row["train_seconds"])
        return MetricRecord(scores)


PLAIN = {"fedavg": FedAvg, "fedprox": FedAvg}


def build_strategy(cfg: DictConfig, num_clients: int) -> CheckedUpdates:
    """The strategy named in cfg.fl.name. Every client takes part in every round."""
    name = cfg.fl.name
    if name not in PLAIN | ROBUST:
        raise NotImplementedError(f"fl={name!r} is not available, choose from {list(PLAIN | ROBUST)}")
    base = (PLAIN | ROBUST)[name]
    extra = robust_settings(cfg, num_clients) if name in ROBUST else {}
    return type(f"Checked{base.__name__}", (CheckedUpdates, base), {})(
        fraction_train=1.0, fraction_evaluate=1.0, min_train_nodes=num_clients,
        min_evaluate_nodes=num_clients, min_available_nodes=num_clients, **extra)
