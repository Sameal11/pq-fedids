"""Flower client (Person B).

One client is one network node. Each round it receives the global weights,
trains on its own data and returns the updated weights. Raw data never leaves it.

local_train and local_validate hold the logic and need no Flower, so they are
easy to test. make_client_app connects them to Flower messages.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any

import numpy as np
import torch
from flwr.app import ConfigRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp
from omegaconf import DictConfig, OmegaConf

from pq_fedids.attacks import malicious_clients
from pq_fedids.attacks.label_flipping import flip_labels
from pq_fedids.attacks.model_poisoning import scale_update
from pq_fedids.data.loader import load_partitions
from pq_fedids.evaluation.metrics import find_normal_index
from pq_fedids.fl.channel import (build_client_channel, bytes_to_weights, pack_reply, train_step,
                                 validate_step, weights_to_bytes)
from pq_fedids.models import build_loss, build_model, get_weights, local_class_weights, set_weights
from pq_fedids.models.training import build_optimizer, predict_logits, resolve_device, train_one_epoch
from pq_fedids.utils.seed import set_seed


def client_seed(seed: int, server_round: int, client_id: int) -> int:
    """A separate, repeatable random seed for each (run seed, round, client).

    Simply adding the numbers would give seed 42 / client 1 and seed 43 / client 0
    the same randomness, so runs with different seeds would not be independent.
    """
    return int(np.random.SeedSequence([seed, server_round, client_id]).generate_state(1)[0])


@lru_cache(maxsize=1)
def _partitions(cfg_yaml: str):
    clients, _, meta = load_partitions(OmegaConf.create(cfg_yaml))
    return clients, meta


def load_client(cfg: DictConfig, client_id: int):
    """This client's data, and meta. Do not change the arrays: they are cached.

    Simulation shortcut: the process loads the whole partition and keeps one
    part. A real node would hold only its own data.
    """
    clients, meta = _partitions(OmegaConf.to_yaml(cfg, resolve=True))
    return clients[client_id], meta


class ProximalLoss(torch.nn.Module):
    """FedProx: loss + mu/2 * ||w - w_global||^2, for the model's current weights.

    Only the gradient gets the penalty. The returned value stays the plain loss,
    so training losses can be compared between FedAvg and FedProx.
    """

    def __init__(self, loss_fn: torch.nn.Module, model: torch.nn.Module, mu: float) -> None:
        super().__init__()
        if mu < 0:
            raise ValueError(f"fl.mu must be >= 0, got {mu}")
        self.loss_fn, self.mu = loss_fn, mu
        self.weights = list(model.parameters())
        self.global_weights = [w.detach().clone() for w in self.weights]

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        distance = sum(((w - g) ** 2).sum() for w, g in zip(self.weights, self.global_weights))
        penalty = self.mu / 2 * distance
        return self.loss_fn(logits, target) + (penalty - penalty.detach())


def local_train(cfg: DictConfig, data, meta: dict[str, Any], weights: Sequence[np.ndarray],
                server_round: int, client_id: int) -> tuple[list[np.ndarray], float]:
    """Train from the global weights. Returns (new weights, loss of the last epoch).

    The optimizer starts fresh every round, because the weights were replaced.
    """
    epochs = int(cfg.fl.local_epochs)
    if epochs < 1:
        raise ValueError(f"fl.local_epochs must be >= 1, got {epochs}")
    seed = client_seed(cfg.seed, server_round, client_id)
    set_seed(seed)   # dropout
    shuffle = torch.Generator().manual_seed(seed)

    model = build_model(cfg).to(resolve_device(cfg.device))
    set_weights(model, weights)
    # Class weights come from this client's own labels, never from the pooled ones.
    loss_fn = build_loss(cfg, local_class_weights(data.y_train, meta["num_classes"],
                                                  meta["max_class_weight"]))
    if cfg.fl.name == "fedprox":
        loss_fn = ProximalLoss(loss_fn, model, float(cfg.fl.mu))
    optimizer = build_optimizer(cfg, model)
    for _ in range(epochs):
        loss = train_one_epoch(model, data.X_train, data.y_train, loss_fn, optimizer,
                               batch_size=cfg.training.batch_size, device=cfg.device,
                               generator=shuffle)
    return get_weights(model.cpu()), loss


def train_client(cfg: DictConfig, data, meta: dict[str, Any], weights: Sequence[np.ndarray],
                 server_round: int, client_id: int) -> tuple[list[np.ndarray], float]:
    """local_train, and what cfg.attack does if this client is a malicious one."""
    if client_id not in malicious_clients(cfg, meta["num_clients"]):
        return local_train(cfg, data, meta, weights, server_round, client_id)
    wrong = flip_labels(data.y_train, cfg.attack.labels, find_normal_index(meta["classes"]), meta["num_classes"])
    new, loss = local_train(cfg, data._replace(y_train=wrong), meta, weights, server_round, client_id)
    return scale_update(weights, new, float(cfg.attack.scale)), loss


def local_validate(cfg: DictConfig, data, weights: Sequence[np.ndarray]) -> np.ndarray:
    """Confusion matrix [true][predicted] of the global model on local validation rows."""
    model = build_model(cfg)
    set_weights(model, weights)
    predicted = predict_logits(model, data.X_val, device=cfg.device).argmax(1).numpy()
    matrix = np.zeros((model.num_classes, model.num_classes), dtype=np.int64)
    np.add.at(matrix, (data.y_val, predicted), 1)
    return matrix


def answer(message: Message, context: Context, cfg: DictConfig, step: int,
           work: Callable[[int, list[np.ndarray]], tuple[dict[str, Any], bytes]]) -> Message:
    """Open the server's offer, do the work and send the result back sealed.

    `work` gets the client id and the global weights, and returns metrics and an
    update. client-id and security-seconds travel outside the envelope: the first
    is only a hint for error messages, the second only a measurement.
    """
    client_id = int(context.node_config["partition-id"])
    start = time.perf_counter()
    channel = build_client_channel(cfg, client_id)
    state = context.state   # Flower keeps this per client between messages
    last_step = int(state["security"]["last-step"]) if "security" in state else 0
    model = channel.accept(message.content["offer"]["bytes"], step, last_step)
    seconds = time.perf_counter() - start

    payload = pack_reply(*work(client_id, bytes_to_weights(model)))

    start = time.perf_counter()
    envelope = channel.seal(payload, step)
    seconds += time.perf_counter() - start
    # Remembered only now: a forged step number fails in seal() and changes nothing.
    state["security"] = ConfigRecord({"last-step": step})
    return Message(reply_to=message, content=RecordDict({
        "reply": ConfigRecord({"envelope": envelope}),
        "info": MetricRecord({"client-id": client_id, "security-seconds": seconds})}))


def make_client_app(cfg: DictConfig) -> ClientApp:
    app = ClientApp()

    @app.train()
    def train(message: Message, context: Context) -> Message:
        server_round = int(message.content["config"]["server-round"])

        def work(client_id, weights):
            data, meta = load_client(cfg, client_id)
            new, loss = train_client(cfg, data, meta, weights, server_round, client_id)
            return {"num-examples": len(data.y_train), "train-loss": loss}, weights_to_bytes(new)

        return answer(message, context, cfg, train_step(server_round), work)

    @app.evaluate()
    def validate(message: Message, context: Context) -> Message:
        server_round = int(message.content["config"]["server-round"])

        def work(client_id, weights):
            # The server adds up these matrices, so its scores cover all validation
            # rows exactly. The cost: it learns this client's validation class counts.
            data, _ = load_client(cfg, client_id)
            matrix = local_validate(cfg, data, weights)
            return {"num-examples": len(data.y_val), "confusion": matrix.flatten().tolist()}, b""

        return answer(message, context, cfg, validate_step(server_round), work)

    return app
