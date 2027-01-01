"""Robust aggregation: median, trimmed mean, Krum and norm clipping (Person B).

These limit the effect of malicious clients on the global model. The server does
not know who is malicious. It only assumes an upper limit, cfg.fl.max_malicious
(f below, n = number of clients).

    median        middle value of every weight                      f < n/2
    trimmed_mean  drops the f lowest and f highest values, then averages   f < n/2
    krum          keeps the update(s) closest to their neighbours    n > 2f + 2
    norm_clipping shortens long updates to the median length, then FedAvg  f < n/2

The first three are Flower's own implementations. Median and trimmed mean ignore
the number of rows; the others use it, and a malicious client could lie about it.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from flwr.app import ArrayRecord
from flwr.serverapp.strategy import FedAvg, FedMedian, FedTrimmedAvg, MultiKrum
from omegaconf import DictConfig


def clip_updates(global_weights: Sequence[np.ndarray],
                 updates: Sequence[Sequence[np.ndarray]]) -> list[list[np.ndarray]]:
    """Shorten every update (w - w_global) that is longer than the median length."""
    lengths = [np.sqrt(sum(float(((w - g).astype(np.float64) ** 2).sum())
                           for w, g in zip(u, global_weights, strict=True))) for u in updates]
    limit = float(np.median(lengths))
    return [list(u) if length <= limit else
            [(g + (w - g) * (limit / length)).astype(w.dtype) for w, g in zip(u, global_weights, strict=True)]
            for u, length in zip(updates, lengths)]


class NormClipping(FedAvg):
    """FedAvg on clipped updates."""

    def configure_train(self, server_round, arrays, config, grid):
        self._global = arrays.to_numpy_ndarrays()
        return super().configure_train(server_round, arrays, config, grid)

    def aggregate_train(self, server_round, replies):
        replies = list(replies)
        clipped = clip_updates(self._global, [r.content["arrays"].to_numpy_ndarrays() for r in replies])
        for r, weights in zip(replies, clipped):
            r.content["arrays"] = ArrayRecord.from_numpy_ndarrays(weights)
        return super().aggregate_train(server_round, replies)


ROBUST = {"median": FedMedian, "trimmed_mean": FedTrimmedAvg, "krum": MultiKrum, "norm_clipping": NormClipping}


def robust_settings(cfg: DictConfig, num_clients: int) -> dict[str, float | int]:
    """Extra constructor arguments, after checking that f is possible with n clients."""
    f, n, name = int(cfg.fl.max_malicious), num_clients, cfg.fl.name
    if f < 0 or (2 * f + 2 >= n if name == "krum" else 2 * f >= n):
        rule = "more than 2 * f + 2" if name == "krum" else "more than 2 * f"
        raise ValueError(f"fl={name} with fl.max_malicious={f} needs {rule} clients, got {n}")
    if name == "trimmed_mean":
        # Flower cuts int(beta * n) values on each side. The extra quarter makes
        # that exactly f, without rounding surprises, and keeps beta below one half.
        return {"beta": (f + 0.25) / n if f else 0.0}
    if name == "krum":
        select = int(cfg.fl.select)
        if not 1 <= select <= n - f:
            raise ValueError(f"fl.select must be 1 to {n - f} (clients minus fl.max_malicious), got {select}")
        return {"num_malicious_nodes": f, "num_nodes_to_select": select}
    return {}
