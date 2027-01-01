"""Attacks by malicious clients, simulated to test our own system (Person B).

A malicious client is a registered one: it has valid keys, so the security layer
accepts its messages. cfg.attack says how many there are and what they do:
wrong labels (label_flipping.py), a scaled update (model_poisoning.py), or both.
"""

from __future__ import annotations

import numpy as np
from omegaconf import DictConfig


def malicious_clients(cfg: DictConfig, num_clients: int) -> list[int]:
    """Ids of the malicious clients. Drawn from the run seed, so repeatable.

    The server never uses this: it must not know who is malicious.
    """
    if cfg.attack.name == "none":
        return []
    count = round(cfg.attack.fraction * num_clients)
    if not 1 <= count < num_clients:
        raise ValueError(f"attack.fraction={cfg.attack.fraction} of {num_clients} clients gives {count} "
                         f"malicious clients, need at least 1 and at least one honest client")
    rng = np.random.default_rng([cfg.seed, 8])   # 8: a random stream of its own
    return sorted(int(k) for k in rng.choice(num_clients, size=count, replace=False))
