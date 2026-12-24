"""
partition.py - split TRAINING rows across simulated federated clients.

Every function works on row indices (positions in the training split), never on
features or files, so it can be tested in isolation and reused for any dataset.
The global test set is never passed in here: it cannot end up in a client.

Strategies (Project Guide, Section 5 "Splitting data across clients"):
  iid        random equal split (best case)
  dirichlet  label skew: per class, client shares ~ Dirichlet(alpha);
             alpha 0.1 very skewed, 0.5 moderate, 10 close to IID
  domain     one client per domain (UNSW-NB15: a family of services, as a
             proxy for a network segment)
  quantity   client SIZES ~ Dirichlet(quantity_alpha); labels IID per client

Randomness: one numpy Generator per call, created from the run seed, so the
same seed always gives the same partition. Dirichlet draws are repeated with
the same generator until every client has `min_size` rows; the number of
draws is returned so it can be logged.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

STRATEGIES = ("iid", "dirichlet", "domain", "quantity")


# --------------------------------------------------------------------------
# Strategies: each returns one sorted index array per client
# --------------------------------------------------------------------------
def _check(n_rows: int, num_clients: int, min_size: int = 1) -> None:
    if num_clients < 1:
        raise ValueError(f"num_clients must be >= 1, got {num_clients}")
    if n_rows < num_clients * max(min_size, 1):
        raise ValueError(f"{n_rows} rows cannot give {num_clients} clients "
                         f"at least {max(min_size, 1)} rows each")


def iid_partition(n_rows: int, num_clients: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Shuffle all rows and cut them into num_clients (almost) equal parts."""
    _check(n_rows, num_clients)
    return [np.sort(p) for p in np.array_split(rng.permutation(n_rows), num_clients)]


def dirichlet_label_partition(
    labels: Sequence, num_clients: int, alpha: float, rng: np.random.Generator,
    min_size: int = 1, max_tries: int = 1000,
) -> tuple[list[np.ndarray], int]:
    """Label skew. For every class c: draw p_c ~ Dir(alpha, ..., alpha) over the
    clients and give client k a share p_c[k] of class c's rows.

    Small alpha puts most of a class on one client; large alpha approaches IID.
    Redraws (same rng, so still deterministic) until every client has at least
    `min_size` rows. Returns (parts, number_of_draws).
    """
    labels = np.asarray(labels)
    _check(len(labels), num_clients, min_size)
    if alpha <= 0:
        raise ValueError(f"alpha must be > 0, got {alpha}")
    class_rows = [np.flatnonzero(labels == c) for c in np.unique(labels)]

    for attempt in range(1, max_tries + 1):
        chunks: list[list[np.ndarray]] = [[] for _ in range(num_clients)]
        for rows in class_rows:
            rows = rng.permutation(rows)
            shares = rng.dirichlet(np.full(num_clients, alpha))
            cuts = (np.cumsum(shares)[:-1] * len(rows)).astype(int)
            for k, piece in enumerate(np.split(rows, cuts)):
                chunks[k].append(piece)
        parts = [np.sort(np.concatenate(c)) for c in chunks]
        if min(len(p) for p in parts) >= min_size:
            return parts, attempt
    raise RuntimeError(f"Dirichlet(alpha={alpha}) gave a client below {min_size} rows in "
                       f"{max_tries} draws; lower min_client_size or raise alpha")


def quantity_skew_partition(
    n_rows: int, num_clients: int, alpha: float, rng: np.random.Generator,
    min_size: int = 1, max_tries: int = 1000,
) -> tuple[list[np.ndarray], int]:
    """Quantity skew: client shares of ALL rows ~ Dir(alpha); rows are assigned
    at random, so each client's label mix stays close to the global one."""
    _check(n_rows, num_clients, min_size)
    if alpha <= 0:
        raise ValueError(f"alpha must be > 0, got {alpha}")
    for attempt in range(1, max_tries + 1):
        shares = rng.dirichlet(np.full(num_clients, alpha))
        cuts = (np.cumsum(shares)[:-1] * n_rows).astype(int)
        sizes = np.diff(np.concatenate([[0], cuts, [n_rows]]))
        if sizes.min() >= min_size:
            return [np.sort(p) for p in np.split(rng.permutation(n_rows), cuts)], attempt
    raise RuntimeError(f"Quantity skew Dirichlet(alpha={alpha}) gave a client below {min_size} "
                       f"rows in {max_tries} draws; lower min_client_size or raise alpha")


def domain_partition(
    domains: Sequence, groups: Mapping[str, Sequence],
) -> tuple[list[np.ndarray], list[str]]:
    """One client per group of domain values, e.g. {"web": ["http", "ssl"]}.

    Every domain value present in the data must belong to exactly one group,
    so all rows are used and none is used twice. Returns (parts, group_names).
    """
    domains = np.asarray(domains).astype(str)
    lookup: dict[str, int] = {}
    for k, (name, values) in enumerate(groups.items()):
        for v in values:
            if str(v) in lookup:
                raise ValueError(f"Domain value {v!r} is listed in more than one group")
            lookup[str(v)] = k
    unmapped = sorted(set(domains) - set(lookup))
    if unmapped:
        raise ValueError(f"Domain values not assigned to any client group: {unmapped}")
    client_of_row = np.array([lookup[d] for d in domains])
    parts = [np.flatnonzero(client_of_row == k) for k in range(len(groups))]
    empty = [name for name, p in zip(groups, parts) if len(p) == 0]
    if empty:
        raise ValueError(f"Domain groups with no rows: {empty}")
    return parts, [str(g) for g in groups]


# --------------------------------------------------------------------------
# Local validation split inside one client
# --------------------------------------------------------------------------
def local_val_split(
    indices: np.ndarray, strat_labels: Sequence, val_frac: float, rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Split one client's rows into (train, val), stratified by class.

    Per class with n rows: round(val_frac * n) go to val, but never all of
    them, so a class with a single row stays in train. `strat_labels` is
    indexed by position in the full training split.
    """
    if not 0 < val_frac < 1:
        raise ValueError(f"local_val_size must be between 0 and 1, got {val_frac}")
    labels = np.asarray(strat_labels)[indices]
    val_parts = []
    for c in np.unique(labels):
        rows = rng.permutation(indices[labels == c])
        n_val = min(int(np.floor(val_frac * len(rows) + 0.5)), len(rows) - 1)
        val_parts.append(rows[:n_val])
    val = np.concatenate(val_parts) if val_parts else np.array([], dtype=np.int64)
    if len(val) == 0 and len(indices) >= 2:  # tiny client: keep at least one val row
        val = rng.choice(indices, size=1)
    val = np.sort(val).astype(np.int64)
    return np.setdiff1d(indices, val).astype(np.int64), val


# --------------------------------------------------------------------------
# Plan = the full, saveable description of one partition
# --------------------------------------------------------------------------
@dataclass
class PartitionPlan:
    strategy: str
    tag: str                          # e.g. "dirichlet_a0.1"; used in file names
    num_clients: int
    seed: int
    client_names: list[str]
    train_indices: list[np.ndarray]   # positions in the training split
    val_indices: list[np.ndarray]
    params: dict[str, Any] = field(default_factory=dict)
    draws: int = 1                    # Dirichlet draws needed to meet min size

    @property
    def all_indices(self) -> list[np.ndarray]:
        return [np.sort(np.concatenate([t, v])) for t, v in zip(self.train_indices, self.val_indices)]


def strategy_tag(strategy: str, alpha: float | None = None, quantity_alpha: float | None = None,
                 domain_name: str = "service") -> str:
    """Short, file-name-safe name of a strategy and its main parameter."""
    if strategy == "dirichlet":
        return f"dirichlet_a{alpha:g}"
    if strategy == "quantity":
        return f"quantity_a{quantity_alpha:g}"
    if strategy == "domain":
        return f"domain_{domain_name}"
    return strategy


def plan_params(strategy: str, *, alpha: float, quantity_alpha: float, min_size: int, val_frac: float,
                domain_groups: Mapping[str, Sequence] | None = None, domain_name: str = "service") -> dict:
    """The settings that determine a plan (stored with it; a saved plan is only
    reused when these match the current config)."""
    if strategy == "dirichlet":
        p: dict[str, Any] = {"alpha": float(alpha), "min_client_size": int(min_size)}
    elif strategy == "quantity":
        p = {"quantity_alpha": float(quantity_alpha), "min_client_size": int(min_size)}
    elif strategy == "domain":
        p = {"domain": domain_name,
             "groups": {str(k): [str(v) for v in vals] for k, vals in (domain_groups or {}).items()}}
    else:
        p = {}
    return {**p, "local_val_size": float(val_frac)}


def make_partition_plan(
    strategy: str, strat_labels: Sequence, num_clients: int, seed: int, *,
    alpha: float = 0.5, quantity_alpha: float = 0.5, min_size: int = 1, max_tries: int = 1000,
    val_frac: float = 0.1, domains: Sequence | None = None,
    domain_groups: Mapping[str, Sequence] | None = None, domain_name: str = "service",
) -> PartitionPlan:
    """Partition the training rows and make each client's local val split.

    `strat_labels` (one per training row) drive the Dirichlet label skew and
    the stratified local val split. Two independent random streams are
    spawned from `seed`: one for the partition, one for the val splits.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown partition strategy {strategy!r}; choose from {STRATEGIES}")
    part_rng, val_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    n = len(strat_labels)
    draws = 1
    names = [f"client_{k}" for k in range(num_clients)]

    if strategy == "iid":
        parts = iid_partition(n, num_clients, part_rng)
    elif strategy == "dirichlet":
        parts, draws = dirichlet_label_partition(strat_labels, num_clients, alpha, part_rng,
                                                 min_size, max_tries)
    elif strategy == "quantity":
        parts, draws = quantity_skew_partition(n, num_clients, quantity_alpha, part_rng,
                                               min_size, max_tries)
    else:  # domain
        if domains is None or domain_groups is None:
            raise ValueError("domain strategy needs `domains` and `domain_groups`")
        parts, names = domain_partition(domains, domain_groups)
        if len(parts) != num_clients:
            raise ValueError(f"domain strategy defines {len(parts)} clients ({names}) but "
                             f"num_clients={num_clients}; set partition.num_clients={len(parts)}")

    params = plan_params(strategy, alpha=alpha, quantity_alpha=quantity_alpha, min_size=min_size,
                         val_frac=val_frac, domain_groups=domain_groups, domain_name=domain_name)
    splits = [local_val_split(p, strat_labels, val_frac, val_rng) for p in parts]
    return PartitionPlan(
        strategy=strategy,
        tag=strategy_tag(strategy, alpha, quantity_alpha, domain_name),
        num_clients=num_clients, seed=int(seed), client_names=names,
        train_indices=[t for t, _ in splits], val_indices=[v for _, v in splits],
        params=params, draws=draws,
    )


def save_plan(plan: PartitionPlan, path: Path, fingerprint: str) -> None:
    """Save indices + description as .npz (no pickle needed to load)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"strategy": plan.strategy, "tag": plan.tag, "num_clients": plan.num_clients,
            "seed": plan.seed, "client_names": plan.client_names, "params": plan.params,
            "draws": plan.draws, "train_fingerprint": fingerprint}
    arrays = {f"client{k}_train": t for k, t in enumerate(plan.train_indices)}
    arrays |= {f"client{k}_val": v for k, v in enumerate(plan.val_indices)}
    np.savez_compressed(path, meta=np.array(json.dumps(meta)), **arrays)


def load_plan(path: Path) -> tuple[PartitionPlan, str]:
    """Inverse of save_plan. Returns (plan, train_fingerprint)."""
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        k = meta["num_clients"]
        train = [z[f"client{i}_train"] for i in range(k)]
        val = [z[f"client{i}_val"] for i in range(k)]
    plan = PartitionPlan(strategy=meta["strategy"], tag=meta["tag"], num_clients=k, seed=meta["seed"],
                         client_names=meta["client_names"], train_indices=train, val_indices=val,
                         params=meta["params"], draws=meta["draws"])
    return plan, meta["train_fingerprint"]


# --------------------------------------------------------------------------
# Describing a partition
# --------------------------------------------------------------------------
def client_class_counts(parts: Sequence[np.ndarray], labels: Sequence, classes: Sequence,
                        client_names: Sequence[str] | None = None) -> pd.DataFrame:
    """clients x classes table of row counts."""
    labels = np.asarray(labels)
    names = list(client_names) if client_names else [f"client_{k}" for k in range(len(parts))]
    rows = [[int((labels[p] == c).sum()) for c in classes] for p in parts]
    return pd.DataFrame(rows, index=names, columns=[str(c) for c in classes])


def label_skew(counts: pd.DataFrame) -> dict[str, Any]:
    """Total variation distance (TVD) between each client's class mix and the
    pooled mix: 0 = identical, 1 = no class in common. Plus size statistics."""
    global_p = counts.sum(axis=0) / counts.to_numpy().sum()
    client_p = counts.div(counts.sum(axis=1), axis=0)
    tvd = 0.5 * (client_p - global_p).abs().sum(axis=1)
    sizes = counts.sum(axis=1)
    return {
        "tvd_per_client": {k: round(float(v), 4) for k, v in tvd.items()},
        "mean_tvd": round(float(tvd.mean()), 4),
        "max_tvd": round(float(tvd.max()), 4),
        "classes_present_per_client": {k: int(v) for k, v in (counts > 0).sum(axis=1).items()},
        "sizes": {k: int(v) for k, v in sizes.items()},
        "size_min": int(sizes.min()), "size_max": int(sizes.max()),
        "size_cv": round(float(sizes.std(ddof=0) / sizes.mean()), 4),  # 0 = equal sizes
    }
