"""Tests for pq_fedids.data.partition and load_partitions (Phase 4).

Synthetic and dummy tests always run. `real_data` tests check the saved
UNSW-NB15 partitions and are skipped until scripts/preprocess.py and
scripts/make_partitions.py have been run.
"""

import itertools

import numpy as np
import pandas as pd
import pytest
from hydra import compose, initialize_config_dir

from pq_fedids.data.loader import PROJECT_ROOT, _decode_onehot, _fingerprint, load_partitions
from pq_fedids.data.partition import (
    client_class_counts,
    domain_partition,
    label_skew,
    load_plan,
    make_partition_plan,
    save_plan,
)

SEED = 42
CLASSES = [f"c{i}" for i in range(10)]
PROBS = [0.55, 0.17, 0.12, 0.05, 0.05, 0.03, 0.01, 0.01, 0.005, 0.005]
GROUPS = {"g0": ["a"], "g1": ["b", "c"], "g2": ["d"], "g3": ["e"], "g4": ["f"]}
# (strategy, keyword arguments) covering every strategy and alpha.
CASES = [
    ("iid", {}),
    ("dirichlet", {"alpha": 0.1}),
    ("dirichlet", {"alpha": 0.5}),
    ("dirichlet", {"alpha": 10.0}),
    ("quantity", {"quantity_alpha": 0.5}),
    ("domain", {}),
]


@pytest.fixture(scope="module")
def labels() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.choice(CLASSES, size=6000, p=PROBS)


@pytest.fixture(scope="module")
def domains() -> np.ndarray:
    return np.random.default_rng(1).choice(list("abcdef"), size=6000)


def plan_for(strategy, kwargs, labels, domains, seed=SEED):
    return make_partition_plan(strategy, labels, 5, seed, min_size=200, val_frac=0.1,
                               domains=domains, domain_groups=GROUPS, **kwargs)


# ---------------------------------------------------- core properties
@pytest.mark.parametrize("strategy,kwargs", CASES)
def test_no_row_in_two_clients_and_all_rows_used(strategy, kwargs, labels, domains):
    plan = plan_for(strategy, kwargs, labels, domains)
    parts = plan.all_indices
    for a, b in itertools.combinations(parts, 2):
        assert len(np.intersect1d(a, b)) == 0
    for t, v in zip(plan.train_indices, plan.val_indices):   # local train/val disjoint
        assert len(np.intersect1d(t, v)) == 0 and len(v) > 0
    assert np.array_equal(np.sort(np.concatenate(parts)), np.arange(len(labels)))


@pytest.mark.parametrize("strategy,kwargs", CASES)
def test_same_seed_same_partitions(strategy, kwargs, labels, domains):
    a = plan_for(strategy, kwargs, labels, domains, seed=SEED)
    b = plan_for(strategy, kwargs, labels, domains, seed=SEED)
    c = plan_for(strategy, kwargs, labels, domains, seed=SEED + 1)
    assert all(np.array_equal(x, y) for x, y in zip(a.train_indices, b.train_indices))
    assert all(np.array_equal(x, y) for x, y in zip(a.val_indices, b.val_indices))
    # A different seed changes the split (domain membership is fixed, its val split is not).
    assert not all(np.array_equal(x, y) for x, y in zip(a.val_indices, c.val_indices))


@pytest.mark.parametrize("strategy,kwargs", [c for c in CASES if c[0] in ("dirichlet", "quantity")])
def test_minimum_client_size_is_met(strategy, kwargs, labels, domains):
    plan = plan_for(strategy, kwargs, labels, domains)
    assert min(len(p) for p in plan.all_indices) >= 200


def test_smaller_alpha_gives_more_skew(labels, domains):
    """Mean TVD from the pooled class mix, averaged over 5 seeds per alpha."""
    def mean_tvd(alpha):
        vals = []
        for seed in range(5):
            plan = plan_for("dirichlet", {"alpha": alpha}, labels, domains, seed=seed)
            vals.append(label_skew(client_class_counts(plan.all_indices, labels, CLASSES))["mean_tvd"])
        return np.mean(vals)
    t01, t05, t10 = mean_tvd(0.1), mean_tvd(0.5), mean_tvd(10.0)
    iid = label_skew(client_class_counts(plan_for("iid", {}, labels, domains).all_indices,
                                         labels, CLASSES))["mean_tvd"]
    assert t01 > t05 > t10 > iid


def test_quantity_skew_changes_sizes_not_labels(labels, domains):
    q = label_skew(client_class_counts(plan_for("quantity", {"quantity_alpha": 0.5}, labels,
                                                domains).all_indices, labels, CLASSES))
    iid = label_skew(client_class_counts(plan_for("iid", {}, labels, domains).all_indices, labels, CLASSES))
    assert q["size_cv"] > 0.3 > iid["size_cv"]
    assert q["mean_tvd"] < 0.1


def test_impossible_min_size_raises(labels):
    with pytest.raises(RuntimeError, match="below"):
        make_partition_plan("dirichlet", labels, 5, SEED, alpha=0.01, min_size=1150, max_tries=3)


def test_domain_groups_must_cover_each_value_exactly_once():
    with pytest.raises(ValueError, match="not assigned"):
        domain_partition(["a", "b", "z"], {"g0": ["a"], "g1": ["b"]})
    with pytest.raises(ValueError, match="more than one"):
        domain_partition(["a", "b"], {"g0": ["a", "b"], "g1": ["b"]})


def test_saved_plan_round_trip(tmp_path, labels, domains):
    plan = plan_for("dirichlet", {"alpha": 0.5}, labels, domains)
    save_plan(plan, tmp_path / "p.npz", "abc123")
    loaded, fp = load_plan(tmp_path / "p.npz")
    assert fp == "abc123" and loaded.params == plan.params and loaded.draws == plan.draws
    assert all(np.array_equal(a, b) for a, b in zip(plan.train_indices, loaded.train_indices))
    assert all(np.array_equal(a, b) for a, b in zip(plan.val_indices, loaded.val_indices))


# ------------------------------------------------- load_partitions (dummy)
def compose_cfg(*overrides: str):
    with initialize_config_dir(config_dir=str(PROJECT_ROOT / "configs"), version_base="1.3"):
        return compose("default", overrides=list(overrides))


@pytest.mark.parametrize("task,n_classes", [("binary", 2), ("multiclass", 10)])
@pytest.mark.parametrize("strategy", ["iid", "dirichlet", "domain", "quantity"])
def test_dummy_partitions_shapes(task, n_classes, strategy):
    clients, (X_test, y_test), meta = load_partitions(
        compose_cfg("data=dummy", f"data.task={task}", f"partition.strategy={strategy}"))
    assert meta["dummy"] and meta["input_dim"] == 65 and meta["num_classes"] == n_classes
    assert len(clients) == 5 and len(meta["class_weights"]) == n_classes
    for X_tr, y_tr, X_va, y_va in clients:
        assert X_tr.dtype == np.float32 and y_tr.dtype == np.int64 and X_tr.shape[1] == 65
        assert set(np.unique(y_tr)) <= set(range(n_classes))
    assert sum(len(c.y_train) + len(c.y_val) for c in clients) == 6000
    assert X_test.shape == (1500, 65) and y_test.dtype == np.int64


def test_dummy_test_rows_never_in_clients():
    clients, (X_test, _), _ = load_partitions(compose_cfg("data=dummy"))
    test_rows = set(map(bytes, X_test))
    for c in clients:
        assert not test_rows & set(map(bytes, np.vstack([c.X_train, c.X_val])))


# ------------------------------------------------- real UNSW-NB15 output
PROCESSED = PROJECT_ROOT / "data" / "processed" / "unsw_nb15"
real_data = pytest.mark.skipif(not (PROCESSED / "partitions").is_dir(),
                               reason="run scripts/preprocess.py and scripts/make_partitions.py first")
REAL_RUNS = [("iid", []), ("dirichlet", ["partition.dirichlet_alpha=0.1"]),
             ("dirichlet", ["partition.dirichlet_alpha=0.5"]), ("dirichlet", ["partition.dirichlet_alpha=10"]),
             ("domain", []), ("quantity", [])]


@pytest.fixture(scope="module")
def real_train() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / "train.parquet")


@real_data
@pytest.mark.parametrize("strategy,extra", REAL_RUNS)
def test_real_partitions(strategy, extra, real_train):
    cfg = compose_cfg(f"partition.strategy={strategy}", *extra)
    clients, (X_test, _), meta = load_partitions(cfg)
    plan, fp = load_plan(PROJECT_ROOT / meta["partition_file"])
    assert fp == _fingerprint(real_train)                        # indices match current data

    # No training row in two clients, and every training row used.
    parts = plan.all_indices
    for a, b in itertools.combinations(parts, 2):
        assert len(np.intersect1d(a, b)) == 0
    assert np.array_equal(np.sort(np.concatenate(parts)), np.arange(len(real_train)))
    assert sum(len(c.y_train) + len(c.y_val) for c in clients) == len(real_train)

    # Global test rows never appear in any client (compared as model inputs).
    test_rows = set(map(bytes, X_test))
    for c in clients:
        assert not test_rows & set(map(bytes, np.vstack([c.X_train, c.X_val])))

    # Same seed -> identical partition when rebuilt from scratch (in memory).
    strat = real_train["attack_cat"].astype(str).to_numpy()
    domains = _decode_onehot(real_train, "service_") if strategy == "domain" else None
    rebuilt = make_partition_plan(
        strategy, strat, meta["num_clients"], meta["seed"], domains=domains,
        alpha=plan.params.get("alpha", 0.5), quantity_alpha=plan.params.get("quantity_alpha", 0.5),
        min_size=plan.params.get("min_client_size", 1), val_frac=plan.params["local_val_size"],
        domain_groups=plan.params.get("groups"), domain_name=plan.params.get("domain", "service"))
    assert all(np.array_equal(a, b) for a, b in zip(rebuilt.train_indices, plan.train_indices))
    assert all(np.array_equal(a, b) for a, b in zip(rebuilt.val_indices, plan.val_indices))


@real_data
def test_real_smaller_alpha_more_skew():
    tvd = {a: load_partitions(compose_cfg("partition.strategy=dirichlet", f"partition.dirichlet_alpha={a}")
                              ).metadata["skew"]["mean_tvd"] for a in (0.1, 0.5, 10)}
    iid = load_partitions(compose_cfg("partition.strategy=iid")).metadata["skew"]["mean_tvd"]
    assert tvd[0.1] > tvd[0.5] > tvd[10] > iid


@real_data
def test_real_multiclass_targets_and_weights():
    clients, (_, y_test), meta = load_partitions(compose_cfg("data.task=multiclass"))
    assert meta["num_classes"] == 10 and meta["classes"][0] == "Analysis"
    assert set(np.unique(y_test)) == set(range(10))
    assert len(meta["class_weights"]) == 10 and meta["input_dim"] == 65
