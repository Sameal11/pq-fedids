"""Tests for the federated client, server and run script (Person B, Step 3).

Everything uses synthetic data (data=dummy), so no files are needed.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from flwr.app import ConfigRecord, MetricRecord, RecordDict
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from pq_fedids.data.loader import PROJECT_ROOT, load_partitions
from pq_fedids.evaluation.metrics import compute_metrics, evaluate
from pq_fedids.fl.channel import OpenServer, bytes_to_weights, pack_reply, unpack_reply, weights_to_bytes
from pq_fedids.fl.client import ProximalLoss, client_seed, local_train, local_validate
from pq_fedids.fl.local_only import run_local_only
from pq_fedids.fl.server import make_server_app
from pq_fedids.fl.strategies import CheckedUpdates, build_strategy, scores_from_confusion
from pq_fedids.models import build_model, get_weights, set_weights


def make_cfg(*overrides: str):
    with initialize_config_dir(config_dir=str(PROJECT_ROOT / "configs"), version_base="1.3"):
        return compose("federated", overrides=["data=dummy", *overrides])


@pytest.fixture(scope="module")
def setup():
    cfg = make_cfg()
    clients, _, meta = load_partitions(cfg)
    return cfg, clients, meta, get_weights(build_model(cfg))


# --- update bytes and channel ---------------------------------------------

def test_weights_survive_the_trip_as_bytes(setup):
    weights = setup[3]
    data = weights_to_bytes(weights)
    assert len(data) == 233_736   # the size Person A documented for the binary MLP
    back = bytes_to_weights(data)
    assert all(a.dtype == b.dtype and np.array_equal(a, b) for a, b in zip(weights, back, strict=True))


def test_damaged_and_pickled_bytes_are_refused(setup):
    with pytest.raises(ValueError, match="damaged"):
        bytes_to_weights(weights_to_bytes(setup[3])[:-10])
    with pytest.raises(ValueError, match="damaged"):
        bytes_to_weights(b"not an array")


def test_metrics_travel_exactly_and_damaged_ones_are_refused():
    metrics = {"num-examples": 7, "train-loss": 0.1 + 0.2, "confusion": [1, 2]}
    assert unpack_reply(pack_reply(metrics, b"abc")) == (metrics, b"abc")
    for bad in (b"", b"\x00\x00\x00\x05{", pack_reply([1])):
        with pytest.raises(ValueError, match="damaged"):
            unpack_reply(bad)


# --- client ---------------------------------------------------------------

def test_seeds_are_different_for_every_run_round_and_client():
    seeds = {client_seed(s, r, c) for s in range(42, 47) for r in range(1, 51) for c in range(10)}
    assert len(seeds) == 5 * 50 * 10
    assert client_seed(42, 1, 1) != client_seed(43, 1, 0)


def test_training_is_repeatable_and_leaves_the_global_weights_alone(setup):
    cfg, clients, meta, weights = setup
    before = [w.copy() for w in weights]
    first, loss = local_train(cfg, clients[0], meta, weights, 1, 0)
    again, _ = local_train(cfg, clients[0], meta, weights, 1, 0)
    other_round, _ = local_train(cfg, clients[0], meta, weights, 2, 0)
    assert np.isfinite(loss)
    assert all(np.array_equal(a, b) for a, b in zip(first, again))
    assert not np.array_equal(first[0], other_round[0])
    assert not np.array_equal(first[0], weights[0])
    assert all(np.array_equal(a, b) for a, b in zip(weights, before))


def test_more_local_epochs_train_further(setup):
    _, clients, meta, weights = setup
    _, one = local_train(make_cfg("fl.local_epochs=1"), clients[0], meta, weights, 1, 0)
    _, three = local_train(make_cfg("fl.local_epochs=3"), clients[0], meta, weights, 1, 0)
    assert three < one
    with pytest.raises(ValueError, match="local_epochs"):
        local_train(make_cfg("fl.local_epochs=0"), clients[0], meta, weights, 1, 0)


# --- FedProx --------------------------------------------------------------

def test_penalty_gradient_matches_the_formula():
    model = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.constant_(model.weight, 1.0)
    loss_fn = ProximalLoss(torch.nn.MSELoss(), model, mu=0.5)   # global weight = 1
    torch.nn.init.constant_(model.weight, 3.0)                  # local weight = 3
    x, y = torch.tensor([[1.0]]), torch.tensor([[2.0]])
    loss = loss_fn(model(x), y)
    loss.backward()
    assert loss.item() == 1.0                 # (3 - 2)^2, without the penalty
    assert model.weight.grad.item() == 3.0    # 2 * (3 - 2) + 0.5 * (3 - 1)


def test_mu_zero_is_exactly_fedavg_and_larger_mu_stays_closer(setup):
    _, clients, meta, weights = setup

    def train(*overrides):
        new, _ = local_train(make_cfg("fl.local_epochs=3", *overrides), clients[0], meta, weights, 1, 0)
        return new, sum(float(((a - b) ** 2).sum()) for a, b in zip(new, weights))

    fedavg, far = train("fl=fedavg")
    zero, _ = train("fl=fedprox", "fl.mu=0")
    _, near = train("fl=fedprox", "fl.mu=0.1")
    _, nearest = train("fl=fedprox", "fl.mu=1")
    assert all(np.array_equal(a, b) for a, b in zip(fedavg, zero))
    assert nearest < near < far
    with pytest.raises(ValueError, match="mu"):
        train("fl=fedprox", "fl.mu=-1")


# --- validation scores ----------------------------------------------------

@pytest.mark.parametrize("task", ["binary", "multiclass"])
def test_summed_client_matrices_give_the_pooled_scores(task):
    cfg = make_cfg(f"data.task={task}", "partition.strategy=dirichlet")
    clients, _, meta = load_partitions(cfg)
    weights = get_weights(build_model(cfg))
    matrix = sum(local_validate(cfg, c, weights) for c in clients)
    got = scores_from_confusion(matrix, meta["classes"])

    model = build_model(cfg)   # same seed, so the same weights
    from pq_fedids.models.training import predict_proba
    X, y = np.concatenate([c.X_val for c in clients]), np.concatenate([c.y_val for c in clients])
    want = compute_metrics(y, predict_proba(model, X), meta["classes"])
    for key in ("accuracy", "f1_macro", "fpr"):
        assert got[key] == pytest.approx(want[key])


# --- server checks --------------------------------------------------------

def reply(client_id: int, weights, rows: int = 1):
    payload = pack_reply({"num-examples": rows, "train-loss": 1.0}, weights_to_bytes(weights))
    content = RecordDict({"reply": ConfigRecord({"envelope": payload}),
                          "info": MetricRecord({"client-id": client_id, "security-seconds": 0.0})})
    return SimpleNamespace(content=content, has_error=lambda: False)


def make_strategy(num_clients: int) -> CheckedUpdates:
    s = build_strategy(make_cfg(), num_clients)
    s.setup(OpenServer(), num_clients, [(2,)], ["normal", "attack"])
    s._started = 0.0
    return s


def vec(*values):
    return [np.array(values, dtype=np.float32)]


def test_average_is_weighted_by_rows():
    # (1 * [0, 4] + 3 * [4, 8]) / 4 = [3, 7]. Replies arrive out of order on purpose.
    arrays, _ = make_strategy(2).aggregate_train(1, [reply(1, vec(4, 8), 3), reply(0, vec(0, 4), 1)])
    np.testing.assert_allclose(arrays.to_numpy_ndarrays()[0], [3, 7])


@pytest.mark.parametrize("replies, message", [
    ([reply(0, vec(1, 1))], "expected clients"),                              # one is missing
    ([reply(0, vec(1, 1)), reply(0, vec(1, 1))], "expected clients"),         # one answered twice
    ([reply(0, vec(1, 1)), reply(1, vec(1, np.nan))], "client 1: .*NaN"),
    ([reply(0, vec(1, 1)), reply(1, vec(1, 1, 1))], "client 1: .*shapes"),
    ([reply(0, vec(1, 1)), SimpleNamespace(has_error=lambda: True, error=SimpleNamespace(reason="boom"))],
     "failed.*boom"),
])
def test_bad_replies_stop_the_run(replies, message):
    with pytest.raises(RuntimeError, match=message):
        make_strategy(2).aggregate_train(1, replies)


def test_unknown_settings_are_refused():
    with pytest.raises(NotImplementedError):
        make_server_app(make_cfg("fl.name=other"), 5, (None, None), {})
    with pytest.raises(ValueError, match="rounds"):
        make_server_app(make_cfg("fl.rounds=0"), 5, (None, None), {})


# --- local-only lower bound ------------------------------------------------

def test_local_only_never_mixes_clients():
    cfg = make_cfg("fl=local_only", "fl.rounds=2", "partition.strategy=dirichlet")
    clients, (X, y), meta = load_partitions(cfg)
    out = run_local_only(cfg, clients, meta, (X, y))

    # Client 1 by hand: train twice in a row on its own data, nothing else.
    weights = get_weights(build_model(cfg))
    for server_round in (1, 2):
        weights, _ = local_train(cfg, clients[1], meta, weights, server_round, 1)
    model = build_model(cfg)
    set_weights(model, weights)
    assert out["test"]["clients"][1]["f1_macro"] == evaluate(model, X, y)["f1_macro"]
    scores = [c["f1_macro"] for c in out["test"]["clients"]]
    assert len(scores) == len(clients) and out["test"]["f1_macro"] == pytest.approx(np.mean(scores))
    assert [h["upload_bytes"] for h in out["history"]] == [0, 0]


# --- comparison table ------------------------------------------------------

def fake_run(root, fl: str, seed: int, f1: float, *overrides: str):
    cfg = make_cfg(f"fl={fl}", f"seed={seed}", *overrides)
    folder = root / "runs" / "federated" / f"{fl}{''.join(overrides)}" / f"seed{seed}"
    folder.mkdir(parents=True)
    OmegaConf.save(cfg, folder / "config.yaml", resolve=True)
    (folder / "run.json").write_text(json.dumps({"seed": seed, "synthetic_data": True,
                                                 "last_round": {} if fl == "local_only" else {"val_f1_macro": f1},
                                                 "test": {"f1_macro": f1, "fpr": 0.1, "recall_attack": 0.9}}))


def test_comparison_groups_only_comparable_runs(tmp_path):
    spec = importlib.util.spec_from_file_location("cmp", PROJECT_ROOT / "scripts" / "compare_federated.py")
    cmp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cmp)
    for seed, f1 in ((42, 0.8), (43, 0.9)):
        fake_run(tmp_path, "fedavg", seed, f1)
    fake_run(tmp_path, "local_only", 42, 0.5)
    fake_run(tmp_path, "fedavg", 42, 0.1, "partition.strategy=dirichlet")   # other data split
    fake_run(tmp_path, "fedavg", 42, 0.2, "fl.rounds=3")                    # less training
    text = cmp.report(cmp.load_runs(tmp_path / "runs" / "federated"), centralized_f1=0.95)
    assert text.count("## ") == 3
    assert "| fedavg | 50 x 1 | 2 | 0.8500 ± 0.0707 | 0.8500 ± 0.0707 | -10.0 |" in text
    assert "| local_only | 50 x 1 | 1 | n/a | 0.5000 |" in text
    assert "SYNTHETIC" in text and "fewer than 5 seeds" in text and "different seeds" in text


# --- the whole thing ------------------------------------------------------

def test_full_run_saves_its_results(tmp_path):
    done = subprocess.run(
        [sys.executable, "scripts/run_federated.py", "data=dummy", "fl.rounds=2",
         "partition.num_clients=3", f"paths.results={tmp_path}", f"hydra.run.dir={tmp_path / 'hydra'}"],
        cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=180)
    assert done.returncode == 0, done.stderr[-3000:]
    folder, = (tmp_path / "runs" / "federated").glob("*/seed42")
    history = pd.read_csv(folder / "history.csv")
    assert list(history["round"]) == [1, 2]
    assert (history["upload_bytes"] == 3 * 233_736).all()
    record = json.loads((folder / "run.json").read_text())
    assert record["synthetic_data"] is True and record["num_clients"] == 3
    assert (folder / "model.pt").exists() and (folder / "test_metrics.json").exists()
