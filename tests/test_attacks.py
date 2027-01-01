"""Tests for the simulated attacks (Person B, Step 8). Synthetic data only."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys

import numpy as np
import pytest
from hydra import compose, initialize_config_dir

from pq_fedids.attacks import malicious_clients
from pq_fedids.attacks.label_flipping import flip_labels
from pq_fedids.attacks.model_poisoning import scale_update
from pq_fedids.data.loader import PROJECT_ROOT, load_partitions
from pq_fedids.fl.client import local_train, train_client
from pq_fedids.fl.local_only import run_local_only
from pq_fedids.models import build_model, get_weights


def make_cfg(*overrides: str):
    with initialize_config_dir(config_dir=str(PROJECT_ROOT / "configs"), version_base="1.3"):
        return compose("federated", overrides=["data=dummy", *overrides])


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_who_is_malicious():
    assert malicious_clients(make_cfg(), 10) == []
    for fraction, count in ((0.1, 1), (0.3, 3)):
        cfg = make_cfg("attack=label_flipping", f"attack.fraction={fraction}")
        ids = malicious_clients(cfg, 10)
        assert len(set(ids)) == count and set(ids) <= set(range(10))
        assert ids == malicious_clients(cfg, 10)
    chosen = {tuple(malicious_clients(make_cfg("attack=model_poisoning", f"seed={s}"), 10)) for s in range(42, 52)}
    assert len(chosen) > 1   # not always the same client
    with pytest.raises(ValueError, match="gives 0 malicious"):   # 10% of 5 clients is nobody
        malicious_clients(make_cfg("attack=model_poisoning"), 5)
    with pytest.raises(ValueError, match="honest"):
        malicious_clients(make_cfg("attack=model_poisoning", "attack.fraction=1"), 5)


def test_flipped_labels():
    y = np.array([0, 1, 1, 0])
    assert flip_labels(y, "to_normal", 0, 2).tolist() == [0, 0, 0, 0]
    assert flip_labels(y, "swap", 0, 2).tolist() == [1, 0, 0, 1]
    assert flip_labels(y, "none", 0, 2) is y and y.tolist() == [0, 1, 1, 0]
    ten = np.arange(10)
    assert set(flip_labels(ten, "to_normal", 6, 10)) == {6}
    assert (flip_labels(ten, "swap", 6, 10) != ten).all()
    with pytest.raises(ValueError, match="unknown"):
        flip_labels(y, "other", 0, 2)


def test_scaled_update():
    start, new = [np.array([1, 2], dtype=np.float32)], [np.array([2, 0], dtype=np.float32)]
    assert scale_update(start, new, 10)[0].tolist() == [11, -18]
    assert scale_update(start, new, -1)[0].tolist() == [0, 4]
    assert scale_update(start, new, 10)[0].dtype == np.float32
    assert np.array_equal(scale_update(start, new, 1)[0], new[0])


@pytest.mark.parametrize("task", ["binary", "multiclass"])
def test_only_malicious_clients_change(task):
    base = [f"data.task={task}", "partition.num_clients=10"]
    honest_cfg = make_cfg(*base)
    clients, _, meta = load_partitions(honest_cfg)
    weights = get_weights(build_model(honest_cfg))
    for attack in (["attack=label_flipping"], ["attack=label_flipping", "attack.labels=swap"],
                   ["attack=model_poisoning"]):
        cfg = make_cfg(*base, *attack)
        bad = malicious_clients(cfg, 10)
        good = next(k for k in range(10) if k not in bad)
        for k in (bad[0], good):
            before = clients[k].y_train.copy()
            honest, _ = local_train(honest_cfg, clients[k], meta, weights, 1, k)
            sent, _ = train_client(cfg, clients[k], meta, weights, 1, k)
            assert np.array_equal(clients[k].y_train, before)   # the cached data stays clean
            assert all(np.isfinite(w).all() for w in sent)
            assert all(np.array_equal(a, b) for a, b in zip(honest, sent)) == (k == good)
        if attack[0] == "attack=model_poisoning":
            honest, _ = local_train(honest_cfg, clients[bad[0]], meta, weights, 1, bad[0])
            sent, _ = train_client(cfg, clients[bad[0]], meta, weights, 1, bad[0])
            np.testing.assert_allclose(sent[0] - weights[0], 10 * (honest[0] - weights[0]), atol=1e-5)


def test_local_only_refuses_attacks():
    with pytest.raises(ValueError, match="shares nothing"):
        run_local_only(make_cfg("fl=local_only", "attack=model_poisoning"), [], {}, (None, None))


def test_run_ids_and_table_labels():
    run, cmp = load_script("run_federated"), load_script("compare_federated")
    clean, attacked = make_cfg(), make_cfg("attack=label_flipping")
    ids = {run.config_id(clean), run.config_id(attacked), run.config_id(make_cfg("attack=model_poisoning"))}
    assert len(ids) == 3
    from omegaconf import OmegaConf
    a, b = (OmegaConf.to_container(c, resolve=True) for c in (clean, attacked))
    old = {k: v for k, v in a.items() if k != "attack"}
    assert cmp.experiment(old) == cmp.experiment(a)
    assert cmp.experiment(a)[0] == cmp.experiment(b)[0]   # same table
    assert cmp.experiment(b)[2] == "fedavg + label_flipping fraction=0.3 labels=to_normal scale=1"


def test_attacked_run_passes_the_security_layer(tmp_path):
    """Valid signatures do not make a client honest: nothing is refused."""
    from pq_fedids.pq import keystore
    keystore.main(["--mode", "classical", "--dir", str(tmp_path / "keys"), "server", "client0", "client1", "client2"])
    done = subprocess.run(
        [sys.executable, "scripts/run_federated.py", "data=dummy", "fl.rounds=2", "partition.num_clients=3",
         "attack=model_poisoning", "attack.fraction=0.34", "attack.scale=-10", "pq=classical",
         f"paths.signing_keys={tmp_path / 'keys'}", f"paths.results={tmp_path}", f"hydra.run.dir={tmp_path / 'hydra'}"],
        cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=180)
    assert done.returncode == 0, done.stderr[-3000:]
    folder, = (tmp_path / "runs" / "federated").glob("*/seed42")
    record = json.loads((folder / "run.json").read_text())
    assert len(record["malicious_clients"]) == 1 and record["last_round"]["rejected"] == 0
