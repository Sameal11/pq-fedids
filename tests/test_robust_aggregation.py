"""Tests for robust aggregation and the experiment runner (Person B, Step 9)."""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from flwr.app import ArrayRecord, ConfigRecord, MetricRecord, RecordDict
from hydra import compose, initialize_config_dir

from pq_fedids.data.loader import PROJECT_ROOT
from pq_fedids.fl.channel import OpenServer, pack_reply, weights_to_bytes
from pq_fedids.fl.robust_aggregation import clip_updates
from pq_fedids.fl.strategies import build_strategy

DEFENCES = ["median", "trimmed_mean", "krum", "norm_clipping"]


def make_cfg(*overrides: str):
    with initialize_config_dir(config_dir=str(PROJECT_ROOT / "configs"), version_base="1.3"):
        return compose("federated", overrides=["data=dummy", *overrides])


def aggregate(values, *overrides: str, rows=None) -> np.ndarray:
    """One round with one 2-value 'model' per client, starting from [0, 0]."""
    n = len(values)
    strategy = build_strategy(make_cfg(*overrides), n)
    strategy.setup(OpenServer(), n, [(2,)], ["normal", "attack"])
    strategy._started = 0.0
    strategy._global = [np.zeros(2, dtype=np.float32)]
    replies = []
    for k, v in enumerate(values):
        payload = pack_reply({"num-examples": rows[k] if rows else 1, "train-loss": 1.0},
                             weights_to_bytes([np.array(v, dtype=np.float32)]))
        replies.append(SimpleNamespace(has_error=lambda: False, content=RecordDict({
            "reply": ConfigRecord({"envelope": payload}),
            "info": MetricRecord({"client-id": k, "security-seconds": 0.0})})))
    arrays, _ = strategy.aggregate_train(1, replies)
    out, = arrays.to_numpy_ndarrays()
    assert out.dtype == np.float32
    return out


FIVE = [[1, 5], [2, 4], [3, 3], [4, 2], [100, -100]]   # the last client is malicious


def test_against_hand_calculations():
    f = "fl.max_malicious=1"
    np.testing.assert_allclose(aggregate(FIVE, "fl=fedavg"), [22, -17.2], rtol=1e-6)
    np.testing.assert_allclose(aggregate(FIVE, "fl=median", f), [3, 3])
    np.testing.assert_allclose(aggregate(FIVE, "fl=trimmed_mean", f), [3, 3])   # mean of 2,3,4 and 2,3,4
    # Krum: n-f-2 = 2 nearest neighbours. Clients 1 and 2 have both at distance 2, client 1 comes first.
    np.testing.assert_allclose(aggregate(FIVE, "fl=krum", f), [2, 4])
    np.testing.assert_allclose(aggregate(FIVE, "fl=krum", f, "fl.select=4"), [2.5, 3.5])


@pytest.mark.parametrize("n, f", [(10, 1), (10, 3), (7, 3), (5, 2), (20, 6)])
def test_trimmed_mean_drops_exactly_f_values_on_each_side(n, f):
    values = [[k ** 2, -k ** 2] for k in range(n)]
    want = np.mean([k ** 2 for k in range(f, n - f)])
    np.testing.assert_allclose(aggregate(values, "fl=trimmed_mean", f"fl.max_malicious={f}"), [want, -want], rtol=1e-6)


def test_norm_clipping():
    start = [np.zeros(2, dtype=np.float32), np.ones(1, dtype=np.float32)]
    # Update lengths 1, 5 and 50, so the limit is 5.
    updates = [[np.array([1, 0]), np.ones(1)], [np.array([3, 4]), np.ones(1)], [np.array([30, 40]), np.ones(1)]]
    updates = [[a.astype(np.float32) for a in u] for u in updates]
    a, b, c = clip_updates(start, updates)
    assert np.array_equal(a[0], [1, 0]) and np.array_equal(b[0], [3, 4])
    np.testing.assert_allclose(c[0], [3, 4], rtol=1e-6)
    assert c[1] == 1 and c[0].dtype == np.float32
    # Nobody moved: no division by zero.
    assert np.array_equal(clip_updates(start, [start, start])[0][0], start[0])
    # Still weighted by rows: (3 * [3, 4] + 1 * [3, 4] clipped from [30, 40]) / 4.
    np.testing.assert_allclose(aggregate([[3, 4], [3, 4], [30, 40]], "fl=norm_clipping", "fl.max_malicious=1",
                                         rows=[2, 1, 1]), [3, 4], rtol=1e-6)


@pytest.mark.parametrize("name", DEFENCES)
def test_three_attackers_of_ten_do_little_damage(name):
    rng = np.random.default_rng(0)
    honest = rng.normal([1, -1], 0.1, size=(7, 2))
    values = [*honest, *([[-50, 50]] * 3)]
    off = np.abs(aggregate(values, "fl=fedavg") - [1, -1]).max()
    safe = np.abs(aggregate(values, f"fl={name}") - [1, -1]).max()
    assert off > 10 and safe < (1 if name == "norm_clipping" else 0.3)


def test_impossible_settings_are_refused():
    for name in DEFENCES:
        with pytest.raises(ValueError, match="max_malicious=3 needs more than"):
            build_strategy(make_cfg(f"fl={name}"), 6)
    build_strategy(make_cfg("fl=median"), 7)
    with pytest.raises(ValueError, match="needs"):   # Krum needs more: n > 2f + 2
        build_strategy(make_cfg("fl=krum"), 8)
    build_strategy(make_cfg("fl=krum"), 9)
    with pytest.raises(ValueError, match="select"):
        build_strategy(make_cfg("fl=krum", "fl.select=8"), 10)


def ablation(*args: str) -> str:
    done = subprocess.run([sys.executable, "scripts/run_ablation.py", *args], cwd=PROJECT_ROOT,
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    return done.stdout


def test_ablation_plan(tmp_path):
    assert "attacks        30 experiments" in ablation("--list")
    plan = ablation("attacks", "--dry-run", "--seeds", "42", "--results", str(tmp_path))
    assert "30 runs, 0 already finished, 30 to do" in plan
    lines = plan.splitlines()[1:]
    assert len(set(lines)) == 30 and all("num_clients=10" in line for line in lines)


def test_ablation_runs_then_skips_finished(tmp_path):
    args = ("models", "--data", "dummy", "--seeds", "42", "--extra", "fl.rounds=1", "partition.num_clients=2",
            "--results", str(tmp_path), "--jobs", "1")
    first = ablation(*args)
    assert first.count("ok    ") == 2 and "SYNTHETIC" in first and "| fedavg | 1 x 1 | 1 |" in first
    assert "2 already finished, 0 to do" in ablation(*args)
