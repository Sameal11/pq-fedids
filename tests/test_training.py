"""Phase 6: training helpers, a one-epoch smoke test on dummy data, and the
centralized script end to end on dummy data (test set used exactly once)."""

from __future__ import annotations

import importlib.util
import json
import math

import numpy as np
import pandas as pd
import pytest
import torch
from hydra import compose, initialize_config_dir

from pq_fedids.data.class_weights import cap_class_weights
from pq_fedids.data.loader import PROJECT_ROOT, load_centralized
from pq_fedids.evaluation.metrics import evaluate
from pq_fedids.models import build_loss, build_model, get_weights
from pq_fedids.utils.seed import set_seed
from pq_fedids.models.training import (
    EarlyStopping,
    build_optimizer,
    loss_on,
    predict_logits,
    predict_proba,
    train_one_epoch,
)

PROCESSED_META = PROJECT_ROOT / "data" / "processed" / "unsw_nb15" / "metadata.json"


def make_cfg(*overrides: str):
    with initialize_config_dir(config_dir=str(PROJECT_ROOT / "configs"), version_base="1.3"):
        return compose("default", overrides=list(overrides))


def _load_script():
    spec = importlib.util.spec_from_file_location("train_centralized", PROJECT_ROOT / "scripts" / "train_centralized.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def one_epoch(cfg):
    set_seed(int(cfg.seed))   # as every script does: dropout uses torch's global RNG
    (X, y), (Xv, yv), _, meta = load_centralized(cfg)
    model = build_model(cfg)
    loss_fn = build_loss(cfg, meta["class_weights"])
    opt = build_optimizer(cfg, model)
    gen = torch.Generator().manual_seed(int(cfg.seed))
    before = loss_on(loss_fn, predict_logits(model, Xv), yv)
    train_loss = train_one_epoch(model, X, y, loss_fn, opt, int(cfg.training.batch_size), "cpu", gen)
    after = loss_on(loss_fn, predict_logits(model, Xv), yv)
    return model, train_loss, before, after, (Xv, yv), meta


# ---------------------------------------------------------------- smoke tests
@pytest.mark.parametrize("task", ["binary", "multiclass"])
def test_one_epoch_smoke_on_dummy(task):
    cfg = make_cfg("data=dummy", f"data.task={task}")
    w0 = get_weights(build_model(cfg))
    model, train_loss, before, after, (Xv, yv), meta = one_epoch(cfg)
    assert math.isfinite(train_loss) and train_loss > 0
    assert after < before                                    # one epoch learns something
    assert any(not np.array_equal(a, b) for a, b in zip(w0, get_weights(model)))
    proba = predict_proba(model, Xv)
    assert proba.shape == (len(yv), meta["num_classes"])
    assert np.allclose(proba.sum(axis=1), 1.0)
    m = evaluate(model, Xv, yv)
    assert 0.0 <= m["f1_macro"] <= 1.0 and m["classes"] == meta["classes"]


def test_training_is_reproducible_with_the_same_seed():
    w_a = get_weights(one_epoch(make_cfg("data=dummy"))[0])
    w_b = get_weights(one_epoch(make_cfg("data=dummy"))[0])
    w_c = get_weights(one_epoch(make_cfg("data=dummy", "seed=7"))[0])
    assert all(np.array_equal(a, b) for a, b in zip(w_a, w_b))
    assert any(not np.array_equal(a, c) for a, c in zip(w_a, w_c))


def test_train_one_epoch_input_checks():
    cfg = make_cfg("data=dummy")
    model = build_model(cfg)
    loss_fn, opt = build_loss(cfg, [1.0, 1.0]), build_optimizer(cfg, model)
    X = np.zeros((10, 65), dtype=np.float32)
    with pytest.raises(ValueError, match="rows"):
        train_one_epoch(model, X, np.zeros(9, dtype=np.int64), loss_fn, opt)
    with pytest.raises(ValueError, match="empty"):
        train_one_epoch(model, X[:0], np.zeros(0, dtype=np.int64), loss_fn, opt)
    with pytest.raises(ValueError, match="batch_size"):
        train_one_epoch(model, X, np.zeros(10, dtype=np.int64), loss_fn, opt, batch_size=0)


def test_predict_restores_mode_and_turns_dropout_off():
    model = build_model(make_cfg("data=dummy"))
    X = np.random.default_rng(0).normal(size=(50, 65)).astype(np.float32)
    model.train()
    a, b = predict_logits(model, X), predict_logits(model, X, batch_size=8)
    assert model.training
    assert torch.allclose(a, b, atol=1e-6)                   # deterministic: dropout is off


def test_build_optimizer():
    cfg = make_cfg("data=dummy")
    opt = build_optimizer(cfg, build_model(cfg))
    assert isinstance(opt, torch.optim.Adam) and opt.param_groups[0]["lr"] == pytest.approx(0.001)
    with pytest.raises(ValueError, match="optimizer"):
        build_optimizer(make_cfg("data=dummy", "training.optimizer=rmsprop"), build_model(cfg))


# ---------------------------------------------------------------- early stopping
def test_early_stopping_keeps_best_weights():
    model = torch.nn.Linear(2, 2)
    stopper = EarlyStopping(patience=3, mode="max")
    history = [0.50, 0.60, 0.60, float("nan"), 0.59]          # best at epoch 2; equal is not better
    for epoch, value in enumerate(history, start=1):
        with torch.no_grad():
            model.weight.fill_(epoch)                         # weights remember the epoch
        stopper.step(value, model, epoch)
    assert stopper.best_epoch == 2 and stopper.best_value == pytest.approx(0.60)
    assert stopper.should_stop                                # epochs 3, 4, 5 without improvement
    stopper.restore_best(model)
    assert torch.all(model.weight == 2)


def test_early_stopping_min_mode_and_errors():
    model = torch.nn.Linear(2, 2)
    stopper = EarlyStopping(patience=1, mode="min", min_delta=0.1)
    assert stopper.step(1.0, model, 1)
    assert not stopper.step(0.95, model, 2)                   # better, but by less than min_delta
    assert stopper.should_stop
    with pytest.raises(RuntimeError):
        EarlyStopping().restore_best(model)
    for kwargs in ({"patience": 0}, {"mode": "up"}, {"min_delta": -1}):
        with pytest.raises(ValueError):
            EarlyStopping(**kwargs)


# ---------------------------------------------------------------- the script
def test_train_centralized_script_on_dummy(tmp_path, monkeypatch):
    mod = _load_script()
    seen_sizes = []
    real = mod.compute_metrics
    monkeypatch.setattr(mod, "compute_metrics", lambda y, *a, **k: seen_sizes.append(len(y)) or real(y, *a, **k))
    cfg = make_cfg("data=dummy", "data.task=multiclass", "model.centralized.max_epochs=2")
    record = mod.run_centralized(cfg, results_root=tmp_path)

    run_dir = tmp_path / "runs" / "centralized" / record["group"] / "seed42"
    for name in ("model.pt", "epochs.csv", "test_metrics.json", "run.json", "config.yaml", "train.log"):
        assert (run_dir / name).is_file(), name
    n_test = record["data"]["rows"]["test"]
    assert n_test not in (record["data"]["rows"]["val"], record["data"]["rows"]["train"])
    assert seen_sizes.count(n_test) == 1                      # test set scored exactly once
    assert seen_sizes.count(record["data"]["rows"]["val"]) == 2 + 1   # each epoch + best-epoch re-check

    epochs = pd.read_csv(run_dir / "epochs.csv")
    assert list(epochs["epoch"]) == [1, 2] and "val_f1_macro" in epochs
    test = json.loads((run_dir / "test_metrics.json").read_text(encoding="utf-8"))
    assert test["evaluated_once_with_best_epoch"] == record["best_epoch"]
    assert len(test["confusion_matrix"]) == 10
    ckpt = torch.load(run_dir / "model.pt", weights_only=True)
    model = build_model(cfg)
    model.load_state_dict(ckpt["state_dict"])
    assert ckpt["classes"] == record["data"]["classes"] and ckpt["epoch"] == record["best_epoch"]
    assert record["dummy_data"] is True

    # a second seed lands in the same group folder and the summary has both
    mod.run_centralized(make_cfg("data=dummy", "data.task=multiclass", "model.centralized.max_epochs=2",
                                 "seed=43"), results_root=tmp_path)
    summary = json.loads((run_dir.parent / "summary.json").read_text(encoding="utf-8"))
    assert summary["seeds"] == [42, 43] and summary["test"]["f1_macro"]["n"] == 2
    assert summary["val"]["f1_macro"]["n"] == 2 and summary["val"]["loss"]["n"] == 2
    assert "DUMMY" in (run_dir.parent / "summary.md").read_text(encoding="utf-8")


def test_config_id_ignores_seed_but_not_settings():
    mod = _load_script()
    base = mod.config_id(make_cfg("data=dummy"))
    assert base == mod.config_id(make_cfg("data=dummy", "seed=46"))
    assert base == mod.config_id(make_cfg("data=dummy", "partition.strategy=dirichlet"))
    assert base != mod.config_id(make_cfg("data=dummy", "model.norm=layernorm"))
    assert base != mod.config_id(make_cfg("data=dummy", "data.task=multiclass"))


# ---------------------------------------------------------------- real data
@pytest.mark.skipif(not PROCESSED_META.is_file(), reason="processed UNSW-NB15 not present (run scripts/preprocess.py)")
@pytest.mark.parametrize("task", ["binary", "multiclass"])
def test_load_centralized_real(task):
    (X, y), (Xv, yv), (Xt, yt), meta = load_centralized(make_cfg(f"data.task={task}"))
    saved = json.loads(PROCESSED_META.read_text(encoding="utf-8"))
    assert (len(y), len(yv), len(yt)) == tuple(saved["rows"][s] for s in ("train", "val", "test"))
    assert X.shape[1] == Xv.shape[1] == Xt.shape[1] == meta["input_dim"] == len(saved["feature_columns"])
    assert X.dtype == np.float32 and y.dtype == np.int64
    assert meta["class_weights"] == pytest.approx(cap_class_weights(meta["class_weights_raw"], 50.0))
    assert set(np.unique(yt)) == set(range(meta["num_classes"]))    # every class is in the test set
