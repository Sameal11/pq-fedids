"""Phase 7: XGBoost centralized baseline - kept out of build_model(), sample
weights, early stopping on val macro F1, and a smoke test of the script on
dummy data (files, test scored once, saved model reloads identically)."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys

import numpy as np
import pytest
from hydra import compose, initialize_config_dir

from pq_fedids.data.loader import PROJECT_ROOT, load_centralized
from pq_fedids.evaluation.metrics import compute_metrics
from pq_fedids.models import build_model
from pq_fedids.models.xgb_baseline import (
    best_n_trees,
    feature_importance,
    fit_xgboost,
    predict_proba,
    sample_weights,
    val_macro_f1_error,
    xgb_settings,
)

FAST = ("model=xgboost", "model.n_estimators=40", "model.early_stopping_rounds=5", "model.n_jobs=2")


def make_cfg(*overrides: str):
    with initialize_config_dir(config_dir=str(PROJECT_ROOT / "configs"), version_base="1.3"):
        return compose("default", overrides=list(overrides))


def _load_script():
    spec = importlib.util.spec_from_file_location("train_centralized", PROJECT_ROOT / "scripts" / "train_centralized.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_xgboost_is_not_a_build_model_option():
    with pytest.raises(ValueError, match="centralized baseline, not a PyTorch model"):
        build_model(make_cfg("data=dummy", "model=xgboost"))
    # Person B's import path must not pull in xgboost (fresh interpreter, clean sys.modules)
    code = "import sys, pq_fedids.models; print('xgboost' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "False"


def test_config_values_and_validation():
    s = xgb_settings(make_cfg("data=dummy", "model=xgboost"))
    assert (s["tree_method"], s["n_estimators"], s["early_stopping_rounds"]) == ("hist", 1000, 50)
    assert (s["learning_rate"], s["max_depth"], s["subsample"], s["colsample_bytree"]) == (0.1, 6, 0.8, 0.8)
    with pytest.raises(ValueError, match="subsample"):
        xgb_settings(make_cfg("data=dummy", "model=xgboost", "model.subsample=0"))


def test_sample_weights_follow_class_weights_with_mean_one():
    y = np.array([0, 0, 0, 1, 2, 2])
    w = sample_weights(y, [0.5, 3.0, 1.0])
    assert w.mean() == pytest.approx(1.0)
    assert w[3] / w[0] == pytest.approx(6.0) and w[4] / w[0] == pytest.approx(2.0)
    with pytest.raises(ValueError, match="labels"):
        sample_weights(np.array([0, 3]), [1.0, 1.0])
    with pytest.raises(ValueError, match="all-zero"):
        sample_weights(np.array([0, 1]), [0.0, 0.0])


def test_val_metric_matches_compute_metrics():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 300)
    p = rng.dirichlet(np.ones(4), 300)
    assert 1 - val_macro_f1_error(y, p) == pytest.approx(compute_metrics(y, p, ["Normal", "a", "b", "c"])["f1_macro"])
    yb = rng.integers(0, 2, 300)
    pb = rng.random(300)                                      # binary: 1-D P(class 1)
    assert 1 - val_macro_f1_error(yb, pb) == pytest.approx(
        compute_metrics(yb, np.column_stack([1 - pb, pb]), ["normal", "attack"])["f1_macro"])


@pytest.mark.parametrize("task", ["binary", "multiclass"])
def test_fit_on_dummy_uses_best_round_and_is_seeded(task):
    cfg = make_cfg("data=dummy", f"data.task={task}", *FAST)
    (X, y), (Xv, yv), _, meta = load_centralized(cfg)
    model, hist = fit_xgboost(cfg, (X, y), (Xv, yv), None, 42, meta["num_classes"])
    assert best_n_trees(model) == int(np.argmax(hist)) + 1       # early stopping kept the best val F1
    p = predict_proba(model, Xv)
    assert p.shape == (len(yv), meta["num_classes"]) and np.allclose(p.sum(axis=1), 1)
    assert compute_metrics(yv, p, meta["classes"])["f1_macro"] == pytest.approx(max(hist))
    imp = feature_importance(model, meta["feature_names"])
    assert len(imp) == meta["input_dim"] and imp.sum() == pytest.approx(1.0) and (imp >= 0).all()

    again, _ = fit_xgboost(cfg, (X, y), (Xv, yv), None, 42, meta["num_classes"])
    other, _ = fit_xgboost(cfg, (X, y), (Xv, yv), None, 7, meta["num_classes"])
    assert np.array_equal(predict_proba(again, Xv), p)           # same seed -> identical
    assert not np.array_equal(predict_proba(other, Xv), p)       # subsample/colsample: the seed matters


def test_fit_refuses_missing_training_class():
    cfg = make_cfg("data=dummy", *FAST)
    X = np.random.default_rng(0).normal(size=(50, 3)).astype(np.float32)
    with pytest.raises(ValueError, match="every class"):
        fit_xgboost(cfg, (X, np.zeros(50, dtype=int)), (X, np.zeros(50, dtype=int)), None, 1, num_classes=2)


def test_script_smoke_on_dummy(tmp_path, monkeypatch):
    import xgboost

    mod = _load_script()
    sizes = []
    real = mod.compute_metrics
    monkeypatch.setattr(mod, "compute_metrics", lambda y, *a, **k: sizes.append(len(y)) or real(y, *a, **k))
    cfg = make_cfg("data=dummy", "data.task=multiclass", *FAST, "model.loss.use_class_weights.multiclass=true")
    rec = mod.run_centralized(cfg, results_root=tmp_path)

    run_dir = tmp_path / "runs" / "centralized" / rec["group"] / "seed42"
    assert rec["group"].startswith("xgboost_dummy_multiclass_") and rec["class_weights_used"] is True
    for name in ("model.json", "epochs.csv", "test_metrics.json", "run.json", "config.yaml",
                 "train.log", "feature_importance.csv"):
        assert (run_dir / name).is_file(), name
    assert sizes.count(rec["data"]["rows"]["test"]) == 1          # test set scored exactly once
    assert (tmp_path / "figures" / f"{rec['group']}_feature_importance.png").is_file()

    # the saved model reloads with its best round and reproduces the test metrics
    loaded = xgboost.XGBClassifier()
    loaded.load_model(run_dir / "model.json")
    assert best_n_trees(loaded) == rec["best_epoch"]
    _, _, (Xt, yt), meta = load_centralized(cfg)
    again = compute_metrics(yt, predict_proba(loaded, Xt), meta["classes"])
    saved = json.loads((run_dir / "test_metrics.json").read_text(encoding="utf-8"))
    assert again["f1_macro"] == pytest.approx(saved["f1_macro"]) and again["confusion_matrix"] == saved["confusion_matrix"]

    summary = json.loads((run_dir.parent / "summary.json").read_text(encoding="utf-8"))
    assert summary["seeds"] == [42] and summary["val"]["f1_macro"]["n"] == 1


def test_config_id_uses_effective_class_weight_setting():
    mod = _load_script()
    per_task = make_cfg("data=dummy", "data.task=multiclass")                          # mapping -> False
    plain = make_cfg("data=dummy", "data.task=multiclass", "model.loss.use_class_weights=false")
    weighted = make_cfg("data=dummy", "data.task=multiclass", "model.loss.use_class_weights.multiclass=true")
    assert mod.config_id(per_task) == mod.config_id(plain)
    assert mod.config_id(per_task) != mod.config_id(weighted)
