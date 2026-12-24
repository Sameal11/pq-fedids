"""Phase 8: 1D-CNN - shapes for both tasks, Flower weight round trip, seeding,
size close to the MLP, no BatchNorm, and a dummy smoke run of train_centralized."""

from __future__ import annotations

import importlib.util
import json

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from torch import nn

from pq_fedids.data.loader import PROJECT_ROOT, load_partitions
from pq_fedids.models import CNN1D, build_model, get_weights, model_size_report, set_weights

PROCESSED_META = PROJECT_ROOT / "data" / "processed" / "unsw_nb15" / "metadata.json"


def make_cfg(*overrides: str):
    with initialize_config_dir(config_dir=str(PROJECT_ROOT / "configs"), version_base="1.3"):
        return compose("default", overrides=["model=cnn1d", *overrides])


@pytest.mark.parametrize("task, n_classes", [("binary", 2), ("multiclass", 10)])
def test_shapes_for_both_tasks(task, n_classes):
    cfg = make_cfg("data=dummy", f"data.task={task}")
    model = build_model(cfg)
    assert isinstance(model, CNN1D) and model.num_classes == n_classes and model.input_dim == 65
    assert model.task == task and len(model.classes) == n_classes
    clients, (X_test, _), _ = load_partitions(cfg)
    out = model(torch.from_numpy(clients[0].X_train[:7]))
    assert out.shape == (7, n_classes)
    assert model(torch.from_numpy(X_test[:1])).shape == (1, n_classes)      # batch of one works (no BatchNorm)
    with pytest.raises(ValueError, match="shape"):
        model(torch.zeros(3, 64))


def test_no_batchnorm_and_size_close_to_mlp():
    for task in ("binary", "multiclass"):
        cnn = build_model(make_cfg("data=dummy", f"data.task={task}"))
        mlp = build_model(make_cfg("data=dummy", f"data.task={task}", "model=mlp"))
        assert not any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in cnn.modules())
        assert len(list(cnn.buffers())) == 0
        n_cnn, n_mlp = (model_size_report(m)["n_parameters"] for m in (cnn, mlp))
        assert abs(n_cnn - n_mlp) / n_mlp < 0.05, (n_cnn, n_mlp)
    assert model_size_report(build_model(make_cfg("data=dummy")))["n_parameters"] == 57_106
    assert model_size_report(build_model(make_cfg("data=dummy", "data.task=multiclass")))["n_parameters"] == 58_266


def test_get_set_weights_round_trip():
    cfg = make_cfg("data=dummy", "data.task=multiclass")
    a, b = build_model(cfg, seed=1), build_model(cfg, seed=2)
    x = torch.randn(5, 65)
    a.eval(), b.eval()
    assert not torch.allclose(a(x), b(x))
    w = get_weights(a)
    assert all(isinstance(arr, np.ndarray) for arr in w) and len(w) == 10
    set_weights(b, w)
    assert torch.equal(a(x), b(x))
    w[0][...] = 0                                         # get_weights returns copies
    assert not np.array_equal(get_weights(a)[0], w[0])
    with pytest.raises(ValueError):
        set_weights(b, w[:-1])                           # wrong number of arrays
    with pytest.raises(ValueError):
        set_weights(b, [np.zeros((1, 1))] + w[1:])        # wrong shape


def test_seeding():
    w1 = get_weights(build_model(make_cfg("data=dummy")))
    w2 = get_weights(build_model(make_cfg("data=dummy")))
    w3 = get_weights(build_model(make_cfg("data=dummy", "seed=7")))
    assert all(np.array_equal(x, y) for x, y in zip(w1, w2))
    assert any(not np.array_equal(x, y) for x, y in zip(w1, w3))
    state = torch.random.get_rng_state()
    build_model(make_cfg("data=dummy"))
    assert torch.equal(state, torch.random.get_rng_state())   # caller's RNG untouched


@pytest.mark.parametrize("kwargs, msg", [
    ({"channels": [32]}, "2 or 3"),
    ({"channels": [8, 8], "kernel_sizes": [3], "pool_sizes": [1, 1]}, "same length"),
    ({"kernel_sizes": [4, 5, 3]}, "odd"),
    ({"pool_sizes": [8, 8, 8]}, "nothing"),
    ({"global_pool": "sum"}, "global_pool"),
    ({"dropout": 1.0}, "dropout"),
])
def test_invalid_settings(kwargs, msg):
    with pytest.raises(ValueError, match=msg):
        CNN1D(65, 2, **kwargs)


@pytest.mark.skipif(not PROCESSED_META.is_file(), reason="processed UNSW-NB15 not present")
def test_real_dims():
    model = build_model(make_cfg("data.task=multiclass"))
    meta = json.loads(PROCESSED_META.read_text(encoding="utf-8"))
    assert model.input_dim == len(meta["feature_columns"]) and model.classes == meta["attack_cat_classes"]


def test_train_centralized_smoke_on_dummy(tmp_path):
    spec = importlib.util.spec_from_file_location("train_centralized", PROJECT_ROOT / "scripts" / "train_centralized.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for task, weighted in (("binary", True), ("multiclass", False)):      # inherited loss defaults
        rec = mod.run_centralized(make_cfg("data=dummy", f"data.task={task}", "model.centralized.max_epochs=2"),
                                  results_root=tmp_path)
        run_dir = tmp_path / "runs" / "centralized" / rec["group"] / "seed42"
        assert rec["group"].startswith(f"cnn1d_dummy_{task}_") and rec["class_weights_used"] is weighted
        assert all((run_dir / f).is_file() for f in ("model.pt", "epochs.csv", "test_metrics.json", "run.json"))
        ckpt = torch.load(run_dir / "model.pt", weights_only=True)
        model = build_model(make_cfg("data=dummy", f"data.task={task}"))
        model.load_state_dict(ckpt["state_dict"])                         # checkpoint fits build_model
        assert rec["epochs_run"] == 2 and 0.0 <= rec["test"]["f1_macro"] <= 1.0
