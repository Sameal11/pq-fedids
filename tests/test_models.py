"""Tests for pq_fedids.models (Phase 5): MLP, build_model, weight helpers,
losses and the size report. Dummy tests always run; real-metadata tests are
skipped until scripts/preprocess.py has been run."""

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from torch import nn

from pq_fedids.data.loader import PROJECT_ROOT, load_partitions
from pq_fedids.models import (
    MLP,
    FocalLoss,
    build_loss,
    build_model,
    get_weights,
    model_size_report,
    set_weights,
)

REAL_META = PROJECT_ROOT / "data" / "processed" / "unsw_nb15" / "metadata.json"
real_data = pytest.mark.skipif(not REAL_META.is_file(), reason="run scripts/preprocess.py first")


def compose_cfg(*overrides: str):
    with initialize_config_dir(config_dir=str(PROJECT_ROOT / "configs"), version_base="1.3"):
        return compose("default", overrides=["model=mlp", *overrides])


def outputs(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    model.eval()   # dropout off -> deterministic
    with torch.no_grad():
        return model(x)


# ------------------------------------------------------------- shapes
@pytest.mark.parametrize("task,n_classes", [("binary", 2), ("multiclass", 10)])
def test_output_shape_dummy(task, n_classes):
    model = build_model(compose_cfg("data=dummy", f"data.task={task}"))
    assert outputs(model, torch.randn(7, 65)).shape == (7, n_classes)
    assert model.num_classes == n_classes and model.task == task


@real_data
@pytest.mark.parametrize("task,n_classes", [("binary", 2), ("multiclass", 10)])
def test_output_shape_real_metadata(task, n_classes):
    model = build_model(compose_cfg("data=unsw_nb15", f"data.task={task}"))
    assert model.input_dim == 65
    assert outputs(model, torch.randn(4, 65)).shape == (4, n_classes)


@pytest.mark.parametrize("cfg_args", [("data=dummy",), pytest.param(("data=unsw_nb15",), marks=real_data)])
def test_model_runs_on_load_partitions_data(cfg_args):
    cfg = compose_cfg(*cfg_args, "data.task=multiclass")
    clients, (X_test, y_test), meta = load_partitions(cfg)
    model = build_model(cfg)
    logits = outputs(model, torch.from_numpy(clients[0].X_train[:256]))
    assert logits.shape == (min(256, len(clients[0].X_train)), meta["num_classes"])
    loss = build_loss(cfg, meta["class_weights"])(logits, torch.from_numpy(clients[0].y_train[:256]))
    assert torch.isfinite(loss)


def test_wrong_input_width_is_a_clear_error():
    model = build_model(compose_cfg("data=dummy"))
    with pytest.raises(ValueError, match="expects input of shape"):
        model(torch.randn(3, 64))


# ------------------------------------------------------- architecture
def test_three_to_four_dense_layers_and_no_batchnorm():
    model = build_model(compose_cfg("data=dummy"))
    linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
    assert len(linears) == model.n_dense_layers == 4
    assert [l.out_features for l in linears] == [256, 128, 64, 2]
    assert not any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in model.modules())
    assert sum(1 for _ in model.buffers()) == 0          # no running statistics at all
    assert any(isinstance(m, nn.Dropout) for m in model.modules())


def test_layernorm_option_has_no_running_statistics():
    model = build_model(compose_cfg("data=dummy", "model.norm=layernorm"))
    assert sum(isinstance(m, nn.LayerNorm) for m in model.modules()) == 3
    assert sum(1 for _ in model.buffers()) == 0


@pytest.mark.parametrize("kwargs,match", [
    ({"hidden_dims": [64]}, "2 or 3 entries"),
    ({"hidden_dims": [64, 64, 64, 64]}, "2 or 3 entries"),
    ({"norm": "batchnorm"}, "deliberately not offered"),
    ({"num_classes": 1}, "num_classes"),
    ({"dropout": 1.0}, "dropout"),
])
def test_invalid_settings_rejected(kwargs, match):
    args = {"input_dim": 10, "num_classes": 2, **kwargs}
    with pytest.raises(ValueError, match=match):
        MLP(**args)


def test_unknown_or_planned_model_name():
    with pytest.raises(ValueError, match="Phase 9"):
        build_model(compose_cfg("data=dummy", "model.name=autoencoder"))
    with pytest.raises(ValueError, match="not implemented"):
        build_model(compose_cfg("data=dummy", "model.name=transformer"))


# ------------------------------------------------------------- seeding
def test_same_seed_same_initial_weights():
    a = get_weights(build_model(compose_cfg("data=dummy", "seed=7")))
    b = get_weights(build_model(compose_cfg("data=dummy", "seed=7")))
    c = get_weights(build_model(compose_cfg("data=dummy", "seed=8")))
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not all(np.array_equal(x, y) for x, y in zip(a, c))


def test_build_model_does_not_change_global_rng():
    torch.manual_seed(123)
    expected = torch.rand(3)
    torch.manual_seed(123)
    build_model(compose_cfg("data=dummy"))
    assert torch.equal(torch.rand(3), expected)


# ------------------------------------------------------ weight helpers
def test_get_set_weights_round_trip_identical_outputs():
    cfg = compose_cfg("data=dummy", "data.task=multiclass")
    source, target = build_model(cfg, seed=1), build_model(cfg, seed=2)
    x = torch.randn(32, 65)
    assert not torch.equal(outputs(source, x), outputs(target, x))
    weights = get_weights(source)
    assert all(isinstance(w, np.ndarray) and w.dtype == np.float32 for w in weights)
    assert [w.shape for w in weights] == [tuple(v.shape) for v in source.state_dict().values()]
    set_weights(target, weights)
    assert torch.equal(outputs(source, x), outputs(target, x))


def test_get_weights_returns_independent_copies():
    model = build_model(compose_cfg("data=dummy"))
    weights = get_weights(model)
    before = weights[0].copy()
    with torch.no_grad():
        next(model.parameters()).add_(1.0)       # "keep training" after sending
    assert np.array_equal(weights[0], before)


def test_set_weights_checks_count_and_shapes():
    model = build_model(compose_cfg("data=dummy"))
    weights = get_weights(model)
    with pytest.raises(ValueError, match="Expected 8 arrays"):
        set_weights(model, weights[:-1])
    bad = list(weights)
    bad[0] = np.zeros((3, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="Shape mismatch for features.0.weight"):
        set_weights(model, bad)


def test_binary_and_multiclass_weights_are_not_interchangeable():
    binary = get_weights(build_model(compose_cfg("data=dummy", "data.task=binary")))
    with pytest.raises(ValueError, match="head.weight"):
        set_weights(build_model(compose_cfg("data=dummy", "data.task=multiclass")), binary)


# ------------------------------------------------------------ size report
def test_size_report_counts_and_flower_bytes():
    model = build_model(compose_cfg("data=dummy"))
    rep = model_size_report(model)
    expected = 65 * 256 + 256 + 256 * 128 + 128 + 128 * 64 + 64 + 64 * 2 + 2
    assert rep["n_parameters"] == rep["n_trainable_parameters"] == expected
    assert rep["raw_bytes"] == 4 * expected
    flwr_common = pytest.importorskip("flwr.common")
    sent = sum(len(t) for t in flwr_common.ndarrays_to_parameters(get_weights(model)).tensors)
    assert rep["flower_bytes"] == sent


# ----------------------------------------------------------------- losses
def test_weighted_cross_entropy_matches_torch():
    cfg = compose_cfg("data=dummy")
    logits, y = torch.randn(50, 2), torch.randint(0, 2, (50,))
    loss = build_loss(cfg, [0.9, 1.1])(logits, y)
    assert torch.allclose(loss, nn.functional.cross_entropy(logits, y, weight=torch.tensor([0.9, 1.1])))


def test_focal_gamma_zero_equals_weighted_cross_entropy():
    logits, y = torch.randn(64, 10), torch.randint(0, 10, (64,))
    w = torch.rand(10) + 0.1
    focal = FocalLoss(gamma=0.0, weight=w)(logits, y)
    assert torch.allclose(focal, nn.functional.cross_entropy(logits, y, weight=w), atol=1e-6)


def test_focal_down_weights_easy_examples():
    easy = torch.tensor([[6.0, -6.0]])          # confident and correct
    hard = torch.tensor([[0.2, 0.0]])           # barely correct
    y = torch.tensor([0])
    ce = nn.CrossEntropyLoss()
    fl = FocalLoss(gamma=2.0)
    assert fl(easy, y) / ce(easy, y) < 1e-3     # almost all of the easy loss removed
    assert fl(hard, y) / ce(hard, y) > 0.2      # hard example keeps much more of its loss


def test_build_loss_options():
    assert isinstance(build_loss(compose_cfg("data=dummy", "model.loss.name=focal"), [1.0, 1.0]), FocalLoss)
    assert build_loss(compose_cfg("data=dummy", "model.loss.use_class_weights=false")).weight is None
    with pytest.raises(ValueError, match="none were given"):
        build_loss(compose_cfg("data=dummy"))                  # binary: weights on by default
    with pytest.raises(ValueError, match="model.loss.name"):
        build_loss(compose_cfg("data=dummy", "model.loss.name=hinge"), [1.0, 1.0])


def test_class_weights_default_per_task():
    """Default (mlp.yaml): binary weighted, multiclass unweighted (chosen on val macro F1, Phase 6)."""
    from pq_fedids.models import class_weights_enabled
    w2, w10 = [0.9, 1.1], [1.0] * 10
    binary, multi = compose_cfg("data=dummy"), compose_cfg("data=dummy", "data.task=multiclass")
    assert class_weights_enabled(binary) and not class_weights_enabled(multi)
    assert torch.equal(build_loss(binary, w2).weight, torch.tensor(w2))
    assert build_loss(multi, w10).weight is None               # weights given but ignored
    assert build_loss(multi).weight is None                    # and not required
    # ablation switches
    on = compose_cfg("data=dummy", "data.task=multiclass", "model.loss.use_class_weights.multiclass=true")
    assert torch.equal(build_loss(on, w10).weight, torch.tensor(w10))
    off = compose_cfg("data=dummy", "model.loss.use_class_weights=false")   # plain bool: every task
    assert not class_weights_enabled(off)
    assert class_weights_enabled(compose_cfg("data=dummy", "data.task=multiclass", "model.loss.use_class_weights=true"))


def test_class_weights_setting_is_validated():
    from pq_fedids.models import class_weights_enabled
    cfg = {"model": {"loss": {"use_class_weights": {"binary": True}}}, "data": {"task": "multiclass"}}
    with pytest.raises(ValueError, match="no entry for task 'multiclass'"):
        class_weights_enabled(cfg)
    with pytest.raises(ValueError, match="true/false"):
        class_weights_enabled({"model": {"loss": {"use_class_weights": "yes"}}, "data": {"task": "binary"}})
    assert class_weights_enabled({"model": {}, "data": {}})     # no setting: weighted (old behaviour)
