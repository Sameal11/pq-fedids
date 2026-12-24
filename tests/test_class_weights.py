"""Tests for the class-weight cap (model.loss.max_class_weight): capped, then
normalised to mean 1 over present classes; local and global weights."""

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir

from pq_fedids.data.class_weights import (
    DEFAULT_MAX_CLASS_WEIGHT,
    cap_class_weights,
    local_class_weights,
    max_class_weight_from_cfg,
)
from pq_fedids.data.loader import PROJECT_ROOT, load_partitions

REAL_META = PROJECT_ROOT / "data" / "processed" / "unsw_nb15" / "metadata.json"
real_data = pytest.mark.skipif(not REAL_META.is_file(), reason="run scripts/preprocess.py first")


def compose_cfg(*overrides: str):
    with initialize_config_dir(config_dir=str(PROJECT_ROOT / "configs"), version_base="1.3"):
        return compose("default", overrides=list(overrides))


# ------------------------------------------------------ cap_class_weights
def test_cap_then_normalise_hand_computed():
    # clip: [0.5, 1, 100] -> [0.5, 1, 50]; mean 51.5 / 3 = 17.1667; divide.
    out = cap_class_weights([0.5, 1.0, 100.0], max_weight=50)
    assert out == pytest.approx([0.5 / 17.1666667, 1 / 17.1666667, 50 / 17.1666667])
    assert np.mean(out) == pytest.approx(1.0)
    assert out[2] / out[0] == pytest.approx(100.0)        # ratio is now 50 / 0.5, not 200


def test_absent_classes_stay_zero_and_are_ignored_by_the_mean():
    assert cap_class_weights([0.0, 2.0, 4.0], max_weight=50) == pytest.approx([0.0, 2 / 3, 4 / 3])


def test_no_cap_still_normalises():
    assert cap_class_weights([1.0, 3.0, 200.0], max_weight=None) == pytest.approx(
        [1 / 68, 3 / 68, 200 / 68])


@pytest.mark.parametrize("weights,max_weight,match", [
    ([1.0, 2.0], 0, "max_class_weight"),
    ([1.0, -2.0], 50, ">= 0"),
    ([1.0, float("nan")], 50, "finite"),
    ([0.0, 0.0], 50, "all class weights are zero"),
    ([], 50, "non-empty"),
])
def test_invalid_input_rejected(weights, max_weight, match):
    with pytest.raises(ValueError, match=match):
        cap_class_weights(weights, max_weight)


# ----------------------------------------------------- local_class_weights
def test_local_weights_one_rare_row_on_a_large_client():
    """The case from the interface doc: 1 Worms row on a 51,327-row client."""
    y = np.array([0] * 51_326 + [9])
    raw_rare = 51_327 / (10 * 1)                     # 5,132.7 before the cap
    raw_common = 51_327 / (10 * 51_326)
    w = local_class_weights(y, num_classes=10, max_weight=50)
    assert raw_rare > 5000
    assert w[9] / w[0] == pytest.approx(50 / raw_common)   # capped ratio ~ 500, not ~51,326
    assert w[1:9] == [0.0] * 8                              # classes this client never sees
    assert np.mean([v for v in w if v > 0]) == pytest.approx(1.0)


def test_local_weights_below_cap_keep_balanced_ratios():
    y = np.array([0] * 90 + [1] * 9 + [2])           # class 3 absent; raw 0.278, 2.78, 25, 0
    w = local_class_weights(y, num_classes=4, max_weight=50)
    assert w[1] / w[0] == pytest.approx(10.0) and w[2] / w[0] == pytest.approx(90.0) and w[3] == 0.0
    capped = local_class_weights(y, num_classes=4, max_weight=10)
    assert capped[2] / capped[0] == pytest.approx(10 / (100 / 360))   # 25 clipped to 10


def test_local_weights_reject_out_of_range_labels():
    with pytest.raises(ValueError, match="labels must be in"):
        local_class_weights([0, 1, 5], num_classes=3)


# ------------------------------------------------------- config + global
def test_config_value_missing_null_and_set():
    assert max_class_weight_from_cfg({"model": {"loss": {}}}) == DEFAULT_MAX_CLASS_WEIGHT == 50.0
    assert max_class_weight_from_cfg({"model": {"loss": {"max_class_weight": None}}}) is None
    assert max_class_weight_from_cfg(compose_cfg()) == 50.0
    assert max_class_weight_from_cfg(compose_cfg("model.loss.max_class_weight=7")) == 7.0


@pytest.mark.parametrize("cap_override,expected_cap", [([], 50.0), (["model.loss.max_class_weight=5"], 5.0),
                                                        (["model.loss.max_class_weight=null"], None)])
def test_global_weights_in_load_partitions_are_capped_and_normalised(cap_override, expected_cap):
    meta = load_partitions(compose_cfg("data=dummy", "data.task=multiclass", *cap_override)).metadata
    assert meta["max_class_weight"] == expected_cap
    assert meta["class_weights"] == pytest.approx(cap_class_weights(meta["class_weights_raw"], expected_cap))
    assert np.mean([w for w in meta["class_weights"] if w > 0]) == pytest.approx(1.0)


@real_data
def test_real_global_worms_weight_capped():
    meta = load_partitions(compose_cfg("data.task=multiclass")).metadata
    raw = dict(zip(meta["classes"], meta["class_weights_raw"]))
    capped = dict(zip(meta["classes"], meta["class_weights"]))
    assert raw["Worms"] > 50                                          # 89.7 before the cap
    assert capped["Worms"] / capped["Normal"] == pytest.approx(50 / raw["Normal"])
    assert capped["Backdoor"] / capped["Normal"] == pytest.approx(raw["Backdoor"] / raw["Normal"])  # < 50: unchanged


def test_normalisation_does_not_change_mean_reduced_loss():
    """Why the cap matters and the normalisation does not (for reduction='mean')."""
    logits, y = torch.randn(64, 4), torch.randint(0, 4, (64,))
    w = torch.tensor([0.3, 2.0, 25.0, 1.0])
    f = torch.nn.functional.cross_entropy
    assert torch.allclose(f(logits, y, weight=w), f(logits, y, weight=w * 7.3))
    assert not torch.allclose(f(logits, y, weight=w), f(logits, y, weight=w.clamp(max=2.0)))
