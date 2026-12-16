"""Phase 6: evaluate() / compute_metrics() - hand-checked values, sklearn
agreement, and NaN-with-warning (never a crash) for missing classes."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch import nn

from pq_fedids.evaluation.metrics import (
    SCALAR_KEYS,
    MissingClassWarning,
    compute_metrics,
    evaluate,
    find_normal_index,
    to_jsonable,
)


def onehot_proba(pred, n_classes, conf=0.9):
    """Probabilities whose argmax is `pred` (conf on the predicted class)."""
    pred = np.asarray(pred)
    p = np.full((len(pred), n_classes), (1 - conf) / (n_classes - 1))
    p[np.arange(len(pred)), pred] = conf
    return p


# ---------------------------------------------------------------- binary
def test_binary_hand_computed():
    y = np.array([0, 0, 0, 1, 1])
    score = np.array([0.1, 0.8, 0.3, 0.9, 0.4])           # P(attack); pred = [0, 1, 0, 1, 0]
    proba = np.column_stack([1 - score, score])
    m = compute_metrics(y, proba, ["normal", "attack"])
    assert m["confusion_matrix"] == [[2, 1], [1, 1]]
    assert m["accuracy"] == pytest.approx(3 / 5)
    assert m["per_class"]["normal"]["precision"] == pytest.approx(2 / 3)
    assert m["per_class"]["normal"]["recall"] == pytest.approx(2 / 3)
    assert m["per_class"]["attack"]["f1"] == pytest.approx(0.5)
    assert m["f1_macro"] == pytest.approx((2 / 3 + 0.5) / 2)
    assert m["fpr"] == pytest.approx(1 / 3)                # 1 of 3 normal flows raised an alarm
    assert m["recall_attack"] == pytest.approx(1 / 2)      # detection rate
    assert m["precision_attack"] == pytest.approx(1 / 2)
    assert m["roc_auc_attack"] == pytest.approx(roc_auc_score(y, score))
    assert m["pr_auc_attack"] == pytest.approx(average_precision_score(y, score))
    assert m["roc_auc_macro"] == pytest.approx(m["roc_auc_attack"])   # both one-vs-rest AUCs are equal
    assert m["normal_class"] == "normal" and m["missing_classes"] == [] and m["n_samples"] == 5
    assert set(SCALAR_KEYS) <= set(m)


def test_perfect_and_constant_models():
    y = np.array([0, 0, 1, 1, 1])
    perfect = compute_metrics(y, onehot_proba(y, 2), ["normal", "attack"])
    for k in SCALAR_KEYS:
        assert perfect[k] == pytest.approx(0.0 if k == "fpr" else 1.0), k

    # "everything is normal": no false alarms, but nothing detected
    always_normal = compute_metrics(y, onehot_proba([0] * 5, 2), ["normal", "attack"])
    assert always_normal["fpr"] == 0.0 and always_normal["recall_attack"] == 0.0
    assert math.isnan(always_normal["precision_attack"])        # no alarms at all: 0/0
    assert always_normal["per_class"]["attack"]["precision"] == 0.0   # present but never predicted -> 0
    assert always_normal["per_class"]["attack"]["f1"] == 0.0
    assert always_normal["accuracy"] == pytest.approx(2 / 5)


# ---------------------------------------------------------------- multiclass
def test_multiclass_matches_sklearn_and_uses_normal_index():
    rng = np.random.default_rng(0)
    classes = ["DoS", "Normal", "Worms", "Exploits"]           # Normal is NOT index 0
    y = rng.integers(0, 4, size=400)
    proba = rng.dirichlet(np.ones(4), size=400)
    proba[np.arange(400), y] += 0.3                             # better than chance
    proba /= proba.sum(axis=1, keepdims=True)
    pred = proba.argmax(1)
    m = compute_metrics(y, proba, classes)

    p, r, f, s = precision_recall_fscore_support(y, pred, labels=range(4), zero_division=0)
    for i, c in enumerate(classes):
        assert m["per_class"][c]["precision"] == pytest.approx(p[i])
        assert m["per_class"][c]["recall"] == pytest.approx(r[i])
        assert m["per_class"][c]["f1"] == pytest.approx(f[i])
        assert m["per_class"][c]["support"] == s[i]
        assert m["per_class"][c]["roc_auc"] == pytest.approx(roc_auc_score(y == i, proba[:, i]))
    assert m["f1_macro"] == pytest.approx(f1_score(y, pred, average="macro"))
    assert m["f1_weighted"] == pytest.approx(f1_score(y, pred, average="weighted"))
    assert m["roc_auc_macro"] == pytest.approx(roc_auc_score(y, proba, multi_class="ovr", average="macro"))
    assert np.array(m["confusion_matrix"]).sum() == 400

    is_normal = y == 1
    assert m["normal_class"] == "Normal"
    assert m["fpr"] == pytest.approx(((pred != 1) & is_normal).sum() / is_normal.sum())
    assert m["recall_attack"] == pytest.approx(((pred != 1) & ~is_normal).sum() / (~is_normal).sum())
    assert m["roc_auc_attack"] == pytest.approx(roc_auc_score(~is_normal, 1 - proba[:, 1]))


def test_missing_class_gives_nan_and_warning_not_crash():
    classes = ["Normal", "DoS", "Worms"]
    y = np.array([0, 0, 1, 1, 0, 1])                            # no Worms rows
    pred = np.array([0, 1, 1, 1, 0, 0])
    with pytest.warns(MissingClassWarning, match="Worms"):
        m = compute_metrics(y, onehot_proba(pred, 3), classes)
    worms = m["per_class"]["Worms"]
    assert worms["support"] == 0
    for k in ("recall", "f1", "roc_auc", "pr_auc"):
        assert math.isnan(worms[k]), k
    assert math.isnan(worms["precision"])                       # never predicted either: 0/0
    assert m["missing_classes"] == ["Worms"]
    # macro means use the two present classes only
    assert m["f1_macro"] == pytest.approx((m["per_class"]["Normal"]["f1"] + m["per_class"]["DoS"]["f1"]) / 2)
    assert np.isfinite(m["roc_auc_macro"]) and np.isfinite(m["accuracy"])
    assert any("Worms" in w for w in m["warnings"])


def test_missing_class_that_is_predicted_has_precision_zero():
    y = np.array([0, 1, 0, 1])
    pred = np.array([0, 1, 2, 1])                               # one row wrongly called Worms
    with pytest.warns(MissingClassWarning):
        m = compute_metrics(y, onehot_proba(pred, 3), ["Normal", "DoS", "Worms"])
    assert m["per_class"]["Worms"]["precision"] == 0.0
    assert math.isnan(m["per_class"]["Worms"]["recall"])
    assert m["fpr"] == pytest.approx(1 / 2)                     # that normal row raised an alarm


def test_no_normal_rows_and_no_normal_class():
    y = np.array([1, 1, 2])
    with pytest.warns(MissingClassWarning):
        m = compute_metrics(y, onehot_proba([1, 2, 2], 3), ["Normal", "DoS", "Worms"])
    assert math.isnan(m["fpr"]) and math.isnan(m["roc_auc_attack"])
    assert m["recall_attack"] == 1.0

    with pytest.warns(MissingClassWarning, match="normal"):
        m = compute_metrics(np.array([0, 1]), onehot_proba([0, 1], 2), ["a", "b"])
    assert math.isnan(m["fpr"]) and m["normal_class"] is None
    assert m["accuracy"] == 1.0
    # an explicit normal_class fixes it
    m = compute_metrics(np.array([0, 1]), onehot_proba([0, 1], 2), ["a", "b"], normal_class="a")
    assert m["fpr"] == 0.0


def test_find_normal_index():
    assert find_normal_index(["normal", "attack"]) == 0
    assert find_normal_index(["Analysis", "Normal"]) == 1
    assert find_normal_index(["x", "y"]) is None
    with pytest.raises(ValueError):
        find_normal_index(["x", "y"], normal_class="z")


@pytest.mark.parametrize("y, proba, msg", [
    (np.array([0, 3]), onehot_proba([0, 1], 2), "labels must be in"),
    (np.array([0, 1, 0]), onehot_proba([0, 1], 2), "1-D with 2 entries"),
    (np.array([0, 1]), np.array([[np.nan, 1.0], [0.5, 0.5]]), "NaN"),
    (np.array([0.0, 1.0]), onehot_proba([0, 1], 2), "integer"),
    (np.array([], dtype=int), np.zeros((0, 2)), "empty"),
    (np.array([0, 1]), np.array([0.2, 0.8]), "shape"),
])
def test_invalid_inputs_raise(y, proba, msg):
    with pytest.raises(ValueError, match=msg):
        compute_metrics(y, proba)


# ---------------------------------------------------------------- evaluate()
def _tiny_model():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Dropout(0.5), nn.Linear(8, 3))
    model.classes = ["Normal", "DoS", "Worms"]
    return model


def test_evaluate_torch_model_matches_compute_metrics():
    model = _tiny_model()
    rng = np.random.default_rng(1)
    X = rng.normal(size=(60, 4)).astype(np.float32)
    y = rng.integers(0, 3, size=60)
    model.train()
    m = evaluate(model, X, y)
    assert model.training                                      # mode restored
    model.eval()
    with torch.no_grad():
        proba = torch.softmax(model(torch.from_numpy(X)).double(), 1).numpy()   # dropout off
    expected = compute_metrics(y, proba, model.classes)
    assert m["classes"] == model.classes                       # names taken from model.classes
    for k in SCALAR_KEYS:
        assert m[k] == pytest.approx(expected[k], nan_ok=True), k
    assert m["confusion_matrix"] == expected["confusion_matrix"]
    # small batches give the same answer
    assert evaluate(model, X, y, batch_size=7)["f1_macro"] == pytest.approx(m["f1_macro"])


def test_evaluate_accepts_predict_proba_models():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(200, 5))
    y = (X[:, 0] > 0).astype(int)
    clf = LogisticRegression().fit(X, y)
    m = evaluate(clf, X, y, classes=["normal", "attack"])
    assert m["accuracy"] > 0.9 and m["roc_auc_attack"] > 0.9
    with pytest.raises(TypeError):
        evaluate(object(), X, y)


def test_to_jsonable_makes_strict_json():
    with pytest.warns(MissingClassWarning):
        m = compute_metrics(np.array([0, 0, 1]), onehot_proba([0, 1, 1], 3), ["Normal", "DoS", "Worms"])
    text = json.dumps(to_jsonable(m), allow_nan=False)          # would raise on NaN
    back = json.loads(text)
    assert back["per_class"]["Worms"]["recall"] is None
    assert to_jsonable({"a": np.int64(3), "b": np.float32(0.5), "c": np.array([1, 2])}) == {"a": 3, "b": 0.5, "c": [1, 2]}
