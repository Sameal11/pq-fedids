"""
metrics.py - detection metrics for every model in the project (guide Section 9).

    from pq_fedids.evaluation.metrics import evaluate, compute_metrics

    m = evaluate(model, X_test, y_test)          # PyTorch model (or anything with predict_proba)
    m["f1_macro"], m["fpr"], m["per_class"]["Worms"]["recall"], m["confusion_matrix"]

    m = compute_metrics(y_true, proba, classes)  # when you already have probabilities (XGBoost, FL server)

Works the same for binary (classes ["normal", "attack"]) and multiclass
(UNSW-NB15 attack_cat) tasks: the model always outputs one probability per class.

Returned keys
-------------
  accuracy
  precision_macro, recall_macro, f1_macro    mean over the classes PRESENT in y
  f1_weighted                                weighted by support
  roc_auc_macro, pr_auc_macro                one-vs-rest per class, mean over present classes
  -- attack vs normal (what an IDS operator sees; predicted class != normal = alarm) --
  fpr                 false alarm rate: normal flows predicted as any attack / all normal flows
  recall_attack       detection rate: attack flows predicted as any attack / all attack flows
  precision_attack    share of alarms that are real attacks
  roc_auc_attack, pr_auc_attack   score = 1 - P(normal); threshold-independent
  per_class           {class: {precision, recall, f1, fpr, roc_auc, pr_auc, support}}
  confusion_matrix    rows = true class, columns = predicted class, in `classes` order
  classes, normal_class, n_samples, missing_classes, warnings

Undefined values are NaN, never a crash:
  * a class with no rows in y: its recall, F1, ROC-AUC and PR-AUC are NaN, it is
    left out of the macro means, listed in `missing_classes`, and a
    MissingClassWarning is raised (local validation sets of skewed FL clients
    often miss rare attacks);
  * no normal rows (or no attack rows): FPR / attack AUCs are NaN with a warning.
A class that IS present but never predicted gets precision 0 (not NaN): the
model failed on it, and that must lower the score.

When saving to JSON use to_jsonable(), which turns NaN into null.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

NAN = float("nan")


class MissingClassWarning(UserWarning):
    """A metric is undefined because a class has no rows in y."""


def _div(num: float, den: float) -> float:
    return float(num) / float(den) if den > 0 else NAN


def _nanmean(values: Sequence[float]) -> float:
    vals = [v for v in values if not math.isnan(v)]
    return float(np.mean(vals)) if vals else NAN


def find_normal_index(classes: Sequence[str], normal_class: str | None = None) -> int | None:
    """Index of the benign class: `normal_class` if given, else the class named
    'normal' (any case) - "normal" in binary, "Normal" in UNSW-NB15 multiclass."""
    names = [str(c) for c in classes]
    if normal_class is not None:
        if str(normal_class) not in names:
            raise ValueError(f"normal_class {normal_class!r} is not one of {names}")
        return names.index(str(normal_class))
    lowered = [c.lower() for c in names]
    return lowered.index("normal") if "normal" in lowered else None


def _binary_auc(y_bin: np.ndarray, score: np.ndarray) -> tuple[float, float]:
    """(ROC-AUC, PR-AUC) for a 0/1 target; NaN when only one value is present."""
    if y_bin.min() == y_bin.max():
        return NAN, NAN
    return float(roc_auc_score(y_bin, score)), float(average_precision_score(y_bin, score))


def compute_metrics(y_true: Sequence[int] | np.ndarray, proba: np.ndarray,
                    classes: Sequence[str] | None = None,
                    normal_class: str | None = None) -> dict[str, Any]:
    """All detection metrics from true labels and predicted class probabilities.

    Args:
        y_true:       int class indices, shape (n,).
        proba:        shape (n, num_classes); row i = probabilities for sample i.
                      Predicted class = argmax (threshold 0.5 for binary).
        classes:      class names in index order (default class_0, class_1, ...).
        normal_class: name of the benign class (default: the one named "normal").
    """
    y = np.asarray(y_true)
    p = np.asarray(proba, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] < 2:
        raise ValueError(f"proba must have shape (n, num_classes>=2), got {p.shape}")
    if y.ndim != 1 or len(y) != len(p):
        raise ValueError(f"y_true must be 1-D with {len(p)} entries, got shape {y.shape}")
    if len(y) == 0:
        raise ValueError("cannot compute metrics on an empty set")
    if not np.issubdtype(y.dtype, np.integer):
        raise ValueError(f"y_true must hold integer class indices, got dtype {y.dtype}")
    if not np.isfinite(p).all():
        raise ValueError("proba contains NaN or inf (did training diverge?)")
    n_classes = p.shape[1]
    if y.min() < 0 or y.max() >= n_classes:
        raise ValueError(f"labels must be in [0, {n_classes - 1}], got [{y.min()}, {y.max()}]")
    names = [str(c) for c in classes] if classes is not None else [f"class_{i}" for i in range(n_classes)]
    if len(names) != n_classes:
        raise ValueError(f"{len(names)} class names for {n_classes} probability columns")

    n = len(y)
    pred = p.argmax(axis=1)
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    tp = np.diag(cm)
    support = cm.sum(axis=1)       # true rows per class
    predicted = cm.sum(axis=0)     # predicted rows per class
    notes: list[str] = []

    missing = [names[c] for c in range(n_classes) if support[c] == 0]
    if missing:
        notes.append(f"classes with no rows in y (their recall/F1/AUC are NaN, left out of macro means): {missing}")

    per_class: dict[str, dict[str, float]] = {}
    for c, name in enumerate(names):
        present = support[c] > 0
        prec = _div(tp[c], predicted[c]) if predicted[c] > 0 else (0.0 if present else NAN)
        rec = _div(tp[c], support[c])
        if present:
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        else:
            f1 = NAN
        fp = predicted[c] - tp[c]
        fpr_c = _div(fp, n - support[c])            # one-vs-rest false positive rate
        roc_c, pr_c = _binary_auc((y == c).astype(int), p[:, c]) if present else (NAN, NAN)
        per_class[name] = {"precision": prec, "recall": rec, "f1": float(f1), "fpr": fpr_c,
                           "roc_auc": roc_c, "pr_auc": pr_c, "support": int(support[c])}

    present_names = [nm for c, nm in enumerate(names) if support[c] > 0]
    f1s = [per_class[nm]["f1"] for nm in present_names]
    out: dict[str, Any] = {
        "accuracy": float(tp.sum() / n),
        "precision_macro": _nanmean([per_class[nm]["precision"] for nm in present_names]),
        "recall_macro": _nanmean([per_class[nm]["recall"] for nm in present_names]),
        "f1_macro": _nanmean(f1s),
        "f1_weighted": float(sum(per_class[nm]["f1"] * per_class[nm]["support"] for nm in present_names) / n),
        "roc_auc_macro": _nanmean([per_class[nm]["roc_auc"] for nm in present_names]),
        "pr_auc_macro": _nanmean([per_class[nm]["pr_auc"] for nm in present_names]),
    }

    # Attack vs normal: an alarm is any prediction other than the normal class.
    k = find_normal_index(names, normal_class)
    if k is None:
        notes.append(f"no class named 'normal' in {names}: attack-vs-normal metrics are NaN "
                     f"(pass normal_class=...)")
        att = dict.fromkeys(("fpr", "recall_attack", "precision_attack", "roc_auc_attack", "pr_auc_attack"), NAN)
    else:
        is_attack, alarm = y != k, pred != k
        n_normal, n_attack = int((~is_attack).sum()), int(is_attack.sum())
        if n_normal == 0:
            notes.append("no normal rows in y: fpr and attack AUCs are NaN")
        if n_attack == 0:
            notes.append("no attack rows in y: recall_attack and attack AUCs are NaN")
        roc_a, pr_a = _binary_auc(is_attack.astype(int), 1.0 - p[:, k])
        att = {
            "fpr": _div(int((alarm & ~is_attack).sum()), n_normal),
            "recall_attack": _div(int((alarm & is_attack).sum()), n_attack),
            "precision_attack": _div(int((alarm & is_attack).sum()), int(alarm.sum())),
            "roc_auc_attack": roc_a, "pr_auc_attack": pr_a,
        }
    out.update(att)
    out.update({
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "classes": names,
        "normal_class": names[k] if k is not None else None,
        "n_samples": int(n),
        "missing_classes": missing,
        "warnings": notes,
    })
    for msg in notes:
        warnings.warn(msg, MissingClassWarning, stacklevel=2)
    return out


def evaluate(model: Any, X: np.ndarray, y: Sequence[int] | np.ndarray,
             classes: Sequence[str] | None = None, normal_class: str | None = None,
             batch_size: int = 4096, device: str | None = None) -> dict[str, Any]:
    """Metrics of `model` on (X, y) - the interface promised to Person B and C.

    model: a PyTorch nn.Module returning logits (softmax is applied here), or
           any object with predict_proba(X) (scikit-learn / XGBoost, Phase 7).
    classes: defaults to model.classes (set by build_model), else class_0, ...
    The model's train/eval mode is restored afterwards.
    """
    from torch import nn  # local import: compute_metrics alone needs no torch

    if isinstance(model, nn.Module):
        from pq_fedids.models.training import predict_proba
        proba = predict_proba(model, X, batch_size=batch_size, device=device)
    elif hasattr(model, "predict_proba"):
        proba = np.asarray(model.predict_proba(X))
    else:
        raise TypeError(f"evaluate() needs an nn.Module or an object with predict_proba, got {type(model)}")
    if classes is None:
        classes = getattr(model, "classes", None)
    return compute_metrics(np.asarray(y), proba, classes, normal_class)


def to_jsonable(obj: Any) -> Any:
    """Recursively convert NumPy types to Python and NaN/inf to None (valid JSON)."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    return obj


# Scalar keys, in the order reports show them.
SCALAR_KEYS = ("accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted",
               "roc_auc_macro", "pr_auc_macro", "fpr", "recall_attack", "precision_attack",
               "roc_auc_attack", "pr_auc_attack")
