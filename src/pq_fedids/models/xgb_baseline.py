"""
xgb_baseline.py - XGBoost centralized baseline (guide Section 6: "Random forest
or XGBoost - centralized baseline. Strong on tabular data but not natural to
train federated").

NOT a federated model: build_model() never returns it and pq_fedids.models
does not import this module, so Person B's Flower code never depends on
xgboost. Only scripts/train_centralized.py (model=xgboost) uses it.

    from pq_fedids.models.xgb_baseline import fit_xgboost, predict_proba, feature_importance

    model, history = fit_xgboost(cfg, (X_tr, y_tr), (X_val, y_val), class_weights=None, seed=42)
    proba = predict_proba(model, X_test)          # (n, num_classes), best number of trees
    compute_metrics(y_test, proba, classes)       # same metrics as the MLP

Early stopping uses VALIDATION MACRO F1 (custom metric), the same criterion as
the MLP, rather than XGBoost's default log-loss.

Sample weights (optional, per cfg.model.loss.use_class_weights for the task):
row i gets the class weight of its label, w[y_i], from the same capped global
class weights as the MLP; then all row weights are rescaled to mean 1. The
rescaling matters for trees: min_child_weight and reg_lambda act on SUMS of
(weighted) hessians, so without it the weighted model would be regularised
differently from the unweighted one.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

XGB_DEFAULTS: dict[str, Any] = {
    "n_estimators": 1000, "learning_rate": 0.1, "max_depth": 6, "subsample": 0.8,
    "colsample_bytree": 0.8, "tree_method": "hist", "early_stopping_rounds": 50,
    "min_child_weight": 1.0, "reg_lambda": 1.0, "n_jobs": -1,
}
TREE_PARAM_KEYS = tuple(XGB_DEFAULTS)


def _import_xgboost():
    try:
        import xgboost
    except ImportError as exc:   # pragma: no cover - xgboost is in requirements.txt
        raise ImportError("xgboost is not installed: pip install -r requirements.txt") from exc
    return xgboost


def xgb_settings(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Tree settings from cfg.model (falling back to XGB_DEFAULTS), validated."""
    m = cfg["model"]
    s = {k: m.get(k, v) for k, v in XGB_DEFAULTS.items()}
    s["n_estimators"], s["max_depth"] = int(s["n_estimators"]), int(s["max_depth"])
    s["early_stopping_rounds"], s["n_jobs"] = int(s["early_stopping_rounds"]), int(s["n_jobs"])
    for k in ("learning_rate", "subsample", "colsample_bytree", "min_child_weight", "reg_lambda"):
        s[k] = float(s[k])
    if s["n_estimators"] < 1 or s["early_stopping_rounds"] < 1:
        raise ValueError("model.n_estimators and model.early_stopping_rounds must be >= 1")
    if not (0 < s["subsample"] <= 1 and 0 < s["colsample_bytree"] <= 1):
        raise ValueError("model.subsample and model.colsample_bytree must be in (0, 1]")
    if s["tree_method"] not in ("hist", "approx", "exact"):
        raise ValueError(f"model.tree_method must be hist, approx or exact, got {s['tree_method']!r}")
    return s


def val_macro_f1_error(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """1 - macro F1 (classes present in y_true), for XGBoost early stopping,
    which minimises a callable metric. Same F1 definition as compute_metrics."""
    from sklearn.metrics import f1_score
    score = np.asarray(y_score)
    pred = score.argmax(axis=1) if score.ndim == 2 else (score > 0.5).astype(int)
    y = np.asarray(y_true).astype(int)
    return 1.0 - float(f1_score(y, pred, labels=np.unique(y), average="macro", zero_division=0))


def build_xgboost(cfg: Mapping[str, Any], num_classes: int, seed: int | None = None):
    """An unfitted xgboost.XGBClassifier from cfg.model; random_state = seed (or cfg.seed),
    which drives the row (subsample) and column (colsample_bytree) sampling."""
    xgb = _import_xgboost()
    s = xgb_settings(cfg)
    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes}")
    objective = "binary:logistic" if num_classes == 2 else "multi:softprob"
    return xgb.XGBClassifier(
        objective=objective, n_estimators=s["n_estimators"], learning_rate=s["learning_rate"],
        max_depth=s["max_depth"], subsample=s["subsample"], colsample_bytree=s["colsample_bytree"],
        tree_method=s["tree_method"], min_child_weight=s["min_child_weight"], reg_lambda=s["reg_lambda"],
        early_stopping_rounds=s["early_stopping_rounds"], eval_metric=val_macro_f1_error,
        random_state=int(cfg["seed"] if seed is None else seed), n_jobs=s["n_jobs"], device="cpu",
        importance_type="total_gain",
    )


def sample_weights(y: np.ndarray, class_weights: Sequence[float]) -> np.ndarray:
    """Row weights w[y_i], rescaled to mean 1 over the rows (see module docstring)."""
    w = np.asarray(class_weights, dtype=np.float64)
    y = np.asarray(y)
    if y.size == 0:
        raise ValueError("y is empty")
    if y.min() < 0 or y.max() >= len(w):
        raise ValueError(f"labels must be in [0, {len(w) - 1}]")
    rows = w[y]
    if not np.all(np.isfinite(rows)) or rows.sum() <= 0:
        raise ValueError("class weights give non-finite or all-zero row weights")
    return rows / rows.mean()


def fit_xgboost(cfg: Mapping[str, Any], train: tuple[np.ndarray, np.ndarray],
                val: tuple[np.ndarray, np.ndarray], class_weights: Sequence[float] | None = None,
                seed: int | None = None, num_classes: int | None = None):
    """Fit with early stopping on (X_val, y_val) macro F1.

    class_weights: None = unweighted; else one weight per class (sample_weights()).
    Returns (model, history) where history[i] = val macro F1 after i+1 trees
    (boosting rounds); model.best_iteration is the 0-based best round.
    """
    (X, y), (Xv, yv) = train, val
    C = int(num_classes if num_classes is not None else max(int(y.max()), int(yv.max())) + 1)
    missing = sorted(set(range(C)) - set(np.unique(y).tolist()))
    if missing:
        raise ValueError(f"XGBoost needs every class in the training data; class indices {missing} are missing")
    model = build_xgboost(cfg, C, seed)
    sw = None if class_weights is None else sample_weights(y, class_weights)
    model.fit(X, y, sample_weight=sw, eval_set=[(Xv, yv)], verbose=False)
    errors = model.evals_result()["validation_0"][val_macro_f1_error.__name__]
    return model, [1.0 - e for e in errors]


def best_n_trees(model) -> int:
    """Number of boosting rounds actually used for prediction (best round + 1)."""
    best = getattr(model, "best_iteration", None)
    return int(best) + 1 if best is not None else int(model.get_booster().num_boosted_rounds())


def predict_proba(model, X: np.ndarray) -> np.ndarray:
    """(n, num_classes) float64 probabilities from the best number of rounds.
    XGBoost computes in float32, so rows are renormalised to sum to exactly 1."""
    p = np.asarray(model.predict_proba(X, iteration_range=(0, best_n_trees(model))), dtype=np.float64)
    return p / p.sum(axis=1, keepdims=True)


def feature_importance(model, feature_names: Sequence[str]) -> pd.Series:
    """Share of total split gain per feature (sums to 1), largest first, from
    the trees used for prediction only (the rounds after the best one are
    ignored). Features never used in a split get 0."""
    booster = model.get_booster()[0:best_n_trees(model)]        # slice by boosting round
    scores = booster.get_score(importance_type="total_gain")    # keys f0, f1, ... (fitted on arrays)
    names = list(feature_names)
    n_model = booster.num_features()
    if n_model != len(names):
        raise ValueError(f"model has {n_model} features but {len(names)} feature names were given")
    imp = np.array([scores.get(f"f{i}", 0.0) for i in range(len(names))], dtype=np.float64)
    total = imp.sum()
    imp = imp / total if total > 0 else imp
    return pd.Series(imp, index=names, name="gain_share").sort_values(ascending=False)
