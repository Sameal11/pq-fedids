"""
preprocess.py - Phase 3: clean, split and transform a raw IDS dataset.

Pipeline (order matters for leakage):

  1. Combine the raw files and drop rows with NaN or infinite values.
  2. Column-only steps: drop identifier columns, clip documented-binary columns.
     (No statistics are learned, so doing this before the split is leak-free.)
  3. Duplicate / conflict rules on the final feature columns:
       A. remove exact duplicates;
       B. drop every group of identical features whose binary label differs;
       C. groups that differ only in attack_cat -> keep one row with the most
          common category (copies counted before rule A; ties go to the
          RARER category in the whole dataset, to protect minority classes).
     Afterwards every feature row is unique, so no record can sit in two splits.
  4. Stratified split on attack_cat: train/test, then validation from train.
  5. Fit TabularPreprocessor on TRAIN ONLY (rare-category grouping, log1p
     column choice, StandardScaler, one-hot encoder); transform all splits.
     5b. Optionally drop val/test rows whose transformed input equals an
     earlier split's row (grouping and float32 rounding can merge records).
  6. Class weights from TRAIN ONLY.

Entry points: `preprocess_dataset(frames, data_cfg, seed)` and
`save_processed(result, out_dir, report_path)`. Runner: scripts/preprocess.py.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.utils.validation import check_is_fitted

SPLIT_NAMES = ("train", "val", "test")


def _row_hash(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    """64-bit fingerprint per row over `cols` (used to group identical rows)."""
    return pd.util.hash_pandas_object(df[cols], index=False)


# --------------------------------------------------------------------------
# 1-3. Cleaning (before the split; learns no statistics)
# --------------------------------------------------------------------------
def drop_invalid_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Drop rows containing NaN or +/-inf in any column."""
    has_nan = df.isna().any(axis=1)
    numeric = df.select_dtypes("number")
    has_inf = pd.Series(np.isinf(numeric.to_numpy(dtype="float64")).any(axis=1), index=df.index)
    bad = has_nan | has_inf
    return df[~bad], {"rows_with_nan": int(has_nan.sum()), "rows_with_inf": int(has_inf.sum()),
                      "removed": int(bad.sum())}


def clean_columns(
    df: pd.DataFrame, drop_columns: list[str], clip_upper: Mapping[str, float]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Drop identifier columns and clip columns to an upper bound."""
    missing = [c for c in [*drop_columns, *clip_upper] if c not in df.columns]
    if missing:
        raise ValueError(f"Columns named in the preprocess config are not in the data: {missing}")
    out = df.drop(columns=list(drop_columns))
    clipped = {}
    for col, upper in clip_upper.items():
        clipped[col] = int((out[col] > upper).sum())
        out[col] = out[col].clip(upper=upper)
    return out, {"dropped_columns": list(drop_columns), "values_clipped": clipped}


def resolve_conflicts(df: pd.DataFrame, label: str, attack_cat: str) -> tuple[pd.DataFrame, dict[str, int]]:
    """Apply duplicate rules A, B and C (see module docstring)."""
    features = [c for c in df.columns if c not in (label, attack_cat)]
    work = df.assign(_h=_row_hash(df, features).to_numpy())

    # Counted BEFORE rule A: how often each (features, category) pair occurs,
    # and how common each category is overall (rule C tie-break: rarer wins).
    copies = work.groupby(["_h", attack_cat]).size().rename("_copies")
    global_freq = work[attack_cat].value_counts()

    # Rule A: exact duplicates (features + both labels identical).
    n_before = len(work)
    work = work.drop_duplicates(subset=[*features, label, attack_cat], keep="first")
    removed_a = n_before - len(work)

    # Rule B: identical features but different binary label -> drop whole group.
    n_labels = work.groupby("_h")[label].nunique()
    bad_groups = n_labels.index[n_labels > 1]
    in_bad = work["_h"].isin(bad_groups)
    removed_b = int(in_bad.sum())
    work = work[~in_bad]

    # Rule C: same features and label, different attack_cat -> keep one row.
    n_cats = work.groupby("_h")[attack_cat].transform("nunique")
    consistent, conflict = work[n_cats == 1], work[n_cats > 1]
    removed_c, groups_c, ties_c = 0, 0, 0
    if len(conflict):
        conflict = conflict.join(copies, on=["_h", attack_cat])
        conflict = conflict.assign(_global=conflict[attack_cat].map(global_freq))
        # Per group: most copies first; on a tie the globally rarer category
        # first; then alphabetical so the result is always deterministic.
        ranked = conflict.sort_values(["_h", "_copies", "_global", attack_cat],
                                      ascending=[True, False, True, True])
        winners = ranked.drop_duplicates("_h", keep="first")
        top_two = ranked.groupby("_h")["_copies"].head(2).groupby(ranked["_h"]).agg(list)
        ties_c = int(sum(len(v) == 2 and v[0] == v[1] for v in top_two))
        removed_c, groups_c = len(conflict) - len(winners), len(winners)
        work = pd.concat([consistent, winners.drop(columns=["_copies", "_global"])]).sort_index()

    out = work.drop(columns="_h")
    if out.duplicated(subset=features).any():  # guarantee for the split step
        raise RuntimeError("Duplicate feature rows remain after rules A-C")
    return out, {
        "rule_a_exact_duplicates_removed": int(removed_a),
        "rule_b_label_conflict_groups": int(len(bad_groups)),
        "rule_b_label_conflict_rows_removed": removed_b,
        "rule_c_attack_cat_conflict_groups": int(groups_c),
        "rule_c_attack_cat_conflict_rows_removed": int(removed_c),
        "rule_c_groups_decided_by_tie_break": ties_c,
    }


def clean_dataset(df: pd.DataFrame, data_cfg: Mapping[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run all cleaning steps in order and count what each one removes."""
    pp = data_cfg["preprocess"]
    label, attack_cat = data_cfg["label_column"], data_cfg["attack_cat_column"]
    report: dict[str, Any] = {"rows_in": len(df)}

    df, report["invalid_rows"] = drop_invalid_rows(df)
    df, report["columns"] = clean_columns(df, list(pp.get("drop_columns", [])),
                                          dict(pp.get("clip_upper", {}) or {}))
    df, report["duplicates"] = resolve_conflicts(df, label, attack_cat)
    report["rows_out"] = len(df)
    return df.reset_index(drop=True), report


# --------------------------------------------------------------------------
# 4. Split
# --------------------------------------------------------------------------
def stratified_split(
    df: pd.DataFrame, stratify_col: str, test_size: float, val_size: float, seed: int
) -> dict[str, pd.DataFrame]:
    """train/test split, then validation taken from the training part.

    `val_size` is a share of the training part (0.1 -> overall 72/8/20).
    Stratifying keeps each class's share the same in every split.
    """
    for name, v in (("test_size", test_size), ("val_size", val_size)):
        if not 0 < v < 1:
            raise ValueError(f"{name} must be between 0 and 1, got {v}")
    try:
        train_full, test = train_test_split(df, test_size=test_size, stratify=df[stratify_col],
                                            random_state=seed)
        train, val = train_test_split(train_full, test_size=val_size,
                                      stratify=train_full[stratify_col], random_state=seed)
    except ValueError as e:  # usually a class with too few rows to stratify
        raise ValueError(f"Stratified split on {stratify_col!r} failed: {e}") from e
    return {"train": train, "val": val, "test": test}


# --------------------------------------------------------------------------
# 5. Preprocessor fitted on train only
# --------------------------------------------------------------------------
class TabularPreprocessor(TransformerMixin, BaseEstimator):
    """Turn a cleaned feature DataFrame into a float32 model input.

    fit() learns, from the rows it is given (train only):
      - kept_categories_: values of each rare-grouped column with at least
        the configured share of rows; everything else becomes `other_label`;
      - log1p_columns_: numeric columns that are non-negative, have more than
        two distinct values and skew > log1p_skew_threshold;
      - scaler_: StandardScaler on all numeric columns (after log1p);
      - encoder_: one-hot encoder for the categorical columns. Categories never
        seen in train become all-zero rows instead of an error.
    transform() applies exactly these learned settings to any split.
    """

    def __init__(self, categorical_columns=(), rare_categories=None, other_label="other",
                 log1p_skew_threshold=2.0):
        self.categorical_columns = categorical_columns
        self.rare_categories = rare_categories
        self.other_label = other_label
        self.log1p_skew_threshold = log1p_skew_threshold

    def fit(self, X: pd.DataFrame, y=None) -> "TabularPreprocessor":
        cats = list(self.categorical_columns)
        missing = [c for c in cats if c not in X.columns]
        if missing:
            raise ValueError(f"Categorical columns not found: {missing}")
        self.input_columns_ = list(X.columns)
        self.numeric_columns_ = [c for c in X.columns if c not in cats]
        not_numeric = [c for c in self.numeric_columns_ if not pd.api.types.is_numeric_dtype(X[c])]
        if not_numeric:
            raise ValueError(f"Non-numeric columns must be listed as categorical: {not_numeric}")

        self.kept_categories_ = {}
        for col, min_share in dict(self.rare_categories or {}).items():
            share = X[col].astype(str).value_counts(normalize=True)
            self.kept_categories_[col] = sorted(share.index[share >= min_share])

        num = X[self.numeric_columns_]
        self.log1p_columns_ = [
            c for c in self.numeric_columns_
            if num[c].min() >= 0 and num[c].nunique() > 2 and num[c].skew() > self.log1p_skew_threshold
        ]
        self.scaler_ = StandardScaler().fit(self._log_numeric(num))
        self.encoder_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
        encoded_names: list[str] = []
        if cats:
            self.encoder_.fit(self._group_rare(X[cats]))
            encoded_names = list(self.encoder_.get_feature_names_out(cats))
        self.feature_names_out_ = [*self.numeric_columns_, *encoded_names]
        self.n_fit_rows_ = len(X)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "scaler_")
        missing = [c for c in self.input_columns_ if c not in X.columns]
        if missing:
            raise ValueError(f"Columns missing at transform time: {missing}")
        parts = [self.scaler_.transform(self._log_numeric(X[self.numeric_columns_])).astype(np.float32)]
        cats = list(self.categorical_columns)
        if cats:
            parts.append(self.encoder_.transform(self._group_rare(X[cats])))
        return pd.DataFrame(np.hstack(parts), columns=self.feature_names_out_, index=X.index)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        check_is_fitted(self, "feature_names_out_")
        return np.asarray(self.feature_names_out_, dtype=object)

    # -- helpers --------------------------------------------------------
    def _log_numeric(self, num: pd.DataFrame) -> pd.DataFrame:
        """log1p on the chosen columns. Negative values (never seen in train
        for these columns) are clipped to 0 so log1p is always defined."""
        out = num.astype("float64")
        if self.log1p_columns_:
            out[self.log1p_columns_] = np.log1p(out[self.log1p_columns_].clip(lower=0))
        return out

    def _group_rare(self, cat_df: pd.DataFrame) -> pd.DataFrame:
        out = cat_df.astype(str).astype(object)
        for col, kept in self.kept_categories_.items():
            out[col] = out[col].where(out[col].isin(kept), self.other_label)
        return out


# --------------------------------------------------------------------------
# 6. Class balance and weights
# --------------------------------------------------------------------------
def balanced_class_weights(y: pd.Series) -> dict[str, float]:
    """weight_c = n_samples / (n_classes * count_c). Rare classes weigh more."""
    classes = np.unique(np.asarray(y))
    weights = compute_class_weight("balanced", classes=classes, y=np.asarray(y))
    return {str(c): float(w) for c, w in zip(classes, weights)}


def class_balance(df: pd.DataFrame, columns: list[str]) -> dict[str, dict[str, dict[str, float]]]:
    out = {}
    for col in columns:
        counts = df[col].value_counts().sort_index()
        out[col] = {str(k): {"count": int(v), "percent": round(100 * v / len(df), 4)}
                    for k, v in counts.items()}
    return out


def split_overlap(splits: Mapping[str, pd.DataFrame], columns: list[str]) -> dict[str, int]:
    """Rows of the second split whose values over `columns` also occur in the first."""
    hashes = {s: set(_row_hash(df, columns)) for s, df in splits.items()}
    names = list(splits)
    return {f"{a}&{b}": len(hashes[a] & hashes[b])
            for i, a in enumerate(names) for b in names[i + 1:]}


# --------------------------------------------------------------------------
# Whole pipeline
# --------------------------------------------------------------------------
@dataclass
class PreprocessResult:
    splits: dict[str, pd.DataFrame]   # float32 features + label + attack_cat
    preprocessor: TabularPreprocessor
    report: dict[str, Any]
    metadata: dict[str, Any]


def preprocess_dataset(frames: Mapping[str, pd.DataFrame], data_cfg: Mapping[str, Any],
                       seed: int) -> PreprocessResult:
    """Run steps 1-6 on the raw files in `frames` (e.g. {"train": df, "test": df})."""
    label, attack_cat = data_cfg["label_column"], data_cfg["attack_cat_column"]
    pp = data_cfg["preprocess"]
    combined = pd.concat(list(frames.values()), ignore_index=True)

    cleaned, cleaning = clean_dataset(combined, data_cfg)
    raw_splits = stratified_split(cleaned, data_cfg.get("stratify_column", attack_cat),
                                  float(data_cfg["test_size"]), float(data_cfg["val_size"]), int(seed))
    feature_cols = [c for c in cleaned.columns if c not in (label, attack_cat)]

    pre = TabularPreprocessor(
        categorical_columns=list(pp.get("categorical_columns", [])),
        rare_categories=dict(pp.get("rare_categories", {}) or {}),
        other_label=pp.get("other_label", "other"),
        log1p_skew_threshold=float(pp.get("log1p_skew_threshold", 2.0)),
    ).fit(raw_splits["train"][feature_cols])          # <- TRAIN ONLY

    transformed = {name: pre.transform(df[feature_cols]) for name, df in raw_splits.items()}

    # 5b. Different raw records can become the same model input (rare-category
    # grouping, float32 rounding). Remove such repeats from val/test so the
    # model is never scored on an input it trained on. Nothing is fitted here.
    eval_rows_dropped = {}
    if pp.get("drop_eval_rows_seen_in_train", True):
        seen = set(_row_hash(transformed["train"], pre.feature_names_out_))
        for name in ("val", "test"):
            h = _row_hash(transformed[name], pre.feature_names_out_)
            keep = ~h.isin(seen).to_numpy()
            eval_rows_dropped[name] = int((~keep).sum())
            seen |= set(h[keep])
            transformed[name], raw_splits[name] = transformed[name][keep], raw_splits[name][keep]

    splits = {}
    for name, X in transformed.items():
        X = X.copy()
        X[label] = raw_splits[name][label].to_numpy(dtype=np.int64)
        X[attack_cat] = raw_splits[name][attack_cat].astype(str).to_numpy()
        splits[name] = X.reset_index(drop=True)

    train = raw_splits["train"]
    class_weights = {label: balanced_class_weights(train[label]),
                     attack_cat: balanced_class_weights(train[attack_cat])}

    # Facts about how the train-fitted settings meet val/test.
    applied = {}
    for name, df in raw_splits.items():
        info = {f"{col}_grouped_to_{pre.other_label}": int((~df[col].astype(str).isin(kept)).sum())
                for col, kept in pre.kept_categories_.items()}
        for col, known in zip(pre.categorical_columns, pre.encoder_.categories_):
            if col not in pre.kept_categories_:
                info[f"{col}_unseen_in_train"] = int((~df[col].astype(str).isin(known)).sum())
        info["negative_values_clipped_before_log1p"] = int((df[pre.log1p_columns_] < 0).sum().sum())
        applied[name] = info

    report = {
        "dataset": data_cfg["name"],
        "seed": int(seed),
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cleaning": cleaning,
        "eval_rows_dropped_as_seen_in_train": eval_rows_dropped,
        "rows": {"raw_combined": len(combined), "cleaned": len(cleaned),
                 **{s: len(df) for s, df in splits.items()}},
        "class_balance": {"raw_combined": class_balance(combined, [label, attack_cat]),
                          "cleaned": class_balance(cleaned, [label, attack_cat]),
                          **{s: class_balance(df, [label, attack_cat]) for s, df in raw_splits.items()}},
        "class_weights_from_train": class_weights,
        "preprocessor": {
            "fitted_on_rows": pre.n_fit_rows_,
            "n_features_out": len(pre.feature_names_out_),
            "numeric_columns": pre.numeric_columns_,
            "log1p_columns": pre.log1p_columns_,
            "kept_categories": pre.kept_categories_,
            "one_hot_categories": {c: [str(v) for v in cats]
                                   for c, cats in zip(pre.categorical_columns, pre.encoder_.categories_)},
            "applied_to_splits": applied,
        },
        "overlap_checks": {
            "cleaned_feature_rows": split_overlap(raw_splits, feature_cols),
            "transformed_feature_rows": split_overlap(splits, pre.feature_names_out_),
        },
    }
    metadata = {
        "dataset": data_cfg["name"],
        "seed": int(seed),
        "feature_columns": pre.feature_names_out_,
        "label_column": label,
        "attack_cat_column": attack_cat,
        "label_classes": sorted(int(v) for v in cleaned[label].unique()),
        "attack_cat_classes": sorted(str(v) for v in cleaned[attack_cat].unique()),
        "class_weights": class_weights,
        "rows": {s: len(df) for s, df in splits.items()},
    }
    return PreprocessResult(splits=splits, preprocessor=pre, report=report, metadata=metadata)


def save_processed(result: PreprocessResult, out_dir: Path, report_path: Path,
                   extra: Mapping[str, Any] | None = None) -> dict[str, Path]:
    """Write <split>.parquet, preprocessor.joblib, metadata.json and the report.
    `extra` (e.g. the resolved config) is stored in both JSON files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    paths = {s: out_dir / f"{s}.parquet" for s in result.splits}
    for s, df in result.splits.items():
        df.to_parquet(paths[s], index=False)
    paths["preprocessor"] = out_dir / "preprocessor.joblib"
    joblib.dump(result.preprocessor, paths["preprocessor"])

    extra = dict(extra or {})
    paths["metadata"] = out_dir / "metadata.json"
    paths["metadata"].write_text(json.dumps({**result.metadata, **extra}, indent=2), encoding="utf-8")
    paths["report"] = report_path
    report_path.write_text(json.dumps({**result.report, **extra}, indent=2), encoding="utf-8")
    return paths
