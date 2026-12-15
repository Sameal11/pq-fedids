"""Tests for pq_fedids.data.preprocess (Phase 3).

Synthetic tests always run. Tests marked `real_data` check the actual output
of `python scripts/preprocess.py data=unsw_nb15` and are skipped if it has not
been generated yet.
"""

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from pq_fedids.data.loader import PROJECT_ROOT
from pq_fedids.data.preprocess import (
    TabularPreprocessor,
    _row_hash,
    balanced_class_weights,
    clean_columns,
    clean_dataset,
    drop_invalid_rows,
    preprocess_dataset,
    resolve_conflicts,
    stratified_split,
)

SEED = 42
CATS = ["proto", "service", "state"]


def synthetic_raw(n: int = 900, seed: int = 0) -> pd.DataFrame:
    """UNSW-like table: identifiers, skewed numbers, categories, two labels."""
    rng = np.random.default_rng(seed)
    attack = rng.choice(["Normal", "DoS", "Exploits"], size=n, p=[0.5, 0.2, 0.3])
    return pd.DataFrame({
        "id": np.arange(1, n + 1),
        "dur": rng.exponential(1.0, n) ** 3,                 # heavy right tail
        "sbytes": rng.lognormal(6, 2, n).astype(np.int64),   # heavy right tail
        "swin": rng.choice([0, 255], n),                     # two values -> no log1p
        "ct_srv": rng.integers(1, 60, n),
        "stcpb": rng.integers(0, 2**32, n),
        "dtcpb": rng.integers(0, 2**32, n),
        "is_ftp_login": rng.choice([0, 1, 2, 4], n, p=[0.9, 0.06, 0.02, 0.02]),
        "proto": rng.choice(["tcp", "udp", "gre", "rsvp"], n, p=[0.6, 0.38, 0.01, 0.01]),
        "service": rng.choice(["-", "http", "dns"], n),
        "state": rng.choice(["FIN", "INT", "CON"], n),
        "attack_cat": attack,
        "label": (attack != "Normal").astype(np.int64),
    })


def data_cfg(**pp_overrides) -> dict:
    pp = {"drop_columns": ["id", "stcpb", "dtcpb"], "clip_upper": {"is_ftp_login": 1},
          "categorical_columns": CATS, "rare_categories": {"proto": 0.05}, "other_label": "other",
          "log1p_skew_threshold": 2.0, "drop_eval_rows_seen_in_train": True, **pp_overrides}
    return {"name": "synthetic", "label_column": "label", "attack_cat_column": "attack_cat",
            "stratify_column": "attack_cat", "test_size": 0.2, "val_size": 0.1, "preprocess": pp}


def raw_splits(df: pd.DataFrame, cfg: dict) -> dict:
    """The same cleaned, split (untransformed) rows that preprocess_dataset uses."""
    cleaned, _ = clean_dataset(df, cfg)
    return stratified_split(cleaned, "attack_cat", cfg["test_size"], cfg["val_size"], SEED)


# ---------------------------------------------------------------- cleaning
def test_drop_invalid_rows_counts_nan_and_inf():
    df = pd.DataFrame({"a": [1.0, np.nan, np.inf, 4.0], "b": ["x", "y", "z", None]})
    out, rep = drop_invalid_rows(df)
    assert len(out) == 1 and rep == {"rows_with_nan": 2, "rows_with_inf": 1, "removed": 3}


def test_clean_columns_drops_and_clips():
    df = pd.DataFrame({"id": [1, 2, 3], "is_ftp_login": [0, 2, 4], "x": [1, 2, 3]})
    out, rep = clean_columns(df, ["id"], {"is_ftp_login": 1})
    assert list(out.columns) == ["is_ftp_login", "x"]
    assert out["is_ftp_login"].tolist() == [0, 1, 1]
    assert rep["values_clipped"] == {"is_ftp_login": 2}
    with pytest.raises(ValueError, match="not in the data"):
        clean_columns(df, ["nope"], {})


def test_conflict_rules_remove_exactly_the_expected_rows():
    rows = (
        [(1, 1, 0, "Normal")] * 3                              # A: 2 extra copies
        + [(2, 2, 1, "DoS"), (2, 2, 0, "Normal")]               # B: label conflict, both go
        + [(3, 3, 1, "DoS")] * 2 + [(3, 3, 1, "Exploits")]       # A: 1 copy; C: DoS wins 2 vs 1
        + [(4, 4, 1, "DoS"), (4, 4, 1, "Exploits")]              # C: tie -> Exploits (rarer overall: 3 vs 4)
        + [(5, 5, 1, "Exploits")]                                # untouched
    )
    df = pd.DataFrame(rows, columns=["f1", "f2", "label", "attack_cat"])
    out, rep = resolve_conflicts(df, "label", "attack_cat")

    assert rep == {
        "rule_a_exact_duplicates_removed": 3,
        "rule_b_label_conflict_groups": 1,
        "rule_b_label_conflict_rows_removed": 2,
        "rule_c_attack_cat_conflict_groups": 2,
        "rule_c_attack_cat_conflict_rows_removed": 2,
        "rule_c_groups_decided_by_tie_break": 1,
    }
    kept = {(r.f1, r.attack_cat) for r in out.itertuples()}
    assert kept == {(1, "Normal"), (3, "DoS"), (4, "Exploits"), (5, "Exploits")}
    assert not out.duplicated(subset=["f1", "f2"]).any()


# ------------------------------------------------------------------- split
def test_splits_have_no_row_overlap_and_keep_all_classes():
    cfg = data_cfg()
    sp = raw_splits(synthetic_raw(), cfg)
    feats = [c for c in sp["train"].columns if c not in ("label", "attack_cat")]

    # Same original row never in two splits (by index and by feature values).
    idx = {s: set(df.index) for s, df in sp.items()}
    assert not (idx["train"] & idx["val"] or idx["train"] & idx["test"] or idx["val"] & idx["test"])
    hashes = {s: set(_row_hash(df, feats)) for s, df in sp.items()}
    assert not (hashes["train"] & hashes["val"] or hashes["train"] & hashes["test"]
                or hashes["val"] & hashes["test"])
    for df in sp.values():
        assert set(df["attack_cat"]) == {"Normal", "DoS", "Exploits"}


def test_split_is_reproducible_with_same_seed():
    cleaned, _ = clean_dataset(synthetic_raw(), data_cfg())
    a = stratified_split(cleaned, "attack_cat", 0.2, 0.1, SEED)
    b = stratified_split(cleaned, "attack_cat", 0.2, 0.1, SEED)
    assert all(a[s].index.equals(b[s].index) for s in a)


def test_transformed_splits_have_no_overlap():
    res = preprocess_dataset({"all": synthetic_raw()}, data_cfg(), SEED)
    feats = res.metadata["feature_columns"]
    hashes = {s: set(_row_hash(df, feats)) for s, df in res.splits.items()}
    assert not (hashes["train"] & hashes["val"] or hashes["train"] & hashes["test"]
                or hashes["val"] & hashes["test"])
    assert res.report["overlap_checks"]["transformed_feature_rows"] == {
        "train&val": 0, "train&test": 0, "val&test": 0}


# ------------------------------------------------------ fitted on train only
def test_scaler_is_fitted_on_train_only():
    cfg = data_cfg()
    raw = synthetic_raw()
    res = preprocess_dataset({"all": raw}, cfg, SEED)
    pre = res.preprocessor
    train = raw_splits(raw, cfg)["train"]

    assert pre.n_fit_rows_ == len(train) == len(res.splits["train"])
    assert pre.scaler_.n_samples_seen_ == len(train)
    expected_mean = pre._log_numeric(train[pre.numeric_columns_]).mean().to_numpy()
    np.testing.assert_allclose(pre.scaler_.mean_, expected_mean, rtol=1e-9)

    # Mean over ALL cleaned rows differs, so the check above can tell them apart.
    cleaned, _ = clean_dataset(raw, cfg)
    all_mean = pre._log_numeric(cleaned[pre.numeric_columns_]).mean().to_numpy()
    assert not np.allclose(pre.scaler_.mean_, all_mean, rtol=1e-6)

    # Train features are standardised; val/test only approximately.
    train_num = res.splits["train"][pre.numeric_columns_]
    np.testing.assert_allclose(train_num.mean(), 0, atol=1e-4)


def test_transform_reuses_train_statistics():
    train = pd.DataFrame({"x": np.arange(10.0), "c": ["a"] * 10})
    test = pd.DataFrame({"x": np.arange(100.0, 110.0), "c": ["a"] * 10})
    pre = TabularPreprocessor(categorical_columns=["c"], log1p_skew_threshold=99).fit(train)
    # If the scaler had been refitted on test, this mean would be ~0.
    assert pre.transform(test)["x"].mean() > 30


def test_rare_categories_learned_from_train_and_unseen_values_are_safe():
    train = pd.DataFrame({"x": [1.0, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                          "proto": ["tcp"] * 5 + ["udp"] * 4 + ["gre"],
                          "service": ["http"] * 10})
    test = pd.DataFrame({"x": [1.0, 2], "proto": ["icmp", "tcp"], "service": ["never_seen", "http"]})
    pre = TabularPreprocessor(categorical_columns=["proto", "service"],
                              rare_categories={"proto": 0.2}).fit(train)
    assert pre.kept_categories_ == {"proto": ["tcp", "udp"]}       # gre is 10% < 20%
    out = pre.transform(test)
    assert out.loc[0, "proto_other"] == 1.0                         # unseen proto -> other
    assert out.loc[0, "service_http"] == 0.0                        # unseen service -> all zero
    assert out.loc[1, "service_http"] == 1.0


def test_log1p_only_on_skewed_non_negative_columns():
    res = preprocess_dataset({"all": synthetic_raw()}, data_cfg(), SEED)
    cols = res.preprocessor.log1p_columns_
    assert {"dur", "sbytes"} <= set(cols)
    assert "swin" not in cols and "is_ftp_login" not in cols   # two distinct values


# ------------------------------------------------------------ class weights
def test_balanced_class_weights_formula():
    assert balanced_class_weights(pd.Series([0, 0, 0, 1])) == pytest.approx({"0": 4 / 6, "1": 2.0})


def test_class_weights_come_from_train():
    cfg = data_cfg()
    raw = synthetic_raw()
    res = preprocess_dataset({"all": raw}, cfg, SEED)
    train = raw_splits(raw, cfg)["train"]
    assert res.metadata["class_weights"]["attack_cat"] == pytest.approx(
        balanced_class_weights(train["attack_cat"]))


# ------------------------------------------------- real UNSW-NB15 output
PROCESSED = PROJECT_ROOT / "data" / "processed" / "unsw_nb15"
real_data = pytest.mark.skipif(not (PROCESSED / "train.parquet").exists(),
                               reason="run scripts/preprocess.py data=unsw_nb15 first")


@pytest.fixture(scope="module")
def real():
    meta = json.loads((PROCESSED / "metadata.json").read_text(encoding="utf-8"))
    splits = {s: pd.read_parquet(PROCESSED / f"{s}.parquet") for s in ("train", "val", "test")}
    return meta, splits, joblib.load(PROCESSED / "preprocessor.joblib")


@real_data
def test_real_splits_have_no_row_overlap(real):
    meta, splits, _ = real
    feats = meta["feature_columns"]
    h = {s: set(_row_hash(df, feats)) for s, df in splits.items()}
    assert len(h["train"] & h["val"]) == 0
    assert len(h["train"] & h["test"]) == 0
    assert len(h["val"] & h["test"]) == 0


@real_data
def test_real_scaler_fitted_on_train_only(real):
    meta, splits, pre = real
    assert pre.n_fit_rows_ == len(splits["train"]) == meta["rows"]["train"]
    assert pre.scaler_.n_samples_seen_ == len(splits["train"])
    np.testing.assert_allclose(splits["train"][pre.numeric_columns_].mean(), 0, atol=1e-3)


@real_data
def test_real_files_match_metadata(real):
    meta, splits, _ = real
    for df in splits.values():
        assert list(df.columns) == [*meta["feature_columns"], "label", "attack_cat"]
        assert (df[meta["feature_columns"]].dtypes == np.float32).all()
        assert not df.isna().any().any()
    assert set(meta["class_weights"]) == {"label", "attack_cat"}
