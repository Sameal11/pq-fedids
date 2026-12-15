"""
explore_data.py - Phase 2: describe a raw dataset WITHOUT changing it.

Reports shape, column types, missing and infinite values, duplicates (within
each file and between the official train/test files), label consistency and
the class distribution of `label` and `attack_cat`.

Usage (from the project root, venv active):
    python scripts/explore_data.py data=unsw_nb15

Outputs:
    results/reports/<name>_exploration.md       human-readable report
    results/reports/<name>_exploration.json     all numbers + the resolved config
    results/reports/<name>_columns.csv          one row per column per split
    results/figures/<name>_label_distribution.png
    results/figures/<name>_attack_cat_distribution.png
    results/logs/<name>_exploration.log
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import hydra
import matplotlib

matplotlib.use("Agg")  # write PNG files; no window needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402
from omegaconf import DictConfig, OmegaConf  # noqa: E402

from pq_fedids.data.loader import (  # noqa: E402
    load_feature_descriptions,
    load_raw_dataset,
    resolve_path,
)
from pq_fedids.utils.seed import set_seed  # noqa: E402

log = logging.getLogger("explore_data")

SPLITS = ("train", "test")
SPLIT_NAMES = {"train": "Training file", "test": "Testing file", "all": "Both files"}

# Chart colours (validated reference palette, light surface).
SERIES = {"train": "#2a78d6", "test": "#eb6834"}
INK, INK_2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"


# --------------------------------------------------------------------------
# Measurements (pure functions: DataFrame in, numbers out)
# --------------------------------------------------------------------------
def column_summary(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column: dtype, numeric/text, distinct values, missing,
    infinite, min and max. Infinity only exists in numeric columns."""
    rows = []
    for col in df.columns:
        s = df[col]
        numeric = pd.api.types.is_numeric_dtype(s)
        n_inf = int(np.isinf(s.to_numpy(dtype="float64", na_value=np.nan)).sum()) if numeric else 0
        rows.append({
            "column": col,
            "dtype": str(s.dtype),
            "kind": "numeric" if numeric else "text",
            "n_unique": int(s.nunique(dropna=True)),
            "n_missing": int(s.isna().sum()),
            "n_inf": n_inf,
            "min": s.min() if numeric else None,
            "max": s.max() if numeric else None,
        })
    return pd.DataFrame(rows)


def _row_hash(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    """64-bit fingerprint of each row over `cols` (fast duplicate detection)."""
    return pd.util.hash_pandas_object(df[cols], index=False)


def duplicate_stats(df: pd.DataFrame, id_col: str | None, label_cols: list[str]) -> dict[str, int]:
    """Duplicate counts. 'Extra copies' = rows that repeat an earlier row.

    - exact:          all columns identical (including the row id)
    - ignoring_id:    identical except for the row id
    - features_only:  identical features, labels ignored
    - conflicting_*:  rows in a group of identical features whose label
                      (or attack_cat) is not the same for every row
    """
    no_id = [c for c in df.columns if c != id_col]
    features = [c for c in no_id if c not in label_cols]
    h_feat = _row_hash(df, features)

    out = {
        "rows": len(df),
        "exact_extra_copies": int(df.duplicated().sum()),
        "ignoring_id_extra_copies": int(_row_hash(df, no_id).duplicated().sum()),
        "features_only_extra_copies": int(h_feat.duplicated().sum()),
    }
    for lab in label_cols:
        groups = pd.DataFrame({"h": h_feat.to_numpy(), "y": df[lab].to_numpy()})
        n_labels = groups.groupby("h")["y"].nunique()
        bad = n_labels[n_labels > 1].index
        out[f"conflicting_{lab}_groups"] = len(bad)
        out[f"conflicting_{lab}_rows"] = int(groups["h"].isin(bad).sum())
    return out


def cross_split_overlap(
    train: pd.DataFrame, test: pd.DataFrame, id_col: str | None, label_cols: list[str]
) -> dict[str, int]:
    """How many testing-file rows already appear in the training file.

    The files are concatenated before hashing so both get identical dtypes
    (an int column hashed as float would never match).
    """
    combined = pd.concat([train, test], ignore_index=True)
    no_id = [c for c in combined.columns if c != id_col]
    features = [c for c in no_id if c not in label_cols]
    n_train = len(train)

    h_row, h_feat = _row_hash(combined, no_id), _row_hash(combined, features)
    test_row_in_train = h_row.iloc[n_train:].isin(h_row.iloc[:n_train])
    test_feat_in_train = h_feat.iloc[n_train:].isin(h_feat.iloc[:n_train])
    return {
        "test_rows": len(test),
        "test_rows_identical_in_train": int(test_row_in_train.sum()),
        "test_rows_features_in_train": int(test_feat_in_train.sum()),
        # Same features seen in train, but never with this label/attack_cat:
        "test_rows_features_in_train_different_labels": int((test_feat_in_train & ~test_row_in_train).sum()),
    }


def class_distribution(series: pd.Series) -> pd.DataFrame:
    """Count and percentage of each class (missing labels shown as <NA>)."""
    counts = series.value_counts(dropna=False)
    return pd.DataFrame({"count": counts, "percent": 100 * counts / counts.sum()})


def label_consistency(df: pd.DataFrame, label: str, attack_cat: str, normal: str) -> dict[str, Any]:
    """label must be 0 exactly when attack_cat is the normal class."""
    is_normal = df[attack_cat].astype(str).str.strip().eq(normal)
    mismatched = (df[label].eq(0) != is_normal)
    table = pd.crosstab(df[attack_cat], df[label])
    return {
        "mismatched_rows": int(mismatched.sum()),
        "crosstab": {str(k): {str(c): int(v) for c, v in row.items()} for k, row in table.iterrows()},
    }


def text_column_checks(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """For text columns: placeholder '-' count, values with stray spaces,
    and the distinct values (listed when there are 20 or fewer)."""
    out = {}
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        s = df[col].dropna().astype(str)
        uniques = sorted(s.unique())
        out[col] = {
            "n_unique": len(uniques),
            "dash_placeholder": int(s.eq("-").sum()),
            "stray_whitespace": int((s != s.str.strip()).sum()),
            "values": uniques if len(uniques) <= 20 else None,
        }
    return out


def undocumented_columns(columns: list[str], descriptions: pd.DataFrame | None) -> list[str] | None:
    """Data columns whose name (lower case, spaces removed) is not in the
    feature-description file."""
    if descriptions is None or "Name" not in descriptions.columns:
        return None
    documented = {str(n).lower().replace(" ", "") for n in descriptions["Name"]}
    return [c for c in columns if c.lower().replace(" ", "") not in documented]


# --------------------------------------------------------------------------
# Figure
# --------------------------------------------------------------------------
def plot_class_distribution(
    dists: dict[str, pd.DataFrame], order: list, labels: list[str], title: str, path: Path
) -> None:
    """Horizontal grouped bars: share of each class within each file.

    Percent (not raw count) on the axis so the two differently sized files
    are comparable; each bar end carries the percent and the raw count.
    """
    n = len(order)
    fig, ax = plt.subplots(figsize=(9, 1.6 + 0.62 * n), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    bar_h = 0.38
    y = np.arange(n)
    xmax = max(float(dists[s]["percent"].max()) for s in SPLITS)
    for i, split in enumerate(SPLITS):
        d = dists[split].reindex(order)
        pct = d["percent"].fillna(0).to_numpy()
        cnt = d["count"].fillna(0).astype(int).to_numpy()
        ys = y + (i - 0.5) * bar_h
        ax.barh(ys, pct, height=bar_h, color=SERIES[split], edgecolor=SURFACE, linewidth=1.5,
                label=f"{SPLIT_NAMES[split]} (n = {int(d['count'].sum()):,})")
        for yy, p, c in zip(ys, pct, cnt):
            txt = f"{p:.2f}%" if p < 1 else f"{p:.1f}%"
            ax.text(p + xmax * 0.012, yy, f"{txt}  ({c:,})", va="center", fontsize=7.5, color=INK_2)

    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, xmax * 1.28)
    ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.set_xlabel("Share of rows in the file", color=INK_2, fontsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    for t in ax.get_yticklabels():
        t.set_color(INK_2)

    ax.set_title(title, loc="left", color=INK, fontsize=12, pad=30)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False,
              fontsize=8.5, labelcolor=INK_2, handlelength=1.2)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


# --------------------------------------------------------------------------
# Report helpers
# --------------------------------------------------------------------------
def md_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def _fmt(x: Any) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    if isinstance(x, (int, np.integer)):
        return f"{int(x):,}"
    if isinstance(x, (float, np.floating)):
        return f"{x:,.6g}"
    return str(x)


def _json_default(o: Any) -> Any:
    """Make NumPy / pandas scalars JSON-serialisable."""
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


def _add_file_log(path: Path) -> None:
    handler = logging.FileHandler(path, mode="w", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(handler)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def explore(cfg: DictConfig) -> None:
    data_cfg = cfg.data
    name = data_cfg.name
    label, attack_cat = data_cfg.label_column, data_cfg.get("attack_cat_column")
    id_col = data_cfg.get("row_id_column")
    normal = data_cfg.get("normal_class", "Normal")
    label_cols = [c for c in (label, attack_cat) if c]

    results = resolve_path(cfg.paths.results)
    reports, figures, logs = results / "reports", results / "figures", results / "logs"
    for d in (reports, figures, logs):
        d.mkdir(parents=True, exist_ok=True)
    _add_file_log(logs / f"{name}_exploration.log")

    set_seed(int(cfg.seed))
    log.info("Exploring %s (seed=%s) - read-only, no data is modified", name, cfg.seed)

    raw = load_raw_dataset(data_cfg)
    splits = {**raw, "all": pd.concat([raw["train"], raw["test"]], ignore_index=True)}
    for s, df in splits.items():
        log.info("%-5s shape: %d rows x %d columns", s, *df.shape)

    # --- columns, missing, infinite -------------------------------------
    col_summaries = {s: column_summary(df) for s, df in splits.items()}
    dtype_mismatch = [
        (c, a, b) for c, a, b in zip(raw["train"].columns,
                                    col_summaries["train"]["dtype"], col_summaries["test"]["dtype"])
        if a != b
    ]
    pd.concat([cs.assign(split=s) for s, cs in col_summaries.items()]).to_csv(
        reports / f"{name}_columns.csv", index=False)

    # --- duplicates, overlap, labels, text columns ----------------------
    dups = {s: duplicate_stats(df, id_col, label_cols) for s, df in splits.items()}
    overlap = cross_split_overlap(raw["train"], raw["test"], id_col, label_cols)
    dists = {col: {s: class_distribution(df[col]) for s, df in splits.items()} for col in label_cols}
    consistency = ({s: label_consistency(df, label, attack_cat, normal) for s, df in splits.items()}
                   if attack_cat else {})
    text_checks = text_column_checks(splits["all"])
    descriptions = load_feature_descriptions(data_cfg)
    undocumented = undocumented_columns(list(raw["train"].columns), descriptions)
    id_unique = (bool(splits["all"][id_col].is_unique) if id_col in splits["all"] else None,
                 {s: bool(raw[s][id_col].is_unique) for s in SPLITS} if id_col in raw["train"] else None)

    # --- figures ----------------------------------------------------------
    fig_paths = {}
    lab_order = sorted(dists[label]["all"].index)
    p = figures / f"{name}_label_distribution.png"
    plot_class_distribution(dists[label], lab_order,
                            [f"{'Normal' if v == 0 else 'Attack'} (label {v})" for v in lab_order],
                            f"{name.upper()}: binary label distribution (raw, before cleaning)", p)
    fig_paths[label] = p
    if attack_cat:
        cat_order = list(dists[attack_cat]["all"].sort_values("count", ascending=False).index)
        p = figures / f"{name}_attack_cat_distribution.png"
        plot_class_distribution(dists[attack_cat], cat_order, [str(c) for c in cat_order],
                                f"{name.upper()}: attack category distribution (raw, before cleaning)", p)
        fig_paths[attack_cat] = p
    for p in fig_paths.values():
        log.info("Saved figure %s", p.relative_to(resolve_path(".")))

    # --- JSON summary -----------------------------------------------------
    summary = {
        "dataset": name,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pandas_version": pd.__version__,
        "config": OmegaConf.to_container(cfg, resolve=True),
        "shape": {s: list(df.shape) for s, df in splits.items()},
        "dtypes": dict(zip(col_summaries["train"]["column"], col_summaries["train"]["dtype"])),
        "dtype_mismatch_train_vs_test": dtype_mismatch,
        "missing_total": {s: int(cs["n_missing"].sum()) for s, cs in col_summaries.items()},
        "infinite_total": {s: int(cs["n_inf"].sum()) for s, cs in col_summaries.items()},
        "missing_by_column": {s: {r.column: r.n_missing for r in cs.itertuples() if r.n_missing}
                              for s, cs in col_summaries.items()},
        "infinite_by_column": {s: {r.column: r.n_inf for r in cs.itertuples() if r.n_inf}
                               for s, cs in col_summaries.items()},
        "duplicates": dups,
        "train_test_overlap": overlap,
        "row_id_unique": {"both_files": id_unique[0], "per_file": id_unique[1]},
        "class_distribution": {col: {s: {str(k): {"count": int(r["count"]), "percent": float(r["percent"])}
                                         for k, r in d.iterrows()} for s, d in per.items()}
                               for col, per in dists.items()},
        "label_consistency": consistency,
        "text_columns": text_checks,
        "undocumented_columns": undocumented,
        "figures": {k: str(v.relative_to(resolve_path("."))) for k, v in fig_paths.items()},
    }
    json_path = reports / f"{name}_exploration.json"
    json_path.write_text(json.dumps(summary, indent=2, default=_json_default), encoding="utf-8")

    # --- Markdown report --------------------------------------------------
    md_path = reports / f"{name}_exploration.md"
    md_path.write_text(build_markdown(summary, col_summaries, dists, label, attack_cat, id_col),
                       encoding="utf-8")
    log.info("Saved report %s", md_path.relative_to(resolve_path(".")))
    log.info("Saved summary %s", json_path.relative_to(resolve_path(".")))
    log.info("Exploration finished - raw files were not modified")


def build_markdown(summary: dict, col_summaries: dict, dists: dict,
                   label: str, attack_cat: str | None, id_col: str | None) -> str:
    """Assemble the human-readable report. Every number comes from `summary`."""
    name = summary["dataset"]
    files = summary["config"]["data"]["files"]
    L = [f"# {name.upper()} raw data exploration (Phase 2)", "",
         f"Generated {summary['generated_utc']} by `scripts/explore_data.py` "
         f"(seed {summary['config']['seed']}, pandas {summary['pandas_version']}).",
         "**Read-only:** nothing was cleaned, dropped or changed. Cleaning is Phase 3.", "",
         f"Files: `{files['train']}` (training), `{files['test']}` (testing).", ""]

    L += ["## 1. Shape", "", md_table(["Split", "Rows", "Columns"],
          [[SPLIT_NAMES[s], f"{r:,}", c] for s, (r, c) in summary["shape"].items()]), ""]

    cs_all = col_summaries["all"]
    kinds = cs_all["kind"].value_counts()
    text_cols = cs_all.loc[cs_all["kind"] == "text", "column"].tolist()
    L += ["## 2. Column types", "",
          f"{kinds.get('numeric', 0)} numeric and {kinds.get('text', 0)} text columns. "
          f"Text columns: {', '.join(f'`{c}`' for c in text_cols)}.", "",
          md_table(["dtype", "Columns"], [[d, n] for d, n in cs_all["dtype"].value_counts().items()]), ""]
    mism = summary["dtype_mismatch_train_vs_test"]
    L += [("dtype differences between the two files: " +
           ", ".join(f"`{c}` ({a} vs {b})" for c, a, b in mism)) if mism
          else "Every column has the same dtype in both files.", ""]

    L += ["## 3. Missing and infinite values", "",
          md_table(["Split", "Missing cells", "Infinite cells"],
                   [[SPLIT_NAMES[s], f"{summary['missing_total'][s]:,}", f"{summary['infinite_total'][s]:,}"]
                    for s in summary["shape"]]), ""]
    for kind in ("missing", "infinite"):
        by_col = summary[f"{kind}_by_column"]["all"]
        L += [f"Columns with {kind} values: " +
              (", ".join(f"`{c}` ({n:,})" for c, n in by_col.items()) if by_col else "none") + "."]
    dash = {c: v["dash_placeholder"] for c, v in summary["text_columns"].items() if v["dash_placeholder"]}
    if dash:
        L += ["", "Not counted as missing: the placeholder `-` (dataset docs: \"not used\") appears in " +
              ", ".join(f"`{c}` ({n:,} rows)" for c, n in dash.items()) + "."]
    L += [""]

    L += ["## 4. Duplicates", "",
          "Counts are *extra copies* (rows that repeat an earlier row). "
          f"`{id_col}` is a row number, so it is ignored in every count except the first.", "",
          md_table(["Split", "Rows", "Exact", f"Ignoring `{id_col}`", "Features only",
                    f"Conflicting `{label}` (rows)"] + ([f"Conflicting `{attack_cat}` (rows)"] if attack_cat else []),
                   [[SPLIT_NAMES[s], f"{d['rows']:,}", f"{d['exact_extra_copies']:,}",
                     f"{d['ignoring_id_extra_copies']:,}", f"{d['features_only_extra_copies']:,}",
                     f"{d[f'conflicting_{label}_rows']:,} in {d[f'conflicting_{label}_groups']:,} groups"]
                    + ([f"{d[f'conflicting_{attack_cat}_rows']:,} in {d[f'conflicting_{attack_cat}_groups']:,} groups"]
                       if attack_cat else [])
                    for s, d in summary["duplicates"].items()]), "",
          "*Conflicting* = identical features but not the same label in every copy; "
          "no model can classify all of those rows correctly.", ""]
    ov = summary["train_test_overlap"]
    pct = lambda n: f"{100 * n / ov['test_rows']:.1f}%"  # noqa: E731
    L += ["### Overlap between the testing and training files", "",
          md_table(["Testing-file rows", "Count", "% of testing file"], [
              ["Identical row (all columns except id) also in training file",
               f"{ov['test_rows_identical_in_train']:,}", pct(ov["test_rows_identical_in_train"])],
              ["Same features also in training file (any label)",
               f"{ov['test_rows_features_in_train']:,}", pct(ov["test_rows_features_in_train"])],
              ["Same features in training file but with a different label or category",
               f"{ov['test_rows_features_in_train_different_labels']:,}",
               pct(ov["test_rows_features_in_train_different_labels"])]]), ""]
    ru = summary["row_id_unique"]
    if ru["per_file"] is not None:
        yn = lambda b: "yes" if b else "no"  # noqa: E731
        L += [f"`{id_col}` values unique: training file {yn(ru['per_file']['train'])}, testing file "
              f"{yn(ru['per_file']['test'])}, across both files {yn(ru['both_files'])}.", ""]

    L += ["## 5. Class distribution", ""]
    for col, per in dists.items():
        order = list(per["all"].sort_values("count", ascending=False).index)
        L += [f"### `{col}`", "", md_table(
            ["Class"] + [f"{SPLIT_NAMES[s]} count" for s in per] + [f"{SPLIT_NAMES[s]} %" for s in per],
            [[k] + [f"{int(per[s]['count'].get(k, 0)):,}" for s in per]
             + [f"{per[s]['percent'].get(k, 0):.2f}" for s in per] for k in order]), ""]
        counts = per["all"]["count"]
        L += [f"Imbalance (both files): largest class / smallest class = "
              f"{counts.max():,} / {counts.min():,} = {counts.max() / counts.min():,.1f}x.", "",
              f"![{col} distribution](../figures/{Path(summary['figures'][col]).name})", ""]
    if summary["label_consistency"]:
        L += [f"`{label}` vs `{attack_cat}` consistency (label 0 exactly when category is Normal): "
              + ", ".join(f"{SPLIT_NAMES[s]}: {c['mismatched_rows']:,} mismatched rows"
                          for s, c in summary["label_consistency"].items()) + ".", ""]

    L += ["## 6. Text columns", "", md_table(
        ["Column", "Distinct values", "`-` rows", "Values with stray spaces", "Values"],
        [[f"`{c}`", v["n_unique"], f"{v['dash_placeholder']:,}", f"{v['stray_whitespace']:,}",
          ", ".join(v["values"]) if v["values"] else "(more than 20)"]
         for c, v in summary["text_columns"].items()]), ""]

    if summary["undocumented_columns"] is not None:
        L += ["## 7. Feature-description file", "",
              "Data columns with no exact name match in the description file "
              "(often just a renamed feature, e.g. `smean` vs `smeansz`): " +
              (", ".join(f"`{c}`" for c in summary["undocumented_columns"]) or "none") + ".", ""]

    L += ["## 8. All columns (both files)", "", md_table(
        ["Column", "dtype", "Distinct", "Missing", "Infinite", "Min", "Max"],
        [[f"`{r.column}`", r.dtype, f"{r.n_unique:,}", f"{r.n_missing:,}", f"{r.n_inf:,}",
          _fmt(r.min), _fmt(r.max)] for r in cs_all.itertuples()]), ""]
    return "\n".join(L)


@hydra.main(version_base="1.3", config_path="../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    try:
        explore(cfg)
    except (FileNotFoundError, ValueError) as e:
        log.error("%s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
