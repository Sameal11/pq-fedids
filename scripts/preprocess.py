"""
preprocess.py - Phase 3 runner: raw CSVs -> cleaned, split, scaled Parquet files.

Usage (from the project root, venv active):
    python scripts/preprocess.py data=unsw_nb15

Writes:
    data/processed/<name>/{train,val,test}.parquet   float32 features + label + attack_cat
    data/processed/<name>/preprocessor.joblib        TabularPreprocessor fitted on train only
    data/processed/<name>/metadata.json              feature names, classes, class weights
    results/reports/<name>_preprocessing.json        rule counts, class balance before/after
    results/logs/<name>_preprocessing.log

All logic lives in src/pq_fedids/data/preprocess.py; this file only wires the
config, seed, I/O and logging together.
"""

from __future__ import annotations

import logging
import sys

import hydra
from omegaconf import DictConfig, OmegaConf

from pq_fedids.data.loader import load_raw_dataset, resolve_path
from pq_fedids.data.preprocess import preprocess_dataset, save_processed
from pq_fedids.utils.seed import set_seed

log = logging.getLogger("preprocess")


def _add_file_log(path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(path, mode="w", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(handler)


def log_summary(report: dict, label: str, attack_cat: str) -> None:
    """Print the numbers a reader needs, straight from the report."""
    c, d = report["cleaning"], report["cleaning"]["duplicates"]
    log.info("Rows in (both raw files combined): %s", f"{c['rows_in']:,}")
    log.info("  removed - NaN/inf rows:                      %s", f"{c['invalid_rows']['removed']:,}")
    log.info("  removed - rule A exact duplicates:           %s", f"{d['rule_a_exact_duplicates_removed']:,}")
    log.info("  removed - rule B label conflicts:            %s (%s groups)",
             f"{d['rule_b_label_conflict_rows_removed']:,}", f"{d['rule_b_label_conflict_groups']:,}")
    log.info("  removed - rule C attack_cat conflicts:       %s (%s groups, %s by tie-break)",
             f"{d['rule_c_attack_cat_conflict_rows_removed']:,}", f"{d['rule_c_attack_cat_conflict_groups']:,}",
             f"{d['rule_c_groups_decided_by_tie_break']:,}")
    log.info("  values clipped: %s; columns dropped: %s",
             c["columns"]["values_clipped"], c["columns"]["dropped_columns"])
    log.info("Rows out (cleaned): %s", f"{c['rows_out']:,}")
    log.info("Eval rows dropped because their model input equals an earlier split's row: %s",
             report["eval_rows_dropped_as_seen_in_train"])
    r = report["rows"]
    log.info("Split: train %s | val %s | test %s", f"{r['train']:,}", f"{r['val']:,}", f"{r['test']:,}")

    p = report["preprocessor"]
    log.info("Preprocessor fitted on %s train rows -> %d features", f"{p['fitted_on_rows']:,}",
             p["n_features_out"])
    log.info("  log1p columns (%d): %s", len(p["log1p_columns"]), ", ".join(p["log1p_columns"]))
    log.info("  kept categories: %s", p["kept_categories"])
    for s, info in p["applied_to_splits"].items():
        log.info("  %-5s %s", s, info)
    log.info("Overlap checks (rows shared between splits): %s", report["overlap_checks"])

    for col in (label, attack_cat):
        log.info("Class balance '%s' (count / %%):", col)
        stages = ["raw_combined", "cleaned", "train", "val", "test"]
        log.info("  %-16s" + "%22s" * len(stages), "class", *stages)
        for k in report["class_balance"]["raw_combined"][col]:
            cells = []
            for s in stages:
                v = report["class_balance"][s][col].get(k, {"count": 0, "percent": 0})
                cells.append(f"{v['count']:,} / {v['percent']:.2f}")
            log.info("  %-16s" + "%22s" * len(stages), k, *cells)
        w = report["class_weights_from_train"][col]
        log.info("  class weights (train): %s", {k: round(v, 3) for k, v in w.items()})


@hydra.main(version_base="1.3", config_path="../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    name = cfg.data.name
    _add_file_log(resolve_path(cfg.paths.results) / "logs" / f"{name}_preprocessing.log")
    try:
        set_seed(int(cfg.seed))
        log.info("Preprocessing %s with seed %s", name, cfg.seed)
        raw = load_raw_dataset(cfg.data)
        result = preprocess_dataset(raw, cfg.data, seed=int(cfg.seed))
        paths = save_processed(
            result,
            out_dir=resolve_path(cfg.paths.processed) / name,
            report_path=resolve_path(cfg.paths.results) / "reports" / f"{name}_preprocessing.json",
            extra={"config": OmegaConf.to_container(cfg, resolve=True)},
        )
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        log.error("%s", e)
        sys.exit(1)

    log_summary(result.report, cfg.data.label_column, cfg.data.attack_cat_column)
    for key, p in paths.items():
        log.info("Saved %-12s %s", key, p.relative_to(resolve_path(".")))


if __name__ == "__main__":
    main()
