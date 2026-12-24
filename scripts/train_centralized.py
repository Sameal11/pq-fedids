"""
train_centralized.py - Phase 6: centralized baseline (all pooled training data,
one model). Guide Section 9: "Centralized model on all pooled data: the upper
bound" that the federated runs are compared against.

What one run does:
  1. set_seed(cfg.seed); load Phase 3's train / val / test for cfg.data.task
  2. build_model(cfg) + cross-entropy, class-weighted per model.loss.use_class_weights
     (default: binary weighted with the capped global weights, multiclass unweighted)
     + Adam (cfg.training.lr, cfg.training.batch_size)
  3. up to model.centralized.max_epochs epochs; after each, score the
     VALIDATION split; keep the best epoch by val macro F1 (saved to disk at
     once) and stop after `patience` epochs without improvement
  4. restore the best weights and score the TEST split exactly once
  5. write everything to its own folder:
       results/runs/centralized/<model>_<data>_<task>_<config id>/seed<seed>/
         model.pt  epochs.csv  test_metrics.json  run.json  config.yaml  train.log
     and refresh summary.json / summary.md (mean ± std over all seeds in the
     same folder). <config id> hashes the whole config except the seed, so a
     variant (e.g. model.norm=layernorm) never overwrites the baseline.

Usage (project root, venv active):
    python scripts/train_centralized.py data=unsw_nb15 model=mlp                      # binary, seed 42
    python scripts/train_centralized.py data=unsw_nb15 model=mlp data.task=multiclass
    python scripts/train_centralized.py -m data=unsw_nb15 model=mlp data.task=binary,multiclass seed=42,43,44,45,46
    python scripts/train_centralized.py data=dummy model.centralized.max_epochs=2   # wiring check, no files
    python scripts/train_centralized.py model=xgboost data.task=multiclass          # XGBoost baseline (Phase 7)

model=xgboost (centralized only, never via build_model): same data, same compute_metrics on
predict_proba, early stopping on val macro F1; saves model.json + feature_importance.csv per run
and results/figures/<group>_feature_importance.png (mean ± std over the seeds so far).
"""

from __future__ import annotations

import hashlib
import json
import logging
import platform
import subprocess
import sys
import time
import warnings
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf

from pq_fedids.data.loader import PROJECT_ROOT, load_centralized, resolve_path
from pq_fedids.evaluation.metrics import SCALAR_KEYS, MissingClassWarning, compute_metrics, to_jsonable
from pq_fedids.models import build_loss, build_model, class_weights_enabled, model_size_report
from pq_fedids.models.training import (
    EarlyStopping,
    build_optimizer,
    loss_on,
    predict_logits,
    resolve_device,
    train_one_epoch,
)
from pq_fedids.utils.seed import set_seed

log = logging.getLogger("train_centralized")

CENTRALIZED_DEFAULTS = {"max_epochs": 50, "patience": 5, "monitor": "f1_macro", "min_delta": 0.0}
LOWER_IS_BETTER = {"loss", "fpr"}
# Config parts that cannot change a centralized result: left out of the config id.
NOT_IN_CONFIG_ID = ("seed", "paths", "device", "partition")


def centralized_settings(cfg: Mapping[str, Any]) -> dict[str, Any]:
    s = {**CENTRALIZED_DEFAULTS, **dict(cfg["model"].get("centralized") or {})}
    s["max_epochs"], s["patience"] = int(s["max_epochs"]), int(s["patience"])
    s["min_delta"] = float(s["min_delta"])
    if s["max_epochs"] < 1:
        raise ValueError(f"model.centralized.max_epochs must be >= 1, got {s['max_epochs']}")
    if s["monitor"] not in (*SCALAR_KEYS, "loss"):
        raise ValueError(f"model.centralized.monitor must be 'loss' or one of {SCALAR_KEYS}")
    return s


def config_id(cfg: Mapping[str, Any]) -> str:
    """8-hex hash of the resolved config without the seed (and other keys that
    cannot change the result), so all seeds of one setting share a folder."""
    c = OmegaConf.to_container(cfg, resolve=True) if isinstance(cfg, DictConfig) else json.loads(json.dumps(cfg))
    for k in NOT_IN_CONFIG_ID:
        c.pop(k, None)
    c.get("data", {}).pop("partition", None)
    # Hash what the setting MEANS for this task, not how it is written: {binary: true,
    # multiclass: false} and a plain bool give the same id when they mean the same.
    loss = (c.get("model") or {}).get("loss")
    if isinstance(loss, dict) and "use_class_weights" in loss:
        loss["use_class_weights"] = class_weights_enabled(cfg)
    return hashlib.sha1(json.dumps(c, sort_keys=True).encode()).hexdigest()[:8]


def git_info() -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True,
                              timeout=10, check=True).stdout.strip()
    try:
        return {"commit": run("rev-parse", "--short", "HEAD"), "dirty": bool(run("status", "--porcelain"))}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}


def _val_scores(model, loss_fn, X, y, classes) -> dict[str, Any]:
    logits = predict_logits(model, X)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MissingClassWarning)   # missing classes are listed in the result
        m = compute_metrics(y, torch.softmax(logits.double(), dim=1).numpy(), classes)
    m["loss"] = loss_on(loss_fn, logits, y)
    return m


def run_centralized(cfg: DictConfig, results_root: str | Path | None = None) -> dict[str, Any]:
    """Train, early-stop, test once, save. Returns the run record (run.json)."""
    is_tree = str(cfg.model.name) == "xgboost"
    s = None if is_tree else centralized_settings(cfg)
    seed = int(cfg.seed)
    set_seed(seed)
    task = str(cfg.data.get("task", "binary"))
    root = Path(results_root) if results_root is not None else resolve_path(cfg.paths.results)
    group = f"{cfg.model.name}_{cfg.data.name}_{task}_{config_id(cfg)}"
    group_dir = root / "runs" / "centralized" / group
    run_dir = group_dir / f"seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    handler = logging.FileHandler(run_dir / "train.log", mode="w", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(handler)
    try:
        if is_tree:
            return _run_xgboost(cfg, seed, task, group_dir, run_dir, root)
        return _run(cfg, s, seed, task, group_dir, run_dir)
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()


def _run(cfg, s, seed, task, group_dir, run_dir) -> dict[str, Any]:
    started = time.perf_counter()
    OmegaConf.save(cfg, run_dir / "config.yaml", resolve=True)
    (X_tr, y_tr), (X_val, y_val), (X_te, y_te), meta = load_centralized(cfg)
    classes = meta["classes"]
    if meta.get("dummy"):
        log.warning("data=dummy: random synthetic data - wiring check only, never report these numbers")
    log.info("run folder: %s", run_dir)
    log.info("task=%s seed=%d | rows train=%d val=%d test=%d | input_dim=%d | classes=%s",
             task, seed, len(y_tr), len(y_val), len(y_te), meta["input_dim"], classes)

    device = resolve_device(str(cfg.get("device", "cpu")))
    model = build_model(cfg)
    if model.classes != classes:
        raise RuntimeError(f"model classes {model.classes} do not match the data classes {classes}")
    weighted = class_weights_enabled(cfg)
    loss_fn = build_loss(cfg, meta["class_weights"] if weighted else None)
    optimizer = build_optimizer(cfg, model)
    batch_size = int(cfg.training.batch_size)
    shuffle_gen = torch.Generator().manual_seed(seed)
    log.info("model=%s params=%d | loss=%s class_weights=%s | optimizer=%s lr=%g batch=%d | %s",
             cfg.model.name, model_size_report(model)["n_parameters"], cfg.model.loss.name,
             [round(w, 4) for w in meta["class_weights"]] if weighted else "off", cfg.training.optimizer, cfg.training.lr,
             batch_size, s)

    mode = "min" if s["monitor"] in LOWER_IS_BETTER else "max"
    stopper = EarlyStopping(patience=s["patience"], mode=mode, min_delta=s["min_delta"])
    rows: list[dict[str, Any]] = []
    for epoch in range(1, s["max_epochs"] + 1):
        t0 = time.perf_counter()
        train_loss = train_one_epoch(model, X_tr, y_tr, loss_fn, optimizer, batch_size, device, shuffle_gen)
        v = _val_scores(model, loss_fn, X_val, y_val, classes)
        improved = stopper.step(v[s["monitor"]], model, epoch)
        if improved:   # keep the best checkpoint on disk at once, so a crash never loses it
            torch.save({"state_dict": stopper.best_state, "epoch": epoch}, run_dir / "model.pt")
        row = {"epoch": epoch, "train_loss": train_loss, "val_loss": v["loss"],
               **{f"val_{k}": v[k] for k in SCALAR_KEYS},
               "seconds": time.perf_counter() - t0, "improved": improved}
        rows.append(row)
        pd.DataFrame(rows).to_csv(run_dir / "epochs.csv", index=False)
        log.info("epoch %2d | train_loss %.4f | val_loss %.4f | val_acc %.4f | val_f1_macro %.4f | "
                 "val_fpr %.4f | %.1fs%s", epoch, train_loss, v["loss"], v["accuracy"], v["f1_macro"],
                 v["fpr"], row["seconds"], "  * best" if improved else "")
        if stopper.should_stop:
            log.info("early stop: no better val %s for %d epochs (best %.4f at epoch %d)",
                     s["monitor"], s["patience"], stopper.best_value, stopper.best_epoch)
            break
    if stopper.best_state is None:
        raise RuntimeError(f"val {s['monitor']} was NaN in every epoch; nothing to keep")

    # ---- the ONLY use of the test set: once, with the best checkpoint ----
    stopper.restore_best(model)
    best_val = _val_scores(model, loss_fn, X_val, y_val, classes)
    test = compute_metrics(y_te, torch.softmax(predict_logits(model, X_te).double(), dim=1).numpy(), classes)
    log.info("TEST (best epoch %d): acc %.4f | f1_macro %.4f | precision_macro %.4f | recall_macro %.4f | "
             "fpr %.4f | recall_attack %.4f | roc_auc_attack %.4f | pr_auc_macro %.4f",
             stopper.best_epoch, test["accuracy"], test["f1_macro"], test["precision_macro"],
             test["recall_macro"], test["fpr"], test["recall_attack"], test["roc_auc_attack"],
             test["pr_auc_macro"])

    torch.save({"state_dict": stopper.best_state, "epoch": stopper.best_epoch,
                "model_cfg": OmegaConf.to_container(cfg.model, resolve=True),
                "input_dim": meta["input_dim"], "num_classes": meta["num_classes"], "classes": classes,
                "task": task, "seed": seed, "feature_names": meta["feature_names"],
                f"best_val_{s['monitor']}": stopper.best_value}, run_dir / "model.pt")
    (run_dir / "test_metrics.json").write_text(json.dumps(to_jsonable(
        {"split": "test", "evaluated_once_with_best_epoch": stopper.best_epoch, **test}), indent=2),
        encoding="utf-8")

    record = {
        "kind": "centralized", "model": str(cfg.model.name), "dataset": meta["dataset"], "task": task,
        "seed": seed, "config_id": group_dir.name.rsplit("_", 1)[-1], "group": group_dir.name,
        "run_dir": run_dir.relative_to(PROJECT_ROOT).as_posix() if run_dir.is_relative_to(PROJECT_ROOT)
        else str(run_dir),
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dummy_data": bool(meta.get("dummy")),
        "data": {k: meta[k] for k in ("rows", "input_dim", "num_classes", "classes", "train_fingerprint")},
        "class_weights_used": weighted,
        "class_weights": meta["class_weights"], "class_weights_raw": meta["class_weights_raw"],
        "max_class_weight": meta["max_class_weight"],
        "settings": s, "epochs_run": len(rows), "best_epoch": stopper.best_epoch,
        "stopped_early": len(rows) < s["max_epochs"],
        "best_val": {k: best_val[k] for k in (*SCALAR_KEYS, "loss")},
        "test": {k: test[k] for k in SCALAR_KEYS},
        "test_per_class_f1": {c: test["per_class"][c]["f1"] for c in classes},
        "test_per_class_recall": {c: test["per_class"][c]["recall"] for c in classes},
        "train_seconds": time.perf_counter() - started,
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "numpy": np.__version__, "device": str(device), "threads": torch.get_num_threads(),
                        "git": git_info()},
    }
    (run_dir / "run.json").write_text(json.dumps(to_jsonable(record), indent=2), encoding="utf-8")
    summarize_group(group_dir)
    log.info("saved: %s (%.0fs)", run_dir, record["train_seconds"])
    return record


def _run_xgboost(cfg, seed, task, group_dir, run_dir, root) -> dict[str, Any]:
    """XGBoost baseline: same data, metrics, test-once rule and files as _run."""
    from sklearn.metrics import log_loss

    from pq_fedids.models import xgb_baseline as xb
    import xgboost

    started = time.perf_counter()
    OmegaConf.save(cfg, run_dir / "config.yaml", resolve=True)
    (X_tr, y_tr), (X_val, y_val), (X_te, y_te), meta = load_centralized(cfg)
    classes, C = meta["classes"], meta["num_classes"]
    if meta.get("dummy"):
        log.warning("data=dummy: random synthetic data - wiring check only, never report these numbers")
    s = xb.xgb_settings(cfg)
    weighted = class_weights_enabled(cfg)
    log.info("run folder: %s", run_dir)
    log.info("task=%s seed=%d | rows train=%d val=%d test=%d | input_dim=%d | classes=%s",
             task, seed, len(y_tr), len(y_val), len(y_te), meta["input_dim"], classes)
    log.info("model=xgboost | sample_weights=%s | %s",
             [round(w, 4) for w in meta["class_weights"]] if weighted else "off", s)

    model, history = xb.fit_xgboost(cfg, (X_tr, y_tr), (X_val, y_val),
                                    meta["class_weights"] if weighted else None, seed, C)
    n_best = xb.best_n_trees(model)
    best_so_far = np.maximum.accumulate(history)
    epochs = pd.DataFrame({"tree": np.arange(1, len(history) + 1), "val_f1_macro": history,
                           "improved": np.r_[True, best_so_far[1:] > best_so_far[:-1]]})
    epochs.to_csv(run_dir / "epochs.csv", index=False)
    log.info("boosting rounds built %d | best %d (val macro F1 %.4f) | %.1fs",
             len(history), n_best, history[n_best - 1], time.perf_counter() - started)

    p_val = xb.predict_proba(model, X_val)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MissingClassWarning)
        best_val = compute_metrics(y_val, p_val, classes)
    best_val["loss"] = float(log_loss(y_val, p_val, labels=list(range(C))))   # unweighted val log-loss
    # ---- the ONLY use of the test set: once, with the best number of rounds ----
    test = compute_metrics(y_te, xb.predict_proba(model, X_te), classes)
    log.info("TEST (best %d rounds): acc %.4f | f1_macro %.4f | precision_macro %.4f | recall_macro %.4f | "
             "fpr %.4f | recall_attack %.4f | roc_auc_attack %.4f | pr_auc_macro %.4f",
             n_best, test["accuracy"], test["f1_macro"], test["precision_macro"], test["recall_macro"],
             test["fpr"], test["recall_attack"], test["roc_auc_attack"], test["pr_auc_macro"])

    model.save_model(run_dir / "model.json")          # keeps best_iteration; reload with XGBClassifier().load_model
    imp = xb.feature_importance(model, meta["feature_names"])
    imp.rename_axis("feature").to_csv(run_dir / "feature_importance.csv")
    (run_dir / "test_metrics.json").write_text(json.dumps(to_jsonable(
        {"split": "test", "evaluated_once_with_best_epoch": n_best, **test}), indent=2), encoding="utf-8")

    record = {
        "kind": "centralized", "model": "xgboost", "dataset": meta["dataset"], "task": task,
        "seed": seed, "config_id": group_dir.name.rsplit("_", 1)[-1], "group": group_dir.name,
        "run_dir": run_dir.relative_to(PROJECT_ROOT).as_posix() if run_dir.is_relative_to(PROJECT_ROOT)
        else str(run_dir),
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dummy_data": bool(meta.get("dummy")),
        "data": {k: meta[k] for k in ("rows", "input_dim", "num_classes", "classes", "train_fingerprint")},
        "class_weights_used": weighted,
        "class_weights": meta["class_weights"], "class_weights_raw": meta["class_weights_raw"],
        "max_class_weight": meta["max_class_weight"],
        "settings": s, "epochs_run": len(history), "best_epoch": n_best,
        "epoch_unit": "boosting rounds (trees per class)",
        "stopped_early": len(history) < s["n_estimators"],
        "best_val": {k: best_val[k] for k in (*SCALAR_KEYS, "loss")},
        "best_val_loss_note": "val 'loss' is unweighted multiclass log-loss of the best model",
        "test": {k: test[k] for k in SCALAR_KEYS},
        "test_per_class_f1": {c: test["per_class"][c]["f1"] for c in classes},
        "test_per_class_recall": {c: test["per_class"][c]["recall"] for c in classes},
        "top_features": imp.head(10).to_dict(),
        "train_seconds": time.perf_counter() - started,
        "environment": {"python": platform.python_version(), "xgboost": xgboost.__version__,
                        "numpy": np.__version__, "device": "cpu", "n_jobs": s["n_jobs"], "git": git_info()},
    }
    (run_dir / "run.json").write_text(json.dumps(to_jsonable(record), indent=2), encoding="utf-8")
    summarize_group(group_dir)
    plot_feature_importance(group_dir, root / "figures")
    log.info("saved: %s (%.0fs)", run_dir, record["train_seconds"])
    return record


# Reference palette (dataviz skill): one series -> slot 1, no legend; text inks, hairline grid.
_BLUE, _INK, _INK2, _GRID = "#257de0", "#191919", "#666666", "#e7e7e7"


def plot_feature_importance(group_dir: Path, fig_dir: Path, top: int = 20) -> Path | None:
    """Horizontal bars: share of total split gain, mean ± std over the seed runs in group_dir."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = sorted(group_dir.glob("seed*/feature_importance.csv"))
    if not files:
        return None
    table = pd.concat([pd.read_csv(f, index_col="feature")["gain_share"].rename(f.parent.name) for f in files],
                      axis=1).fillna(0.0)
    stats = pd.DataFrame({"mean": table.mean(axis=1), "std": table.std(axis=1, ddof=1) if len(files) > 1 else 0.0})
    stats = stats.sort_values("mean", ascending=False).head(top).iloc[::-1]   # largest at the top
    run = json.loads(next(group_dir.glob("seed*/run.json")).read_text(encoding="utf-8"))
    weights = "sample weights" if run.get("class_weights_used") else "no sample weights"

    fig, ax = plt.subplots(figsize=(8, 0.32 * len(stats) + 1.6), dpi=150)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    y = np.arange(len(stats))
    ax.barh(y, stats["mean"], height=0.62, color=_BLUE, zorder=2)
    if len(files) > 1:
        lower = np.minimum(stats["std"], stats["mean"])     # a gain share cannot go below 0
        ax.errorbar(stats["mean"], y, xerr=[lower, stats["std"]], fmt="none", ecolor=_INK2, elinewidth=1,
                    capsize=2, zorder=3)
    ax.set_xlim(left=0)
    ax.set_yticks(y, stats.index, color=_INK, fontsize=9)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.tick_params(axis="x", colors=_INK2, labelsize=9)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=_GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(_GRID)
    ax.set_xlabel("share of total split gain (trees used for prediction)", color=_INK2, fontsize=9)
    seeds = ", ".join(f.parent.name[4:] for f in files)
    sub = f"{weights}; top {len(stats)} of {len(table)} features; bar = mean, whisker = ± std over seeds {seeds}"
    if run.get("dummy_data"):
        sub += "\nDUMMY DATA - wiring check only, not a result"
    ax.set_title(sub, loc="left", color=_INK2, fontsize=9, pad=8)
    ax.text(0, 1, f"XGBoost feature importance: {run['dataset']} {run['task']}", transform=ax.transAxes,
            ha="left", va="bottom", color=_INK, fontsize=11, fontweight="bold",
            bbox={"boxstyle": "square,pad=0", "fc": "none", "ec": "none"})
    ax.title.set_position((0, 1))
    fig.tight_layout()
    lines = 3 if run.get("dummy_data") else 2
    fig.subplots_adjust(top=1 - (0.42 + 0.16 * lines) / fig.get_figheight())
    ax.texts[-1].set_position((0, 1 + (0.18 + 0.15 * (lines - 1)) / ax.get_position().height / fig.get_figheight()))
    fig_dir.mkdir(parents=True, exist_ok=True)
    out = fig_dir / f"{group_dir.name}_feature_importance.png"
    fig.savefig(out, facecolor="#ffffff")
    plt.close(fig)
    return out


def _mean_std(values: list[float]) -> dict[str, Any]:
    vals = [v for v in values if v is not None and np.isfinite(v)]
    if not vals:
        return {"mean": None, "std": None, "n": 0}
    std = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
    return {"mean": float(np.mean(vals)), "std": std, "n": len(vals)}


def summarize_group(group_dir: Path) -> dict[str, Any]:
    """Mean ± sample std (ddof=1) of the test metrics over every seed run in group_dir."""
    runs = []
    for p in sorted(group_dir.glob("seed*/run.json")):
        runs.append(json.loads(p.read_text(encoding="utf-8")))
    runs.sort(key=lambda r: r["seed"])
    if not runs:
        return {}
    classes = runs[0]["data"]["classes"]
    summary = {
        "group": group_dir.name, "seeds": [r["seed"] for r in runs], "n_runs": len(runs), "classes": classes,
        "std": "sample standard deviation (ddof=1) across seeds",
        "note": ("seeds change weight init, batch order and dropout; the train/val/test split is the "
                 "fixed Phase 3 split, so the spread is training randomness, not split variance"),
        # validation scores of each run's best epoch: use THESE to choose between settings
        "val": {k: {**_mean_std([r["best_val"][k] for r in runs]), "per_seed": [r["best_val"][k] for r in runs]}
                for k in (*SCALAR_KEYS, "loss")},
        "test": {k: {**_mean_std([r["test"][k] for r in runs]), "per_seed": [r["test"][k] for r in runs]}
                 for k in SCALAR_KEYS},
        "test_per_class_f1": {c: _mean_std([r["test_per_class_f1"][c] for r in runs]) for c in classes},
        "test_per_class_recall": {c: _mean_std([r["test_per_class_recall"][c] for r in runs]) for c in classes},
        "best_epoch": _mean_std([r["best_epoch"] for r in runs]),
        "epochs_run": [r["epochs_run"] for r in runs],
        "dummy_data": any(r["dummy_data"] for r in runs),
    }
    (group_dir / "summary.json").write_text(json.dumps(to_jsonable(summary), indent=2), encoding="utf-8")

    def fmt(ms: dict[str, Any]) -> str:
        if ms["mean"] is None:
            return "n/a"
        return f"{ms['mean']:.4f} ± {ms['std']:.4f}" if ms["std"] is not None else f"{ms['mean']:.4f}"

    lines = [f"# Centralized baseline: {group_dir.name}", "",
             f"Seeds: {summary['seeds']} (n={len(runs)}). Test set, best-validation-epoch checkpoint. "
             f"Mean ± sample std.", ""]
    if summary["dummy_data"]:
        lines += ["**DUMMY DATA - wiring check only, not a result.**", ""]
    lines += [f"Validation macro F1 (best epoch; use this to compare settings): {fmt(summary['val']['f1_macro'])}", "",
              "Test set:", "", "| metric | mean ± std | per seed |", "|---|---|---|"]
    for k in SCALAR_KEYS:
        per = ", ".join("n/a" if v is None else f"{v:.4f}" for v in summary["test"][k]["per_seed"])
        lines.append(f"| {k} | {fmt(summary['test'][k])} | {per} |")
    lines += ["", "| class | F1 mean ± std | recall mean ± std |", "|---|---|---|"]
    for c in classes:
        lines.append(f"| {c} | {fmt(summary['test_per_class_f1'][c])} | {fmt(summary['test_per_class_recall'][c])} |")
    lines += ["", f"Best epoch: {fmt(summary['best_epoch'])}; epochs run per seed: {summary['epochs_run']}", ""]
    (group_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


@hydra.main(version_base="1.3", config_path="../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    try:
        run_centralized(cfg)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        log.error("%s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
