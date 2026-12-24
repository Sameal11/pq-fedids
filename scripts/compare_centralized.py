"""
compare_centralized.py - compare centralized settings (e.g. a loss ablation)
for one model / dataset / task, over all their seeds.

Each setting is one folder results/runs/centralized/<model>_<data>_<task>_<config id>/
(written by train_centralized.py). This script:
  1. reads every seed run in those folders (and refreshes their summary.json);
  2. names each setting by the config keys that differ between settings, and
     refuses to compare settings that differ outside `--vary` (default model.loss);
  3. picks a setting with SELECTION_RULE (validation data only - the test set
     plays no part in the choice):
       leader = highest mean validation macro F1;
       ties   = settings whose mean val macro F1 >= leader mean - leader std;
       chosen = among the ties, the lowest mean VALIDATION FPR.
     The tie rule was added in Phase 7, after the XGBoost multiclass near-tie
     (val macro F1 0.7072 ± 0.0136 weighted vs 0.7056 ± 0.0079 unweighted, but
     val FPR 0.186 vs 0.051); it applies to every model;
  4. writes a table of test macro F1, FPR and per-class F1 (mean ± std) to
     results/reports/centralized_<model>_<data>_<task>_comparison.{md,json}.

Across models (--across-models): for each model, the setting its CURRENT default
config selects (configs/model/<name>.yaml for that task), side by side, e.g. MLP vs
XGBoost; written to results/reports/centralized_<data>_<task>_<models>.{md,json}.

Usage:
    python scripts/compare_centralized.py --task multiclass
    python scripts/compare_centralized.py --model xgboost --task binary --min-runs 5
    python scripts/compare_centralized.py --across-models mlp xgboost --task binary --min-runs 5
    python scripts/compare_centralized.py --across-models mlp xgboost --task multiclass --min-runs 5 \
        --also "xgboost:model.loss.use_class_weights.multiclass=true"     # extra (non-default) row
    python scripts/compare_centralized.py --task multiclass --seeds 42 43 44 45 46 --min-runs 5
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import yaml

from pq_fedids.data.loader import PROJECT_ROOT
from pq_fedids.evaluation.metrics import to_jsonable

_spec = importlib.util.spec_from_file_location("train_centralized", Path(__file__).with_name("train_centralized.py"))
_tc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tc)


def _flatten(d: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(d, dict):
        out = {}
        for k, v in d.items():
            out.update(_flatten(v, f"{prefix}{k}."))
        return out
    return {prefix[:-1]: d}


def loss_label(cfg: dict[str, Any]) -> str:
    """Readable name of the loss settings, e.g. 'weighted CE (cap 50)'."""
    loss = cfg["model"].get("loss") or {}
    if cfg["model"].get("name") == "xgboost":
        if not _tc.class_weights_enabled(cfg):
            return "XGBoost, no sample weights"
        cap = loss.get("max_class_weight", 50.0)
        return f"XGBoost, sample weights cap {'none' if cap is None else f'{cap:g}'}"
    name = "focal" if loss.get("name") == "focal" else "CE"
    if name == "focal":
        name += f" (gamma {loss.get('focal_gamma', 2.0):g})"
    if not _tc.class_weights_enabled(cfg):
        return f"{name}, no class weights"
    cap = loss.get("max_class_weight", 50.0)
    return f"weighted {name}, cap {'none' if cap is None else f'{cap:g}'}"


SELECTION_RULE = ("highest mean validation macro F1; settings within one std (of the leader) of it are "
                  "ties, and among ties the lowest mean validation FPR wins. Test set not used.")


def select_setting(items: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    """Apply SELECTION_RULE. items: dicts with item["summary"]["val"][metric] = {mean, std}.
    Returns (chosen, ties, reason); ties includes the leader."""
    def val(it, k):
        return it["summary"]["val"][k]
    leader = max(items, key=lambda it: val(it, "f1_macro")["mean"])
    lead = val(leader, "f1_macro")
    threshold = lead["mean"] - (lead["std"] or 0.0)
    ties = [it for it in items if val(it, "f1_macro")["mean"] >= threshold]
    fpr = lambda it: val(it, "fpr")["mean"] if val(it, "fpr")["mean"] is not None else float("inf")
    chosen = min(ties, key=fpr) if len(ties) > 1 else leader
    if chosen is leader and len(ties) == 1:
        reason = f"highest mean val macro F1 ({lead['mean']:.4f}); no other setting within one std ({threshold:.4f})"
    elif chosen is leader:
        reason = (f"highest mean val macro F1 ({lead['mean']:.4f}) and lowest val FPR among the "
                  f"{len(ties)} settings within one std (>= {threshold:.4f})")
    else:
        reason = (f"tie rule: within one std of the leader's val macro F1 ({lead['mean']:.4f} - {lead['std']:.4f} "
                  f"= {threshold:.4f}) and lowest val FPR ({fpr(chosen):.4f} vs leader {fpr(leader):.4f})")
    return chosen, ties, reason


def fmt(ms: dict[str, Any], digits: int = 4) -> str:
    if ms.get("mean") is None:
        return "n/a"
    return f"{ms['mean']:.{digits}f} ± {ms['std']:.{digits}f}" if ms.get("std") is not None else f"{ms['mean']:.{digits}f}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="mlp")
    ap.add_argument("--data", default="unsw_nb15")
    ap.add_argument("--task", default="multiclass", choices=["binary", "multiclass"])
    ap.add_argument("--vary", default="model.loss", help="config prefix allowed to differ between settings")
    ap.add_argument("--seeds", type=int, nargs="*", help="only use these seeds (default: all found)")
    ap.add_argument("--min-runs", type=int, default=1, help="skip settings with fewer seed runs than this")
    ap.add_argument("--results", default=str(PROJECT_ROOT / "results"))
    ap.add_argument("--across-models", nargs="+", metavar="MODEL",
                    help="compare each model's current default setting instead of settings of one model")
    ap.add_argument("--also", action="append", default=[], metavar="MODEL:OVERRIDE[,OVERRIDE]",
                    help="with --across-models: add a non-default setting as an extra row")
    args = ap.parse_args()
    if args.across_models:
        return compare_models(args)

    base = Path(args.results) / "runs" / "centralized"
    groups = sorted(base.glob(f"{args.model}_{args.data}_{args.task}_*"))
    settings = []
    for g in groups:
        run_dirs = sorted(d for d in g.glob("seed*") if (d / "run.json").is_file()
                          and (not args.seeds or int(d.name[4:]) in args.seeds))
        if len(run_dirs) < args.min_runs:
            print(f"skip {g.name}: {len(run_dirs)} runs (< --min-runs {args.min_runs})")
            continue
        cfg = yaml.safe_load((run_dirs[0] / "config.yaml").read_text(encoding="utf-8"))
        if args.seeds:   # summarise only the requested seeds, without touching the folder's summary
            runs = [json.loads((d / "run.json").read_text(encoding="utf-8")) for d in run_dirs]
            summary = _summary_of(runs)
        else:
            summary = _tc.summarize_group(g)
        settings.append({"group": g.name, "cfg": cfg, "label": loss_label(cfg), "summary": summary})
    if not settings:
        print(f"No runs found under {base} for {args.model}_{args.data}_{args.task}_*")
        return 1

    # What differs between settings? Only keys under --vary may.
    flat = [_flatten({k: v for k, v in s["cfg"].items() if k not in _tc.NOT_IN_CONFIG_ID}) for s in settings]
    for f in flat:
        f.pop("data.partition", None)
        for k in [k for k in f if k.startswith("data.partition.")]:
            f.pop(k)
    keys = sorted(set().union(*flat))
    differing = [k for k in keys if len({json.dumps(f.get(k)) for f in flat}) > 1]
    outside = [k for k in differing if not k.startswith(args.vary)]
    if outside:
        print(f"ERROR: settings also differ outside {args.vary}: {outside}. Not a fair comparison.")
        return 2

    best, ties, reason = select_setting(settings)
    classes = settings[0]["summary"]["classes"]
    rows = []
    for s in sorted(settings, key=lambda s: -s["summary"]["val"]["f1_macro"]["mean"]):
        sm = s["summary"]
        rows.append({"setting": s["label"], "group": s["group"], "chosen": s is best,
                     "tie": any(s is x for x in ties),
                     "seeds": sm["seeds"], "val_f1_macro": sm["val"]["f1_macro"], "val_fpr": sm["val"]["fpr"],
                     "test_f1_macro": sm["test"]["f1_macro"], "test_fpr": sm["test"]["fpr"],
                     "test_recall_attack": sm["test"]["recall_attack"],
                     "test_precision_macro": sm["test"]["precision_macro"],
                     "test_recall_macro": sm["test"]["recall_macro"],
                     "test_per_class_f1": sm["test_per_class_f1"],
                     "epochs_run": sm["epochs_run"]})

    out_dir = Path(args.results) / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"centralized_{args.model}_{args.data}_{args.task}_comparison"
    report = {"model": args.model, "dataset": args.data, "task": args.task,
              "selection": SELECTION_RULE, "best": best["label"], "reason": reason, "differing_config_keys": differing, "classes": classes, "rows": rows}
    (out_dir / f"{stem}.json").write_text(json.dumps(to_jsonable(report), indent=2), encoding="utf-8")

    md = [f"# Centralized {args.model} on {args.data} ({args.task}): setting comparison", "",
          f"Mean ± sample std over seeds. **Chosen: {best['label']}** - {reason}.", "",
          f"Rule: {SELECTION_RULE}", "",
          f"Config keys that differ: {', '.join(differing) or 'none'}", "",
          "| setting | seeds | val macro F1 | val FPR | test macro F1 | test FPR | test detection rate | "
          "test precision (macro) | test recall (macro) |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        mark = " **(chosen)**" if r["chosen"] else (" (tie)" if r["tie"] else "")
        md.append(f"| {r['setting']}{mark} | {len(r['seeds'])} | {fmt(r['val_f1_macro'])} | {fmt(r['val_fpr'])} | "
                  f"{fmt(r['test_f1_macro'])} | "
                  f"{fmt(r['test_fpr'])} | {fmt(r['test_recall_attack'])} | {fmt(r['test_precision_macro'])} | "
                  f"{fmt(r['test_recall_macro'])} |")
    md += ["", "Test F1 per class (mean ± std):", "",
           "| class | " + " | ".join(r["setting"] for r in rows) + " |", "|---" * (len(rows) + 1) + "|"]
    for c in classes:
        md.append(f"| {c} | " + " | ".join(fmt(r["test_per_class_f1"][c], 3) for r in rows) + " |")
    md.append("")
    (out_dir / f"{stem}.md").write_text("\n".join(md), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(md))
    print(f"wrote {out_dir / stem}.md and .json")
    return 0


def _default_group(model: str, data: str, task: str, overrides: tuple[str, ...] = ()) -> str:
    """Folder name of the setting the current default config of `model` (plus overrides) selects."""
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(PROJECT_ROOT / "configs"), version_base="1.3"):
        cfg = compose("default", overrides=[f"data={data}", f"model={model}", f"data.task={task}", *overrides])
    return f"{model}_{data}_{task}_{_tc.config_id(cfg)}"


ACROSS_KEYS = (("f1_macro", "macro F1"), ("fpr", "FPR"), ("roc_auc_macro", "ROC-AUC (macro OvR)"),
               ("pr_auc_macro", "PR-AUC (macro OvR)"), ("roc_auc_attack", "ROC-AUC (attack vs normal)"),
               ("pr_auc_attack", "PR-AUC (attack vs normal)"))


def compare_models(args) -> int:
    base = Path(args.results) / "runs" / "centralized"
    rows = []
    wanted = [(m, (), False) for m in args.across_models]
    for spec in args.also:
        model, _, over = spec.partition(":")
        wanted.append((model, tuple(o for o in over.split(",") if o), True))
    for model, overrides, extra in wanted:
        group = base / _default_group(model, args.data, args.task, overrides)
        run_dirs = sorted(d for d in group.glob("seed*") if (d / "run.json").is_file()
                          and (not args.seeds or int(d.name[4:]) in args.seeds))
        if len(run_dirs) < args.min_runs:
            print(f"ERROR: {group.name} (current default of {model}) has {len(run_dirs)} runs, "
                  f"need --min-runs {args.min_runs}. Train it first.")
            return 1
        runs = [json.loads((d / "run.json").read_text(encoding="utf-8")) for d in run_dirs]
        cfg = yaml.safe_load((run_dirs[0] / "config.yaml").read_text(encoding="utf-8"))
        rows.append({"model": model, "setting": loss_label(cfg) + (" (alternative, not default)" if extra else ""),
                     "default": not extra, "overrides": list(overrides), "group": group.name, **_summary_of(runs)})

    stem = f"centralized_{args.data}_{args.task}_{'_vs_'.join(args.across_models)}"
    out_dir = Path(args.results) / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"dataset": args.data, "task": args.task, "models": args.across_models,
              "note": "each model's current default setting; test set, mean ± sample std over seeds", "rows": rows}
    (out_dir / f"{stem}.json").write_text(json.dumps(to_jsonable(report), indent=2), encoding="utf-8")
    md = [f"# Centralized baselines on {args.data} ({args.task}): {' vs '.join(args.across_models)}", "",
          "Each model's current default setting. Test set (scored once per run), mean ± sample std over seeds.", "",
          f"Defaults chosen with: {SELECTION_RULE}", "",
          "| model | setting | seeds | val macro F1 | val FPR | " + " | ".join(f"test {n}" for _, n in ACROSS_KEYS) + " |",
          "|---|---|---|---|---|" + "---|" * len(ACROSS_KEYS)]
    for r in rows:
        md.append(f"| {r['model']} | {r['setting']} | {len(r['seeds'])} | {fmt(r['val']['f1_macro'])} | {fmt(r['val']['fpr'])} | "
                  + " | ".join(fmt(r["test"][k]) for k, _ in ACROSS_KEYS) + " |")
    classes = rows[0]["classes"]
    md += ["", "Test F1 per class (mean ± std):", "",
           "| class | " + " | ".join(r["model"] + ("" if r["default"] else " (alt.)") for r in rows) + " |", "|---" * (len(rows) + 1) + "|"]
    for c in classes:
        md.append(f"| {c} | " + " | ".join(fmt(r["test_per_class_f1"][c], 3) for r in rows) + " |")
    md.append("")
    (out_dir / f"{stem}.md").write_text("\n".join(md), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(md))
    print(f"wrote {out_dir / stem}.md and .json")
    return 0


def _summary_of(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Same statistics as train_centralized.summarize_group, for a chosen subset of runs."""
    runs = sorted(runs, key=lambda r: r["seed"])
    classes = runs[0]["data"]["classes"]
    ms = _tc._mean_std
    keys = _tc.SCALAR_KEYS
    return {"seeds": [r["seed"] for r in runs], "classes": classes,
            "val": {k: ms([r["best_val"][k] for r in runs]) for k in (*keys, "loss")},
            "test": {k: ms([r["test"][k] for r in runs]) for k in keys},
            "test_per_class_f1": {c: ms([r["test_per_class_f1"][c] for r in runs]) for c in classes},
            "epochs_run": [r["epochs_run"] for r in runs]}


if __name__ == "__main__":
    sys.exit(main())
