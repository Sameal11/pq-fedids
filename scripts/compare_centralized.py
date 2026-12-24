"""
compare_centralized.py - compare centralized settings (e.g. a loss ablation)
for one model / dataset / task, over all their seeds.

Each setting is one folder results/runs/centralized/<model>_<data>_<task>_<config id>/
(written by train_centralized.py). This script:
  1. reads every seed run in those folders (and refreshes their summary.json);
  2. names each setting by the config keys that differ between settings, and
     refuses to compare settings that differ outside `--vary` (default model.loss);
  3. picks the best setting by MEAN VALIDATION macro F1 - the test set plays
     no part in the choice;
  4. writes a table of test macro F1, FPR and per-class F1 (mean ± std) to
     results/reports/centralized_<model>_<data>_<task>_comparison.{md,json}.

Usage:
    python scripts/compare_centralized.py --task multiclass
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
    name = "focal" if loss.get("name") == "focal" else "CE"
    if name == "focal":
        name += f" (gamma {loss.get('focal_gamma', 2.0):g})"
    if not _tc.class_weights_enabled(cfg):
        return f"{name}, no class weights"
    cap = loss.get("max_class_weight", 50.0)
    return f"weighted {name}, cap {'none' if cap is None else f'{cap:g}'}"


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
    args = ap.parse_args()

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

    best = max(settings, key=lambda s: s["summary"]["val"]["f1_macro"]["mean"])
    classes = settings[0]["summary"]["classes"]
    rows = []
    for s in sorted(settings, key=lambda s: -s["summary"]["val"]["f1_macro"]["mean"]):
        sm = s["summary"]
        rows.append({"setting": s["label"], "group": s["group"], "best_by_val": s is best,
                     "seeds": sm["seeds"], "val_f1_macro": sm["val"]["f1_macro"],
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
              "selection": "highest mean validation macro F1 (best-epoch checkpoint); the test set is not used",
              "best": best["label"], "differing_config_keys": differing, "classes": classes, "rows": rows}
    (out_dir / f"{stem}.json").write_text(json.dumps(to_jsonable(report), indent=2), encoding="utf-8")

    md = [f"# Centralized {args.model} on {args.data} ({args.task}): setting comparison", "",
          f"Mean ± sample std over seeds. **Chosen by mean validation macro F1: {best['label']}** "
          f"(the test set played no part in the choice).", "",
          f"Config keys that differ: {', '.join(differing) or 'none'}", "",
          "| setting | seeds | val macro F1 | test macro F1 | test FPR | test detection rate | "
          "test precision (macro) | test recall (macro) |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        mark = " **(best by val)**" if r["best_by_val"] else ""
        md.append(f"| {r['setting']}{mark} | {len(r['seeds'])} | {fmt(r['val_f1_macro'])} | {fmt(r['test_f1_macro'])} | "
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
