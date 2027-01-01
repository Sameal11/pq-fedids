"""
compare_federated.py - compare finished federated runs over their seeds (Person B).

Reads results/runs/federated/*/seed*/ and prints one table per experiment. Runs
share a table only if everything except the fl and pq settings is the same and
the clients trained for the same number of epochs in total.
Scores are the mean ± sample standard deviation over the seeds. Choose settings
(such as fl.mu) by the validation column; the test columns are for reporting.

Usage (from the project root, venv active):
    python scripts/compare_federated.py
    python scripts/compare_federated.py --match unsw_nb15_binary --centralized-f1 0.9045
Also writes results/reports/federated_comparison.md
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import OmegaConf

from pq_fedids.data.loader import PROJECT_ROOT

COLUMNS = {"f1_macro": "macro F1", "fpr": "false alarm rate", "recall_attack": "attack recall"}
HIDDEN_FL_KEYS = ("name", "rounds", "local_epochs", "cpus_per_client")


def load_runs(root: Path) -> list[dict[str, Any]]:
    """All finished runs (run.json is written last) with their settings."""
    return [{"config": OmegaConf.to_container(OmegaConf.load(p.parent / "config.yaml")),
             **json.loads(p.read_text(encoding="utf-8"))} for p in sorted(root.glob("*/seed*/run.json"))]


def experiment(cfg: dict[str, Any]) -> tuple[str, str, str, str]:
    """(settings that must match, title, method name, rounds x epochs)."""
    fl, part = cfg["fl"], cfg["partition"]
    same = {k: v for k, v in cfg.items() if k not in ("fl", "pq", "attack", "seed", "paths", "device")}
    same["model"] = {k: v for k, v in cfg["model"].items() if k != "centralized"}
    same["epochs"] = fl["rounds"] * fl["local_epochs"]
    split = part["strategy"] + (f" alpha {part['dirichlet_alpha']}" if part["strategy"] == "dirichlet" else "")
    clients = 5 if part["strategy"] == "domain" else part["num_clients"]
    title = (f"{cfg['model']['name']}, {cfg['data']['name']}, {cfg['data']['task']}, {split}, "
             f"{clients} clients, {same['epochs']} local epochs in total")
    extra = [f"{k}={v}" for k, v in fl.items() if k not in HIDDEN_FL_KEYS]
    if cfg["pq"] != "off":
        extra.append(f"pq={cfg['pq']}")
    attack = cfg.get("attack", {"name": "none"})   # runs made before Step 8 have no entry
    if attack["name"] != "none":
        extra.append("+ " + " ".join([attack["name"], *(f"{k}={v}" for k, v in attack.items() if k != "name")]))
    return (json.dumps(same, sort_keys=True), title, " ".join([fl["name"], *extra]),
            f"{fl['rounds']} x {fl['local_epochs']}")


def mean_std(values: list[float | None]) -> str:
    if any(v is None for v in values):   # undefined score, saved as null
        return "n/a"
    std = f" ± {np.std(values, ddof=1):.4f}" if len(values) > 1 else ""
    return f"{np.mean(values):.4f}{std}"


def report(runs: list[dict[str, Any]], centralized_f1: float | None = None) -> str:
    tables: dict[tuple[str, str], dict[tuple[str, str], list]] = defaultdict(lambda: defaultdict(list))
    for run in runs:
        key, title, method, schedule = experiment(run["config"])
        tables[key, title][method, schedule].append(run)

    lines = ["# Federated runs compared", "", "Mean ± sample standard deviation over seeds.",
             "Choose settings by the validation column only. The other scores are from the test set.", ""]
    for (_, title), methods in sorted(tables.items(), key=lambda t: t[0][1]):
        gap = " gap to centralized (F1 points) |" if centralized_f1 is not None else ""
        lines += [f"## {title}", ""]
        if any(r["synthetic_data"] for rs in methods.values() for r in rs):
            lines += ["**SYNTHETIC data: a wiring check, not a result.**", ""]
        lines += [f"| method | rounds x epochs | seeds | validation macro F1 | {COLUMNS['f1_macro']} |{gap} "
                  + " | ".join(list(COLUMNS.values())[1:]) + " |",
                  "|---" * (len(COLUMNS) + 4 + bool(gap)) + "|"]
        for (method, schedule), rs in sorted(methods.items()):
            cells = [mean_std([r["test"][k] for r in rs]) for k in COLUMNS]
            if gap:
                f1 = [r["test"]["f1_macro"] for r in rs]
                cells.insert(1, "n/a" if None in f1 else f"{100 * (np.mean(f1) - centralized_f1):+.1f}")
            # local_only has no global model, so no validation score that compares.
            cells.insert(0, mean_std([r["last_round"].get("val_f1_macro") for r in rs]))
            lines.append(f"| {method} | {schedule} | {len(rs)} | " + " | ".join(cells) + " |")
        seeds = [sorted(r["seed"] for r in rs) for rs in methods.values()]
        if min(map(len, seeds)) < 5:
            lines += ["", "Note: fewer than 5 seeds for at least one method (the guide asks for 5)."]
        if any(s != seeds[0] for s in seeds):
            lines += ["", "Note: the methods were run with different seeds."]
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare finished federated runs over their seeds.")
    parser.add_argument("--results", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--match", default="", help="only run folders whose name contains this text")
    parser.add_argument("--centralized-f1", type=float, help="centralized macro F1 to compare with")
    args = parser.parse_args()

    runs = [r for r in load_runs(args.results / "runs" / "federated") if args.match in r["group"]]
    if not runs:
        raise SystemExit("no finished runs found, start with scripts/run_federated.py")
    text = report(runs, args.centralized_f1)
    out = args.results / "reports" / "federated_comparison.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
