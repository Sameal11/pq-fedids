"""
run_ablation.py - run a set of federated experiments over several seeds (Person B).

Each experiment is one run of run_federated.py. Runs that already finished are
skipped, so the script can be stopped with Ctrl+C and started again. At the end
it prints the comparison table (scripts/compare_federated.py).

Usage (from the project root, venv active):
    python scripts/run_ablation.py --list                  # the sets and their size
    python scripts/run_ablation.py attacks                 # attacks x defences
    python scripts/run_ablation.py skew --seeds 42         # quick look with one seed
    python scripts/run_ablation.py clients --dry-run       # show what would run

--jobs 2 is the limit on a computer with 8 GB of memory.
"""

from __future__ import annotations

import argparse
import itertools
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from hydra import compose, initialize_config_dir

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_federated import load_runs, report  # noqa: E402
from run_federated import config_id  # noqa: E402

from pq_fedids.data.loader import PROJECT_ROOT  # noqa: E402

DEFENCES = ["fl=fedavg", "fl=median", "fl=trimmed_mean", "fl=krum", "fl=norm_clipping"]
ATTACKS = ["attack=none",
           "attack=label_flipping attack.fraction=0.1",
           "attack=label_flipping attack.fraction=0.3",
           "attack=model_poisoning attack.scale=10",
           "attack=model_poisoning attack.scale=-10",
           "attack=model_poisoning attack.scale=10 attack.labels=to_normal"]
SPLITS = ["partition.strategy=iid", "partition.strategy=dirichlet partition.dirichlet_alpha=0.5",
          "partition.strategy=dirichlet partition.dirichlet_alpha=0.1"]
METHODS = ["fl=fedavg", "fl=fedprox fl.mu=0.01", "fl=fedprox fl.mu=0.1", "fl=local_only"]

# Every set is a list of parts, and one experiment takes one entry of each part.
SETS: dict[str, list[list[str]]] = {
    "attacks": [["partition.num_clients=10"], ATTACKS, DEFENCES],                     # guide Section 10
    "attacks_skew": [["partition.num_clients=10"], SPLITS[1:2], [ATTACKS[i] for i in (0, 2, 5)], DEFENCES],
    "skew": [SPLITS, METHODS],
    "clients": [[f"partition.num_clients={n}" for n in (3, 5, 10, 20)]],
    "models": [["model=mlp", "model=cnn1d"]],
}

HYDRA_LOCK = threading.Lock()


def experiments(name: str) -> list[list[str]]:
    return [" ".join(parts).split() for parts in itertools.product(*SETS[name])]


def finished(overrides: list[str], results: Path) -> Path | None:
    """The result file of this experiment, if it has one."""
    # Hydra allows only one open configuration per process, and run_one calls this from several threads.
    with HYDRA_LOCK, initialize_config_dir(config_dir=str(PROJECT_ROOT / "configs"), version_base="1.3"):
        cfg = compose("federated", overrides=overrides)
    return next((results / "runs" / "federated").glob(f"*_{config_id(cfg)}/seed{cfg.seed}/run.json"), None)


def run_one(overrides: list[str], results: Path) -> bool:
    start = time.perf_counter()
    done = subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / "run_federated.py"), *overrides,
                           f"paths.results={results}"], cwd=PROJECT_ROOT, capture_output=True, text=True)
    ok = done.returncode == 0 and finished(overrides, results) is not None
    print(f"{'ok    ' if ok else 'FAILED'} {time.perf_counter() - start:4.0f}s  {' '.join(overrides)}", flush=True)
    if not ok:
        print("       " + "\n       ".join((done.stderr + done.stdout).strip().splitlines()[-8:]), flush=True)
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a set of federated experiments.")
    parser.add_argument("set", nargs="?", choices=SETS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--data", default="unsw_nb15")
    parser.add_argument("--extra", nargs="*", default=[], metavar="KEY=VALUE",
                        help="settings for all runs, for example data.task=multiclass fl.local_epochs=5")
    parser.add_argument("--jobs", type=int, default=2, help="runs at the same time")
    parser.add_argument("--results", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.list or args.set is None:
        for name in SETS:
            print(f"{name:<14}{len(experiments(name)):3d} experiments per seed")
        return

    results = args.results.resolve()
    # One seed after the other, so there is a complete picture early on.
    todo = [[f"data={args.data}", *e, *args.extra, f"seed={s}"] for s in args.seeds for e in experiments(args.set)]
    missing = [o for o in todo if finished(o, results) is None]
    print(f"{args.set}: {len(todo)} runs, {len(todo) - len(missing)} already finished, {len(missing)} to do", flush=True)
    if args.dry_run:
        print("\n".join(" ".join(o) for o in missing))
        return
    with ThreadPoolExecutor(args.jobs) as pool:
        failed = pool.map(lambda o: run_one(o, results), missing)
        failed = sum(not ok for ok in failed)

    folders = {p.parent for o in todo if (p := finished(o, results))}
    runs = [r for r in load_runs(results / "runs" / "federated")
            if results / "runs" / "federated" / r["group"] / f"seed{r['seed']}" in folders]
    text = report(runs)
    out = results / "reports" / f"ablation_{args.set}.md"
    if args.extra:
        out = out.with_stem(out.stem + "_" + "_".join(args.extra).replace("=", "-").replace("/", "-"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"\n{text}\nsaved: {out}")
    if failed:
        raise SystemExit(f"{failed} run(s) failed, see above. Start the same command again to retry them.")


if __name__ == "__main__":
    main()
