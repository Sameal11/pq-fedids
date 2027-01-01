"""
run_federated.py - run one federated training experiment (Person B).

The clients are simulated on this machine as Ray processes. fl=local_only is the
lower bound without any sharing (see fl/local_only.py). One run writes
    results/runs/federated/<model>_<data>_<task>_<partition>_<fl>_<config id>/seed<seed>/
        config.yaml        the exact settings
        history.csv        one row per round: train loss, validation scores, bytes, seconds
        test_metrics.json  the final global model on the global test set (scored once)
        model.pt           the final global weights (local_only: one set per client)
        run.json           summary, library versions and git commit (written last)
<config id> is a hash of all settings except the seed, so different settings
never overwrite each other. Running the same settings and seed again does.

Usage (from the project root, venv active):
    python scripts/run_federated.py data=dummy fl.rounds=3          # quick check, synthetic data
    python scripts/run_federated.py data=unsw_nb15 model=mlp fl=fedavg pq=off
    python scripts/run_federated.py data=unsw_nb15 fl=fedprox fl.mu=0.1
    python scripts/run_federated.py data=unsw_nb15 fl=local_only
    python scripts/run_federated.py data=unsw_nb15 pq=pq            # needs keys, see configs/federated.yaml
    python scripts/run_federated.py data=unsw_nb15 partition.num_clients=10 attack=label_flipping attack.fraction=0.1
    python scripts/run_federated.py data=unsw_nb15 partition.num_clients=10 attack=model_poisoning
    python scripts/run_federated.py -m partition.strategy=iid,dirichlet seed=42,43,44,45,46
"""

from __future__ import annotations

import os

# Must be set before flwr is imported. Flower sends anonymous usage data by default.
os.environ.setdefault("FLWR_TELEMETRY_ENABLED", "0")

import hashlib
import json
import logging
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import flwr
import hydra
import pandas as pd
import torch
from flwr.simulation import run_simulation
from omegaconf import DictConfig, OmegaConf

from pq_fedids.attacks import malicious_clients
from pq_fedids.data.loader import PROJECT_ROOT, load_partitions, resolve_path
from pq_fedids.evaluation.metrics import SCALAR_KEYS, to_jsonable
from pq_fedids.fl.client import make_client_app
from pq_fedids.fl.local_only import run_local_only
from pq_fedids.fl.server import make_server_app

log = logging.getLogger("run_federated")


def config_id(cfg: DictConfig) -> str:
    """Short hash of every setting that can change the result, except the seed."""
    c = OmegaConf.to_container(cfg, resolve=True)
    for key in ("seed", "paths", "device"):
        c.pop(key, None)
    c["model"].pop("centralized", None)
    c["fl"].pop("cpus_per_client", None)
    if c["attack"]["name"] == "none":   # keeps the ids of runs made before attacks existed
        c.pop("attack")
    return hashlib.sha1(json.dumps(c, sort_keys=True).encode()).hexdigest()[:8]


def git_state() -> dict[str, Any]:
    """Commit, and whether files differ from it. Empty if git is not available."""
    try:
        def git(*args: str) -> str:
            return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True,
                                  text=True, check=True).stdout.strip()
        return {"commit": git("rev-parse", "HEAD"), "uncommitted_changes": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {}


def run(cfg: DictConfig) -> Path:
    clients, test_set, meta = load_partitions(cfg)
    num_clients = meta["num_clients"]   # partition.strategy=domain always has 5
    local_only = cfg.fl.name == "local_only"
    malicious = malicious_clients(cfg, num_clients)
    outcome: dict[str, Any] = {}
    if not local_only:   # built first, so a wrong setting fails before anything is written
        server_app = make_server_app(cfg, num_clients, test_set, outcome)

    group = f"{cfg.model.name}_{cfg.data.name}_{cfg.data.task}_{meta['tag']}_{cfg.fl.name}_{config_id(cfg)}"
    folder = resolve_path(cfg.paths.results) / "runs" / "federated" / group / f"seed{cfg.seed}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "run.json").unlink(missing_ok=True)   # it marks a finished run
    OmegaConf.save(cfg, folder / "config.yaml", resolve=True)
    log.info("%d clients (%s), %d rounds -> %s", num_clients, meta["tag"], cfg.fl.rounds, folder)
    if malicious:
        log.info("ATTACK %s: malicious clients %s", OmegaConf.to_container(cfg.attack), malicious)

    start = time.perf_counter()
    if local_only:
        outcome.update(run_local_only(cfg, clients, meta, test_set))
    else:
        run_simulation(server_app=server_app, client_app=make_client_app(cfg), num_supernodes=num_clients,
                       backend_config={"client_resources": {"num_cpus": cfg.fl.cpus_per_client,
                                                            "num_gpus": 0.0}})
    if "test" not in outcome:
        raise RuntimeError("the federated run did not finish, see the log above")

    test, history = outcome["test"], outcome["history"]
    pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
    (folder / "test_metrics.json").write_text(json.dumps(to_jsonable(test), indent=2), encoding="utf-8")
    torch.save({"state_dict": outcome["state_dict"], "round": cfg.fl.rounds}, folder / "model.pt")
    (folder / "run.json").write_text(json.dumps(to_jsonable({
        "group": group, "seed": cfg.seed, "synthetic_data": bool(meta.get("dummy", False)),
        "num_clients": num_clients, "client_sizes": meta["client_sizes"], "skew": meta["skew"],
        "malicious_clients": malicious,
        "rounds": cfg.fl.rounds, "seconds": time.perf_counter() - start,
        "last_round": history[-1], "test": {k: test[k] for k in SCALAR_KEYS},
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "flwr": flwr.__version__},
        "git": git_state(), "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }), indent=2), encoding="utf-8")

    log.info("TEST (%s): macro F1 %.4f | FPR %.4f | accuracy %.4f%s",
             "mean of the clients' own models" if local_only else "final model", test["f1_macro"],
             test["fpr"], test["accuracy"],
             "  <- SYNTHETIC data, not a result" if meta.get("dummy") else "")
    return folder


@hydra.main(version_base="1.3", config_path="../configs", config_name="federated")
def main(cfg: DictConfig) -> None:
    logging.getLogger("flwr").setLevel(logging.WARNING)   # our own round lines are enough
    run(cfg)


if __name__ == "__main__":
    main()
