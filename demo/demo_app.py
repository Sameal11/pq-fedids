"""The demo's server and client (Person B, Step 10).

Same code as scripts/run_federated.py, but every party is a program of its own
that talks over the network. Each one reads its settings from its own DEMO_SETTINGS
variable, so the server cannot talk a client into switching its security off.
"""

from __future__ import annotations

import logging
import os

from flwr.app import Context
from flwr.serverapp import Grid, ServerApp
from hydra import compose, initialize_config_dir

from pq_fedids.data.loader import PROJECT_ROOT, load_partitions
from pq_fedids.fl.client import make_client_app
from pq_fedids.fl.server import make_server_app

with initialize_config_dir(config_dir=str(PROJECT_ROOT / "configs"), version_base="1.3"):
    cfg = compose("federated", overrides=os.environ.get("DEMO_SETTINGS", "data=dummy").split())

logging.basicConfig(level=logging.INFO, format="%(message)s")
for noisy in ("flwr", "httpx"):   # httpx prints a line for every request
    logging.getLogger(noisy).setLevel(logging.WARNING)
client_app = make_client_app(cfg)
server_app = ServerApp()


@server_app.main()
def main(grid: Grid, context: Context) -> None:
    _, test_set, meta = load_partitions(cfg)
    outcome: dict = {}
    print(f"\n=== PQ-FedIDS demo: {meta['num_clients']} clients, {cfg.fl.rounds} rounds, data={cfg.data.name}, "
          f"fl={cfg.fl.name}, pq={cfg.pq} ===", flush=True)
    make_server_app(cfg, meta["num_clients"], test_set, outcome)(grid, context)
    test, history = outcome["test"], outcome["history"]
    print(f"\nTEST: macro F1 {test['f1_macro']:.4f} | attacks caught {test['recall_attack']:.1%} | "
          f"false alarms {test['fpr']:.1%}")
    print(f"SECURITY: {history[-1]['security_bytes']:,} extra bytes per round, "
          f"{sum(h['rejected'] for h in history)} replies refused")
    if meta.get("dummy"):
        print("Synthetic data: this shows that the system works, it is not a result.")
    print("=== demo finished ===", flush=True)
