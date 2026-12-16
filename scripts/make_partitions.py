"""
make_partitions.py - Phase 4: build every client partition and describe it.

For each strategy (IID, Dirichlet alpha 0.1 / 0.5 / 10, domain, quantity) this
calls load_partitions(cfg) - the same function Person B uses - which saves the
index plan to data/processed/<name>/partitions/. Then it writes:

    results/reports/<name>_partitions_<tag>.csv      per-client class counts
    results/reports/<name>_partitions_summary.json   sizes, skew, files, config
    results/reports/<name>_partitions.md             the same as readable tables
    results/figures/<name>_partition_<tag>.png       clients x classes heatmap
    results/logs/<name>_partitions.log

Usage (from the project root, venv active):
    python scripts/make_partitions.py data=unsw_nb15
    python scripts/make_partitions.py data=unsw_nb15 partition.num_clients=10
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import hydra
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from omegaconf import DictConfig, OmegaConf  # noqa: E402

from pq_fedids.data.loader import load_partitions, resolve_path  # noqa: E402

log = logging.getLogger("make_partitions")

# (strategy, overrides). Domain defines its own clients (one per service group).
RUNS = [
    ("iid", {}),
    ("dirichlet", {"dirichlet_alpha": 0.1}),
    ("dirichlet", {"dirichlet_alpha": 0.5}),
    ("dirichlet", {"dirichlet_alpha": 10}),
    ("domain", {}),
    ("quantity", {}),
]

# Sequential blue ramp (reference palette steps 100 -> 700) and chart ink.
RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
        "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
INK, INK_2, MUTED, SURFACE = "#0b0b0b", "#52514e", "#898781", "#fcfcfb"


def _add_file_log(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(path, mode="w", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(handler)


def run_config(cfg: DictConfig, strategy: str, overrides: dict) -> DictConfig:
    """A plain copy of cfg with partition.strategy and overrides applied."""
    c = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    c.partition.strategy = strategy
    for k, v in overrides.items():
        c.partition[k] = v
    return c


def count_table(meta: dict, class_order: list[str]) -> pd.DataFrame:
    """client x attack_cat counts (client train + local val), plus sizes."""
    counts = pd.DataFrame.from_dict(meta["client_attack_cat_counts"], orient="index")[class_order]
    sizes = pd.DataFrame(meta["client_sizes"], index=meta["client_names"])
    out = pd.concat([sizes.rename(columns={"train": "train_rows", "val": "val_rows"}),
                     counts.sum(axis=1).rename("total_rows"), counts], axis=1)
    out.index.name = "client"
    return out


def plot_heatmap(counts: pd.DataFrame, title: str, subtitle: str, path: Path) -> None:
    """Colour = class share of the client's rows (0-100 %, same scale in every
    figure); text = row count. Empty cells stay blank with an en dash."""
    share = 100 * counts.div(counts.sum(axis=1), axis=0)
    cmap = LinearSegmentedColormap.from_list("seq_blue", RAMP)
    cmap.set_bad(SURFACE)

    n_rows, n_cols = counts.shape
    fig, ax = plt.subplots(figsize=(1.0 + 0.95 * n_cols, 1.9 + 0.55 * n_rows), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    im = ax.imshow(np.ma.masked_where(counts.to_numpy() == 0, share.to_numpy()),
                   cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for i in range(n_rows):
        for j in range(n_cols):
            c, s = int(counts.iat[i, j]), float(share.iat[i, j])
            ax.text(j, i, f"{c:,}" if c else "–", ha="center", va="center", fontsize=7,
                    color=(MUTED if c == 0 else "#ffffff" if s >= 45 else INK))
    # 2px surface gaps between cells
    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.set_xticks(range(n_cols), counts.columns, rotation=35, ha="right", fontsize=8, color=INK_2)
    ax.set_yticks(range(n_rows), [f"{n}  (n = {int(t):,})" for n, t in zip(counts.index, counts.sum(axis=1))],
                  fontsize=8, color=INK_2)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(f"{title}\n", loc="left", fontsize=11.5, color=INK)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=8.5, color=INK_2, va="bottom")
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cb.set_label("Share of the client's rows (%)", fontsize=8, color=INK_2)
    cb.ax.tick_params(labelsize=7, colors=MUTED, length=0)
    cb.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def markdown(summary: dict, tables: dict[str, pd.DataFrame]) -> str:
    L = [f"# {summary['dataset']} client partitions (Phase 4)", "",
         f"Generated {summary['generated_utc']} by `scripts/make_partitions.py`, seed {summary['seed']}. "
         "Only the processed training split is partitioned; the global test set "
         f"({summary['n_test']:,} rows) is never given to a client.", "",
         "Mean TVD = average over clients of the total variation distance between the client's "
         "attack_cat mix and the pooled mix (0 = identical, 1 = no class in common). "
         "Size CV = std / mean of client sizes (0 = equal sizes).", "",
         "| Strategy | Clients | Client sizes (train + val) | Mean TVD | Max TVD | Size CV | Draws | Index file |",
         "|---|---|---|---|---|---|---|---|"]
    for tag, r in summary["runs"].items():
        L.append(f"| `{tag}` | {r['num_clients']} | {', '.join(f'{v:,}' for v in r['sizes'].values())} | "
                 f"{r['mean_tvd']:.3f} | {r['max_tvd']:.3f} | {r['size_cv']:.3f} | {r['draws']} | "
                 f"`{r['partition_file']}` |")
    L += ["", "Domain skew uses service families as a proxy for network segments (UNSW-NB15's "
          "partitioned files have no IPs, days or segments). `service` is also a model input, so "
          "its one-hot columns are constant within each domain client.", ""]
    for tag, t in tables.items():
        L += [f"## `{tag}`", "", f"![{tag}](../figures/{summary['dataset']}_partition_{tag}.png)", "",
              "| " + " | ".join([t.index.name, *t.columns]) + " |",
              "|" + "|".join(["---"] * (len(t.columns) + 1)) + "|"]
        L += ["| " + " | ".join([str(i), *(f"{int(v):,}" for v in row)]) + " |" for i, row in t.iterrows()]
        L.append("")
    return "\n".join(L)


@hydra.main(version_base="1.3", config_path="../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    name = cfg.data.name
    results = resolve_path(cfg.paths.results)
    reports, figures = results / "reports", results / "figures"
    for d in (reports, figures):
        d.mkdir(parents=True, exist_ok=True)
    _add_file_log(results / "logs" / f"{name}_partitions.log")

    summary: dict = {"dataset": name, "seed": int(cfg.seed),
                     "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                     "config": OmegaConf.to_container(cfg, resolve=True), "runs": {}}
    tables: dict[str, pd.DataFrame] = {}
    try:
        for strategy, overrides in RUNS:
            clients, (X_test, y_test), meta = load_partitions(run_config(cfg, strategy, overrides))
            tag, skew = meta["tag"], meta["skew"]
            if not tables:  # class order: most common overall first (from the first run)
                pooled = pd.DataFrame.from_dict(meta["client_attack_cat_counts"], orient="index").sum()
                class_order = list(pooled.sort_values(ascending=False).index)
            table = count_table(meta, class_order)
            tables[tag] = table
            table.to_csv(reports / f"{name}_partitions_{tag}.csv")
            plot_heatmap(table[class_order], f"{name.upper()}: {tag} - clients x attack category",
                         f"{meta['num_clients']} clients, seed {meta['seed']} | mean TVD {skew['mean_tvd']:.3f} "
                         f"| size CV {skew['size_cv']:.3f}", figures / f"{name}_partition_{tag}.png")
            summary["n_test"] = int(len(y_test))
            summary["runs"][tag] = {
                "strategy": meta["strategy"], "params": meta["params"], "num_clients": meta["num_clients"],
                "draws": meta["draws"], "partition_file": meta["partition_file"],
                "partition_source": meta["partition_source"], "client_sizes": meta["client_sizes"],
                **{k: skew[k] for k in ("sizes", "mean_tvd", "max_tvd", "size_cv",
                                        "classes_present_per_client", "tvd_per_client")},
            }
            log.info("%-16s %s draws=%d sizes=%s meanTVD=%.3f sizeCV=%.3f -> %s", tag,
                     meta["partition_source"], meta["draws"], list(skew["sizes"].values()),
                     skew["mean_tvd"], skew["size_cv"], meta["partition_file"])
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        log.error("%s", e)
        sys.exit(1)

    (reports / f"{name}_partitions_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (reports / f"{name}_partitions.md").write_text(markdown(summary, tables), encoding="utf-8")
    log.info("Saved reports to %s and figures to %s", reports.relative_to(resolve_path(".")),
             figures.relative_to(resolve_path(".")))


if __name__ == "__main__":
    main()
