"""
model_summary.py - Phase 5: build the model for both tasks and report its size.

Prints the layer table, parameter count and the size of one model update, the
plaintext that Person C's PQ envelope encrypts and signs each round:
  raw bytes     = parameter values x 4 (float32)
  Flower bytes  = what Flower actually sends (np.save per array, headers incl.),
                  cross-checked against flwr.common.ndarrays_to_parameters.

Usage (from the project root, venv active):
    python scripts/model_summary.py data=unsw_nb15 model=mlp
    python scripts/model_summary.py data=dummy model=mlp model.norm=layernorm

Writes results/reports/<model>_<data>_size.json and results/logs/<model>_<data>_size.log
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone

import hydra
from omegaconf import DictConfig, OmegaConf

from pq_fedids.data.loader import resolve_path
from pq_fedids.models import build_model, get_weights, model_size_report

log = logging.getLogger("model_summary")

# Guide Section 9 (stated there, NOT measured here; Person C measures the real ones).
GUIDE_PQ_UPLOAD_BYTES = 4425     # ML-KEM-768 ciphertext + ML-DSA-65 signature + GCM nonce/tag
GUIDE_PQ_DOWNLOAD_BYTES = 4493   # ML-KEM-768 public key + ML-DSA-65 signature


def flower_payload_bytes(weights) -> int | None:
    """Bytes in Flower's own Parameters message, or None if flwr is missing."""
    try:
        from flwr.common import ndarrays_to_parameters
    except ImportError:
        return None
    return sum(len(t) for t in ndarrays_to_parameters(weights).tensors)


@hydra.main(version_base="1.3", config_path="../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    tag = f"{cfg.model.name}_{cfg.data.name}"
    results = resolve_path(cfg.paths.results)
    (results / "logs").mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(results / "logs" / f"{tag}_size.log", mode="w", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(handler)

    out = {"model": cfg.model.name, "dataset": cfg.data.name, "seed": int(cfg.seed),
           "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "config": OmegaConf.to_container(cfg, resolve=True), "tasks": {}}
    try:
        for task in ("binary", "multiclass"):
            c = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
            c.data.task = task
            model = build_model(c)
            rep = model_size_report(model)
            flwr_bytes = flower_payload_bytes(get_weights(model))
            rep["flower_bytes_checked_with_flwr"] = flwr_bytes
            rep["guide_pq_upload_overhead_pct"] = round(100 * GUIDE_PQ_UPLOAD_BYTES / rep["flower_bytes"], 2)
            rep["guide_pq_download_overhead_pct"] = round(100 * GUIDE_PQ_DOWNLOAD_BYTES / rep["flower_bytes"], 2)
            out["tasks"][task] = rep

            log.info("=== %s | task=%s | input_dim=%d | classes=%d %s", cfg.model.name, task,
                     model.input_dim, model.num_classes, model.classes)
            log.info("%s", model)
            log.info("  %-18s %-12s %10s %12s %14s", "array", "shape", "values", "raw bytes", "Flower bytes")
            for layer in rep["layers"]:
                log.info("  %-18s %-12s %10s %12s %14s", layer["name"], "x".join(map(str, layer["shape"])),
                         f"{layer['values']:,}", f"{layer['raw_bytes']:,}", f"{layer['flower_bytes']:,}")
            log.info("  parameters: %s (trainable %s) | arrays: %d | buffers: %d",
                     f"{rep['n_parameters']:,}", f"{rep['n_trainable_parameters']:,}",
                     rep["n_arrays"], rep["n_buffers"])
            log.info("  update size: %s B raw float32 = %.1f KiB | %s B as sent by Flower | flwr check: %s",
                     f"{rep['raw_bytes']:,}", rep["raw_bytes"] / 1024, f"{rep['flower_bytes']:,}",
                     "n/a (flwr not installed)" if flwr_bytes is None else
                     f"{flwr_bytes:,} B ({'match' if flwr_bytes == rep['flower_bytes'] else 'MISMATCH'})")
            log.info("  guide PQ figures (not measured): +%s B upload = %.2f%%, +%s B download = %.2f%% of this update",
                     f"{GUIDE_PQ_UPLOAD_BYTES:,}", rep["guide_pq_upload_overhead_pct"],
                     f"{GUIDE_PQ_DOWNLOAD_BYTES:,}", rep["guide_pq_download_overhead_pct"])
    except (FileNotFoundError, ValueError) as e:
        log.error("%s", e)
        sys.exit(1)

    path = results / "reports" / f"{tag}_size.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    log.info("Saved %s", path.relative_to(resolve_path(".")).as_posix())


if __name__ == "__main__":
    main()
