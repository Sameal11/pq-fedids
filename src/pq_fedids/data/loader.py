"""
loader.py - read raw intrusion-detection datasets from disk.

Raw loading (Phase 2): every raw loader returns the data exactly as stored in
the CSV files - no rows are dropped and no values are changed. Cleaning,
encoding and scaling happen in preprocess.py (Phase 3).

Federated loading (Phase 4) - the contract with Person B:

    clients, (X_test, y_test), meta = load_partitions(cfg)
    for X_train, y_train, X_val, y_val in clients: ...

Only the processed TRAINING split is divided across clients (each client gets
a local validation split); the processed TEST split is returned whole as the
global test set and is never partitioned. `data=dummy` returns random data of
the same shape without any files.

Config fields used (configs/data/<name>.yaml):
    name, raw_dir, files.{train,test,features}, encoding, features_encoding,
    label_column, attack_cat_column, task, partition.*
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from pq_fedids.data.class_weights import (
    balanced_class_weights_from_labels,
    cap_class_weights,
    max_class_weight_from_cfg,
)
from pq_fedids.data.partition import (
    client_class_counts,
    label_skew,
    load_plan,
    make_partition_plan,
    plan_params,
    save_plan,
    strategy_tag,
)

log = logging.getLogger(__name__)

# src/pq_fedids/data/loader.py -> parents[3] is the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[3]


def resolve_path(path: str | Path) -> Path:
    """Return an absolute path. Relative paths are taken from the project root,
    so scripts behave the same whatever folder they are started from."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def read_csv_checked(
    path: str | Path,
    encoding: str = "utf-8-sig",
    required_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Read one CSV with clear errors for the usual problems.

    - Missing file  -> FileNotFoundError naming the expected location.
    - Empty file    -> ValueError.
    - Bad encoding  -> ValueError suggesting the `encoding` config field.
    - Missing label/attack columns -> ValueError listing them.

    `low_memory=False` makes pandas infer each column's type from the whole
    file instead of chunk by chunk, which avoids "mixed types" warnings.
    Pandas' default missing-value markers are kept (empty cells, "NA", "NaN",
    ...); note that "-" is NOT one of them, so UNSW-NB15's "-" (meaning
    "not used") stays a normal text value.
    """
    path = resolve_path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset file not found: {path}\n"
            f"Check `raw_dir` and `files` in the data config, and that the "
            f"CSV was downloaded into that folder."
        )
    try:
        df = pd.read_csv(path, encoding=encoding, low_memory=False)
    except pd.errors.EmptyDataError as e:
        raise ValueError(f"{path.name} is empty") from e
    except UnicodeDecodeError as e:
        raise ValueError(
            f"{path.name} could not be decoded as {encoding!r}. "
            f"Set the correct `encoding` in the data config."
        ) from e

    if required_columns:
        missing = [c for c in required_columns if c not in df.columns]
        if missing:
            raise ValueError(
                f"{path.name} is missing required column(s) {missing}. "
                f"First columns found: {list(df.columns[:5])}"
            )
    return df


def _required_columns(data_cfg: Mapping[str, Any]) -> list[str]:
    """Label columns every split must contain."""
    cols = [data_cfg["label_column"]]
    if data_cfg.get("attack_cat_column"):
        cols.append(data_cfg["attack_cat_column"])
    return cols


def load_raw_unsw_nb15(data_cfg: Mapping[str, Any]) -> dict[str, pd.DataFrame]:
    """Load the official UNSW-NB15 training and testing CSVs, unchanged.

    Returns {"train": DataFrame, "test": DataFrame}. `data_cfg` is the `data`
    section of the Hydra config (a DictConfig or a plain dict both work).
    """
    raw_dir = resolve_path(data_cfg["raw_dir"])
    encoding = data_cfg.get("encoding", "utf-8-sig")
    required = _required_columns(data_cfg)

    splits = {}
    for split in ("train", "test"):
        splits[split] = read_csv_checked(
            raw_dir / data_cfg["files"][split], encoding=encoding, required_columns=required
        )

    # Both official files must have the same columns in the same order;
    # otherwise any later train/test comparison would be meaningless.
    if list(splits["train"].columns) != list(splits["test"].columns):
        only_train = set(splits["train"].columns) - set(splits["test"].columns)
        only_test = set(splits["test"].columns) - set(splits["train"].columns)
        raise ValueError(
            f"Train and test columns differ. Only in train: {sorted(only_train)}; "
            f"only in test: {sorted(only_test)}"
        )
    return splits


def load_feature_descriptions(data_cfg: Mapping[str, Any]) -> pd.DataFrame | None:
    """Load the feature-description table, or None if the config has none.

    Header names are stripped because the UNSW file has "Type " with a
    trailing space.
    """
    name = data_cfg.get("files", {}).get("features")
    if not name:
        return None
    df = read_csv_checked(
        resolve_path(data_cfg["raw_dir"]) / name,
        encoding=data_cfg.get("features_encoding", "utf-8"),
    )
    df.columns = [str(c).strip() for c in df.columns]
    return df


# One raw loader per dataset; CIC-IDS2017 is added in a later phase.
_RAW_LOADERS: dict[str, Callable[[Mapping[str, Any]], dict[str, pd.DataFrame]]] = {
    "unsw_nb15": load_raw_unsw_nb15,
}


def load_raw_dataset(data_cfg: Mapping[str, Any]) -> dict[str, pd.DataFrame]:
    """Load the raw splits of the dataset named in `data_cfg["name"]`."""
    name = data_cfg["name"]
    if name not in _RAW_LOADERS:
        raise ValueError(f"No raw loader for dataset {name!r}. Known: {sorted(_RAW_LOADERS)}")
    return _RAW_LOADERS[name](data_cfg)


# ==========================================================================
# Phase 4: federated partitions (contract with Person B)
# ==========================================================================
class ClientData(NamedTuple):
    """One client's local data. Unpacks as (X_train, y_train, X_val, y_val)."""
    X_train: np.ndarray   # float32, shape (n_train, input_dim)
    y_train: np.ndarray   # int64 class indices
    X_val: np.ndarray
    y_val: np.ndarray


class Partitions(NamedTuple):
    """Return value of load_partitions. Unpacks as (clients, (X_test, y_test), metadata)."""
    clients: list[ClientData]
    test: tuple[np.ndarray, np.ndarray]   # global test set: never given to any client
    metadata: dict[str, Any]


PARTITION_DEFAULTS: dict[str, Any] = {
    "num_clients": 5, "strategy": "iid", "dirichlet_alpha": 0.5, "quantity_alpha": 0.5,
    "min_client_size": 1, "max_resample_tries": 1000, "local_val_size": 0.1, "reuse_saved": True,
}
TASKS = ("binary", "multiclass")


def _plain(x: Any) -> Any:
    """DictConfig -> plain dict/list (anything else unchanged)."""
    return OmegaConf.to_container(x, resolve=True) if isinstance(x, DictConfig) else x


def partition_settings(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Code defaults <- cfg.data.partition (dataset) <- cfg.partition (shared default.yaml)."""
    data_part = _plain(cfg["data"].get("partition")) or {}
    shared = _plain(cfg.get("partition")) or {}
    return {**PARTITION_DEFAULTS, **data_part, **shared}


def load_processed(cfg: Mapping[str, Any], splits: tuple[str, ...] = ("train", "val", "test")
                   ) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Read Phase 3 output: <paths.processed>/<name>/{split}.parquet + metadata.json."""
    name = cfg["data"]["name"]
    root = resolve_path(cfg["paths"]["processed"]) / name
    meta_path = root / "metadata.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"No processed data in {root}. "
                                f"Run: python scripts/preprocess.py data={name}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    frames = {}
    for s in splits:
        path = root / f"{s}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing. Run: python scripts/preprocess.py data={name}")
        frames[s] = pd.read_parquet(path)
    return frames, meta


def dataset_dims(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """input_dim, num_classes and class names for cfg.data (and cfg.data.task),
    without loading any data: the dummy config, or the processed metadata.json.
    build_model(cfg) uses this so a model always matches its data."""
    data_cfg = cfg["data"]
    task = str(data_cfg.get("task", "binary"))
    if task not in TASKS:
        raise ValueError(f"data.task must be one of {TASKS}, got {task!r}")
    if data_cfg["name"] == "dummy":
        input_dim = int(data_cfg["n_features"])
        multiclass = [str(c) for c in data_cfg["class_names"]]
    else:
        meta_path = resolve_path(cfg["paths"]["processed"]) / data_cfg["name"] / "metadata.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"{meta_path} not found. Run: python scripts/preprocess.py "
                                    f"data={data_cfg['name']} (or use data=dummy)")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        input_dim, multiclass = len(meta["feature_columns"]), list(meta["attack_cat_classes"])
    classes = ["normal", "attack"] if task == "binary" else multiclass
    return {"input_dim": input_dim, "num_classes": len(classes), "classes": classes, "task": task}


def _task_targets(df: pd.DataFrame, meta: Mapping[str, Any], task: str
                  ) -> tuple[np.ndarray, list[str], list[float]]:
    """Targets as int64 class indices, the class names in index order and the
    (train-only, Phase 3) class weights in the same order."""
    if task == "binary":
        col = meta["label_column"]
        classes, keys = ["normal", "attack"], ["0", "1"]
        y = df[col].to_numpy(dtype=np.int64)
    elif task == "multiclass":
        col = meta["attack_cat_column"]
        classes = keys = list(meta["attack_cat_classes"])
        index = {c: i for i, c in enumerate(classes)}
        mapped = df[col].astype(str).map(index)
        if mapped.isna().any():
            raise ValueError(f"Unknown {col} values: {sorted(df[col][mapped.isna()].unique())}")
        y = mapped.to_numpy(dtype=np.int64)
    else:
        raise ValueError(f"data.task must be one of {TASKS}, got {task!r}")
    weights = meta["class_weights"][col]
    return y, classes, [float(weights[k]) for k in keys]


def _fingerprint(df: pd.DataFrame) -> str:
    """Short hash of a DataFrame's contents (detects changed processed data)."""
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes()).hexdigest()[:16]


def _decode_onehot(df: pd.DataFrame, prefix: str) -> np.ndarray:
    """Recover the category of each row from one-hot columns `<prefix><value>`."""
    cols = [c for c in df.columns if c.startswith(prefix)]
    if not cols:
        raise ValueError(f"No one-hot columns start with {prefix!r}")
    values = df[cols].to_numpy()
    if not np.all(values.sum(axis=1) == 1):
        raise ValueError(f"Rows without exactly one active {prefix!r} column cannot be assigned a domain")
    return np.array([c[len(prefix):] for c in cols])[values.argmax(axis=1)]


def _counts_by_class(parts: list[np.ndarray], y: np.ndarray, n_classes: int) -> list[list[int]]:
    return [np.bincount(y[p], minlength=n_classes).tolist() for p in parts]


def load_partitions(cfg: Mapping[str, Any]) -> Partitions:
    """Split the processed training data across clients; return arrays.

    Returns Partitions(clients, (X_test, y_test), metadata):
      clients   list of ClientData(X_train, y_train, X_val, y_val), one per client
      test      the global test set (never partitioned, never in a client)
      metadata  input_dim, num_classes, classes, class_weights (list, class
                order), task, strategy/params, client sizes and class counts,
                partition_file, ...

    Settings: cfg.partition.{num_clients, strategy, dirichlet_alpha} (shared
    default.yaml) and cfg.data.partition.* (dataset config); task from
    cfg.data.task. The index plan is saved to
    <processed>/<name>/partitions/<tag>_k<clients>_seed<seed>.npz and reused
    on later runs while the training data and settings are unchanged.
    """
    data_cfg = cfg["data"]
    s = partition_settings(cfg)
    seed, task = int(cfg["seed"]), str(data_cfg.get("task", "binary"))
    if task not in TASKS:
        raise ValueError(f"data.task must be one of {TASKS}, got {task!r}")
    max_weight = max_class_weight_from_cfg(cfg)
    if data_cfg["name"] == "dummy":
        return _dummy_partitions(data_cfg, s, seed, task, max_weight)

    frames, meta = load_processed(cfg, ("train", "test"))
    train, test = frames["train"], frames["test"]
    features, cat_col = meta["feature_columns"], meta["attack_cat_column"]
    strat = train[cat_col].astype(str).to_numpy()            # Dirichlet + local val use attack_cat

    strategy, n_clients = str(s["strategy"]), int(s["num_clients"])
    dom = s.get("domain") or {}
    domain_name = str(dom.get("column_prefix", "domain")).rstrip("_")
    domains = _decode_onehot(train, dom["column_prefix"]) if strategy == "domain" else None
    common = dict(alpha=float(s["dirichlet_alpha"]), quantity_alpha=float(s["quantity_alpha"]),
                  min_size=int(s["min_client_size"]), val_frac=float(s["local_val_size"]),
                  domain_groups=dom.get("groups"), domain_name=domain_name)
    tag = strategy_tag(strategy, common["alpha"], common["quantity_alpha"], domain_name)
    path = resolve_path(cfg["paths"]["processed"]) / data_cfg["name"] / "partitions" / \
        f"{tag}_k{n_clients}_seed{seed}.npz"

    fingerprint = _fingerprint(train)
    expected = json.loads(json.dumps(plan_params(strategy, **common)))
    plan, source = None, "created"
    if s["reuse_saved"] and path.is_file():
        saved, saved_fp = load_plan(path)
        if saved_fp == fingerprint and saved.params == expected:
            plan, source = saved, "loaded"
        else:
            log.warning("Saved partition %s does not match the current data/settings; rebuilding",
                        path.name)
    if plan is None:
        plan = make_partition_plan(strategy, strat, n_clients, seed, domains=domains,
                                   max_tries=int(s["max_resample_tries"]), **common)
        save_plan(plan, path, fingerprint)

    X = train[features].to_numpy(dtype=np.float32)
    y, classes, raw_weights = _task_targets(train, meta, task)
    weights = cap_class_weights(raw_weights, max_weight)
    clients = [ClientData(X[t], y[t], X[v], y[v]) for t, v in zip(plan.train_indices, plan.val_indices)]
    X_test = test[features].to_numpy(dtype=np.float32)
    y_test, _, _ = _task_targets(test, meta, task)

    cat_counts = client_class_counts(plan.all_indices, strat, meta["attack_cat_classes"], plan.client_names)
    metadata = {
        "dataset": data_cfg["name"], "dummy": False, "task": task,
        "input_dim": X.shape[1], "num_classes": len(classes), "classes": classes,
        "class_weights": weights, "class_weights_raw": raw_weights, "max_class_weight": max_weight,
        "class_weights_note": ("GLOBAL balanced weights from the pooled training split (Phase 3), capped at "
                               "max_class_weight and normalised to mean 1: for the centralized baseline only. "
                               "FL clients use local_class_weights(y_train, num_classes, max_class_weight)."),
        "feature_names": list(features),
        "strategy": strategy, "tag": tag, "params": plan.params, "seed": seed,
        "num_clients": plan.num_clients, "client_names": plan.client_names,
        "client_sizes": [{"train": len(t), "val": len(v)} for t, v in zip(plan.train_indices, plan.val_indices)],
        "client_class_counts": _counts_by_class(plan.all_indices, y, len(classes)),
        "client_attack_cat_counts": cat_counts.to_dict(orient="index"),
        "skew": label_skew(cat_counts),
        "draws": plan.draws, "partition_source": source,
        # forward slashes so the path works for teammates on Linux/macOS too
        "partition_file": (path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path).as_posix(),
        "train_fingerprint": fingerprint, "n_test": len(y_test),
    }
    return Partitions(clients, (X_test, y_test), metadata)


def _dummy_partitions(data_cfg: Mapping[str, Any], s: Mapping[str, Any], seed: int, task: str,
                      max_weight: float | None) -> Partitions:
    """Random, learnable data with the processed dataset's shape (no files).

    Each class has its own random mean vector, so a model can learn and Person
    B can see the loss fall. Same partition code as the real data.
    """
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2026]))
    names = [str(c) for c in data_cfg["class_names"]]
    probs = np.asarray(data_cfg["class_probs"], dtype=float)
    probs = probs / probs.sum()
    d, sep = int(data_cfg["n_features"]), float(data_cfg.get("class_separation", 1.0))
    means = rng.normal(0.0, sep, size=(len(names), d))

    def sample(n: int) -> tuple[np.ndarray, np.ndarray]:
        z = rng.choice(len(names), size=n, p=probs)
        return (means[z] + rng.normal(size=(n, d))).astype(np.float32), z

    X, z = sample(int(data_cfg["n_train"]))
    X_test, z_test = sample(int(data_cfg["n_test"]))
    normal = names.index(data_cfg.get("normal_class", names[0]))
    if task == "binary":
        classes, to_y = ["normal", "attack"], (lambda zz: (zz != normal).astype(np.int64))
    else:
        classes, to_y = names, (lambda zz: zz.astype(np.int64))
    y, y_test = to_y(z), to_y(z_test)
    raw_weights = balanced_class_weights_from_labels(y, len(classes)).tolist()   # sklearn "balanced"
    weights = cap_class_weights(raw_weights, max_weight)

    strategy, n_clients = str(s["strategy"]), int(s["num_clients"])
    strat = np.array(names)[z]
    n_groups = int((s.get("domain") or {}).get("n_groups", n_clients))
    plan = make_partition_plan(
        strategy, strat, n_clients, seed,
        alpha=float(s["dirichlet_alpha"]), quantity_alpha=float(s["quantity_alpha"]),
        min_size=int(s["min_client_size"]), max_tries=int(s["max_resample_tries"]),
        val_frac=float(s["local_val_size"]),
        domains=rng.integers(0, n_groups, size=len(z)).astype(str) if strategy == "domain" else None,
        domain_groups={f"group_{g}": [str(g)] for g in range(n_groups)}, domain_name="group",
    )
    clients = [ClientData(X[t], y[t], X[v], y[v]) for t, v in zip(plan.train_indices, plan.val_indices)]
    cat_counts = client_class_counts(plan.all_indices, strat, names, plan.client_names)
    metadata = {
        "dataset": "dummy", "dummy": True, "task": task,
        "warning": "Random synthetic data - for wiring and tests only, never report its results.",
        "input_dim": d, "num_classes": len(classes), "classes": classes,
        "class_weights": weights, "class_weights_raw": raw_weights, "max_class_weight": max_weight,
        "class_weights_note": ("GLOBAL balanced weights from the dummy training rows, capped and normalised: "
                               "centralized only; FL clients use local_class_weights()."),
        "feature_names": [f"f{i}" for i in range(d)],
        "strategy": strategy, "tag": plan.tag, "params": plan.params, "seed": seed,
        "num_clients": plan.num_clients, "client_names": plan.client_names,
        "client_sizes": [{"train": len(t), "val": len(v)} for t, v in zip(plan.train_indices, plan.val_indices)],
        "client_class_counts": _counts_by_class(plan.all_indices, y, len(classes)),
        "client_attack_cat_counts": cat_counts.to_dict(orient="index"),
        "skew": label_skew(cat_counts),
        "draws": plan.draws, "partition_source": "generated (dummy, not saved)",
        "partition_file": None, "n_test": len(y_test),
    }
    return Partitions(clients, (X_test, y_test), metadata)


# ==========================================================================
# Phase 6: centralized baseline data (all pooled training data, one model)
# ==========================================================================
class CentralizedData(NamedTuple):
    """Return value of load_centralized. Unpacks as (train, val, test, metadata);
    train / val / test are (X float32, y int64) tuples."""
    train: tuple[np.ndarray, np.ndarray]
    val: tuple[np.ndarray, np.ndarray]
    test: tuple[np.ndarray, np.ndarray]
    metadata: dict[str, Any]


def load_centralized(cfg: Mapping[str, Any]) -> CentralizedData:
    """Phase 3's train / val / test splits as arrays, for cfg.data.task.

    The centralized baseline (guide Section 9: "the upper bound") trains on
    the whole training split, early-stops on the Phase 3 validation split and
    is scored once on the test split - the same global test set the
    federated runs use. Class weights are the global balanced weights from
    the training split, capped at model.loss.max_class_weight and normalised.

    data=dummy: random data of the same shape (all of the dummy training rows
    in one "client" with a 10% validation split) - for tests only.
    """
    data_cfg = cfg["data"]
    task = str(data_cfg.get("task", "binary"))
    if task not in TASKS:
        raise ValueError(f"data.task must be one of {TASKS}, got {task!r}")
    max_weight = max_class_weight_from_cfg(cfg)

    if data_cfg["name"] == "dummy":
        s = {**partition_settings(cfg), "num_clients": 1, "strategy": "iid"}
        clients, test, pmeta = _dummy_partitions(data_cfg, s, int(cfg["seed"]), task, max_weight)
        c = clients[0]
        keep = ("dataset", "dummy", "task", "warning", "input_dim", "num_classes", "classes",
                "class_weights", "class_weights_raw", "max_class_weight", "feature_names")
        meta = {k: pmeta[k] for k in keep}
        meta.update({"rows": {"train": len(c.y_train), "val": len(c.y_val), "test": len(test[1])},
                     "train_fingerprint": None,
                     "class_weights_note": "dummy training rows, capped and normalised"})
        return CentralizedData((c.X_train, c.y_train), (c.X_val, c.y_val), test, meta)

    frames, pmeta = load_processed(cfg, ("train", "val", "test"))
    features = pmeta["feature_columns"]
    arrays, classes, raw_weights = {}, None, None
    for split, df in frames.items():
        y, split_classes, split_raw = _task_targets(df, pmeta, task)
        arrays[split] = (df[features].to_numpy(dtype=np.float32), y)
        if split == "train":
            classes, raw_weights = split_classes, split_raw   # weights from TRAIN only (Phase 3)
    meta = {
        "dataset": data_cfg["name"], "dummy": False, "task": task,
        "input_dim": len(features), "num_classes": len(classes), "classes": classes,
        "class_weights": cap_class_weights(raw_weights, max_weight),
        "class_weights_raw": raw_weights, "max_class_weight": max_weight,
        "class_weights_note": ("global balanced weights from the training split (Phase 3), capped at "
                               "max_class_weight and normalised to mean 1"),
        "feature_names": list(features),
        "rows": {s: len(a[1]) for s, a in arrays.items()},
        "train_fingerprint": _fingerprint(frames["train"]),
        "preprocessing_seed": pmeta.get("seed"),
    }
    return CentralizedData(arrays["train"], arrays["val"], arrays["test"], meta)
