"""
loader.py - read raw intrusion-detection datasets from disk.

Phase 2 scope: loading only. Every function here returns the data exactly as it
is stored in the CSV files - no rows are dropped and no values are changed.
Cleaning, encoding and scaling happen in preprocess.py (Phase 3).

Later phases add `load_partitions(cfg)` here (the contract with Person B):
one training set per client plus one global test set.

Config fields used (configs/data/<name>.yaml):
    name, raw_dir, files.{train,test,features}, encoding, features_encoding,
    label_column, attack_cat_column
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd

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
