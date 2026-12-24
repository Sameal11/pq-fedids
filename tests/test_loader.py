"""Tests for pq_fedids.data.loader (Phase 2). They use tiny CSV files in a
temporary folder, so they never touch data/raw/."""

from pathlib import Path

import pandas as pd
import pytest

from pq_fedids.data.loader import (
    PROJECT_ROOT,
    load_feature_descriptions,
    load_raw_dataset,
    load_raw_unsw_nb15,
    resolve_path,
)

HEADER = "id,proto,service,sbytes,attack_cat,label\n"
ROWS = "1,tcp,-,258,Normal,0\n2,udp,dns,496,Generic,1\n"


def _write(path: Path, text: str, encoding: str = "utf-8-sig") -> None:
    """utf-8-sig writes a BOM, exactly like the official UNSW-NB15 files."""
    path.write_text(text, encoding=encoding)


def _cfg(raw_dir: Path) -> dict:
    return {
        "name": "unsw_nb15",
        "raw_dir": str(raw_dir),
        "files": {"train": "train.csv", "test": "test.csv", "features": "features.csv"},
        "encoding": "utf-8-sig",
        "features_encoding": "cp1252",
        "label_column": "label",
        "attack_cat_column": "attack_cat",
    }


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    _write(tmp_path / "train.csv", HEADER + ROWS)
    _write(tmp_path / "test.csv", HEADER + ROWS)
    return tmp_path


def test_bom_is_stripped_and_data_unchanged(raw_dir):
    splits = load_raw_unsw_nb15(_cfg(raw_dir))
    assert set(splits) == {"train", "test"}
    df = splits["train"]
    assert list(df.columns)[0] == "id"            # not "﻿id"
    assert df.shape == (2, 6)
    assert df.loc[0, "service"] == "-"            # "-" is a value, not missing
    assert df.isna().sum().sum() == 0


def test_missing_file_raises_clear_error(raw_dir):
    (raw_dir / "test.csv").unlink()
    with pytest.raises(FileNotFoundError, match="test.csv"):
        load_raw_unsw_nb15(_cfg(raw_dir))


def test_missing_label_column_raises(raw_dir):
    _write(raw_dir / "train.csv", "id,proto,attack_cat\n1,tcp,Normal\n")
    with pytest.raises(ValueError, match="label"):
        load_raw_unsw_nb15(_cfg(raw_dir))


def test_train_test_column_mismatch_raises(raw_dir):
    _write(raw_dir / "test.csv", HEADER.replace("sbytes", "dbytes") + ROWS)
    with pytest.raises(ValueError, match="columns differ"):
        load_raw_unsw_nb15(_cfg(raw_dir))


def test_empty_file_raises(raw_dir):
    _write(raw_dir / "train.csv", "")
    with pytest.raises(ValueError, match="empty"):
        load_raw_unsw_nb15(_cfg(raw_dir))


def test_feature_descriptions_cp1252_and_stripped_header(raw_dir):
    text = "No.,Name,Type ,Description\n1,srcip,nominal,server’s address\n"
    _write(raw_dir / "features.csv", text, encoding="cp1252")
    desc = load_feature_descriptions(_cfg(raw_dir))
    assert list(desc.columns) == ["No.", "Name", "Type", "Description"]
    assert desc.loc[0, "Description"] == "server’s address"


def test_dispatcher_and_unknown_dataset(raw_dir):
    assert isinstance(load_raw_dataset(_cfg(raw_dir))["test"], pd.DataFrame)
    with pytest.raises(ValueError, match="No raw loader"):
        load_raw_dataset({**_cfg(raw_dir), "name": "not_a_dataset"})


def test_resolve_path():
    assert resolve_path("data/raw") == PROJECT_ROOT / "data/raw"
    absolute = PROJECT_ROOT / "x"
    assert resolve_path(absolute) == absolute
