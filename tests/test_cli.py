"""Tests for the command line."""

import pandas as pd
import pytest
from helpers import make_data

from xgb_feature_significance.cli import main


@pytest.fixture
def data_file(tmp_path):
    """Write a small CSV with a text column, an ID column and one missing target."""
    X, y = make_data(n=300)
    X["city"] = ["Houston", "Dallas", "Austin"] * 100
    X["id"] = range(300)
    X["target"] = pd.Series(y, dtype="Int64")
    X.loc[0, "target"] = pd.NA
    path = tmp_path / "train.csv"
    X.to_csv(path, index=False)
    return path


def run(path, *options):
    return main(["--data", str(path), "--target", "target", "--permutations", "3", *options])


def test_writes_one_row_per_feature(data_file, tmp_path, capsys):
    out = tmp_path / "new_folder" / "pvalues.csv"
    assert run(data_file, "--drop", "id", "--preset", "real_data", "--out", str(out)) == 0
    table = pd.read_csv(out)
    assert sorted(table["feature"]) == ["city", "noise1", "noise2", "x1", "x2", "x3"]
    assert table["selected"].equals(table["p_value"] <= 0.10)
    assert "task=classification" in capsys.readouterr().out


def test_wrong_options_stop_with_a_message(data_file):
    with pytest.raises(SystemExit, match="target column 'missing' not found"):
        main(["--data", str(data_file), "--target", "missing"])
    with pytest.raises(SystemExit, match="xgboost backend only"):
        run(data_file, "--backend", "lightgbm", "--preset", "real_data")
