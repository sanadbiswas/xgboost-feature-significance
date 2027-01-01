"""Command line: p-values for every feature of a CSV or Parquet file.

xgb-significance --data train.csv --target churned --out pvalues.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .permutation import REAL_DATA_XGB_PARAMS, target_permutation_test


def _read(path: Path) -> pd.DataFrame:
    """Read a CSV or Parquet file."""
    if path.suffix.lower() in (".parquet", ".pq"):
        return pd.read_parquet(path)
    return pd.read_csv(path)


def build_parser() -> argparse.ArgumentParser:
    """Define the command-line options."""
    p = argparse.ArgumentParser(
        prog="xgb-significance",
        description="Target-permutation p-values for XGBoost / LightGBM feature importance.",
    )
    p.add_argument("--data", required=True, type=Path, help="CSV or Parquet file (training data).")
    p.add_argument("--target", required=True, help="Name of the target column.")
    p.add_argument("--task", default="auto", choices=["auto", "classification", "regression"])
    p.add_argument("--backend", default="xgboost", choices=["xgboost", "lightgbm"])
    p.add_argument("--permutations", type=int, default=200, help="Number of target permutations B.")
    p.add_argument("--alpha", type=float, default=0.10, help="Threshold for the 'selected' column.")
    p.add_argument("--correction", default="none", choices=["none", "plus_one"])
    p.add_argument(
        "--preset",
        default="simulation",
        choices=["simulation", "real_data"],
        help="Significance-model settings from the paper (real_data: XGBoost only).",
    )
    p.add_argument("--drop", nargs="*", default=[], help="Columns to exclude (IDs, leakage).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=None, help="Write the result table to this CSV.")
    return p


def main(argv: list[str] | None = None) -> int:
    """Run the test on a data file and print or save the table of p-values."""
    args = build_parser().parse_args(argv)
    df = _read(args.data)
    if args.target not in df.columns:
        raise SystemExit(f"target column '{args.target}' not found in {args.data}")
    X = df.drop(columns=[args.target, *args.drop])
    # Text columns become pandas categoricals, which both backends accept.
    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]) and not pd.api.types.is_bool_dtype(X[col]):
            X[col] = X[col].astype("category")
    keep = df[args.target].notna()
    params = None
    if args.preset == "real_data":
        if args.backend != "xgboost":
            raise SystemExit("--preset real_data is defined for the xgboost backend only")
        params = dict(REAL_DATA_XGB_PARAMS)

    result = target_permutation_test(
        X[keep],
        df.loc[keep, args.target],
        task=args.task,
        backend=args.backend,
        params=params,
        n_permutations=args.permutations,
        correction=args.correction,
        random_state=args.seed,
        verbose=True,
    )
    table = result.to_frame()
    table["selected"] = table["p_value"] <= args.alpha
    print(
        f"\ntask={result.task}  backend={result.backend}  B={result.n_permutations}  "
        f"selected {int(table['selected'].sum())}/{len(table)} features at alpha={args.alpha}\n"
    )
    print(table.to_string(index=False))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.out, index=False)
        print(f"\nwritten: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
