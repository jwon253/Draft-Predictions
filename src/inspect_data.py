"""
Step 1 sanity check: load a raw Oracle's Elixir CSV and print its shape,
columns, and a couple of sample rows so we can confirm the real schema
before writing the transform that reshapes it into one-row-per-draft-action.

Usage:
    python src/inspect_data.py data/raw/<file>.csv
"""

import sys
from pathlib import Path

import pandas as pd


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: python src/inspect_data.py <path-to-csv>")
        sys.exit(1)

    path = Path(sys.argv[1])
    if not path.exists():
        print(f"File not found: {path}")
        sys.exit(1)

    df = pd.read_csv(path, low_memory=False)

    print(f"Rows: {len(df):,}  Columns: {len(df.columns)}")
    print()
    print("Columns:")
    for col in df.columns:
        print(f"  {col}")
    print()

    if "league" in df.columns:
        print("Leagues present:")
        print(df["league"].value_counts().head(20))
        print()

    lck = df[df["league"] == "LCK"] if "league" in df.columns else df
    print(f"LCK rows: {len(lck):,}")

    if "gameid" in lck.columns and len(lck) > 0:
        sample_gameid = lck["gameid"].iloc[0]
        print(f"\nSample game ({sample_gameid}), all rows:")
        sample = lck[lck["gameid"] == sample_gameid]
        cols_of_interest = [
            c
            for c in [
                "gameid", "side", "position", "playername", "teamname",
                "champion", "ban1", "ban2", "ban3", "ban4", "ban5",
                "patch", "date", "result",
            ]
            if c in sample.columns
        ]
        with pd.option_context("display.max_columns", None, "display.width", 200):
            print(sample[cols_of_interest].to_string(index=False))


if __name__ == "__main__":
    main()
