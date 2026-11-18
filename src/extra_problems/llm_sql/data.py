"""llm_sql data: five real tables (ADRS / SkyDiscover LLM-SQL benchmark).

Each instance is one table plus the column groups that must be merged into one
field (col_merge). The program reorders fields inside every row (and the rows
themselves) so that consecutive serialized rows share long prefixes.

Splits (fixed seed, rows keep their original relative order inside a split):
  train   a random half of the rows of each table      (5 instances)
  val     the other half                                (5 instances)
  full    the whole tables, as in the original benchmark (5 instances;
          use this split to compare with published numbers)

  from data import load
  for name, df, col_merge in load("val"):
      ...

Raw tables live in data/raw/<name>.csv.gz (committed, ~10 MB; download_data.sh refetches).
python data.py [train|val|full] prints a summary.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parent / "data" / "raw"
SEED = 0

# Same tables and merge groups as the original evaluator, in the same order.
TABLES = [
    ("movies", [["movieinfo", "movietitle", "rottentomatoeslink"]]),
    ("beer", [["beer/beerId", "beer/name"]]),
    ("BIRD", [["PostId", "Body"]]),
    ("PDMX", [["path", "metadata"],
              ["hasmetadata", "isofficial", "isuserpublisher", "isdraft",
               "hasannotations", "subsetall"]]),
    ("products", [["product_title", "parent_asin"]]),
]


def _split_rows(n: int, split: str) -> np.ndarray:
    if split == "full":
        return np.arange(n)
    perm = np.random.default_rng(SEED).permutation(n)
    half = perm[: n // 2] if split == "train" else perm[n // 2:]
    return np.sort(half)


def load(split: str = "train"):
    """List of (table name, DataFrame, col_merge)."""
    if split not in ("train", "val", "full"):
        raise ValueError(f"unknown split {split!r}")
    out = []
    for name, merge in TABLES:
        path = RAW / f"{name}.csv.gz"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: run problems/llm_sql/download_data.sh")
        df = pd.read_csv(path)
        df = df.iloc[_split_rows(len(df), split)].reset_index(drop=True)
        out.append((name, df, [list(g) for g in merge]))
    return out


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "train"
    for name, df, merge in load(split):
        print(f"{split} {name}: {df.shape[0]} rows x {df.shape[1]} cols, merge={merge}")
