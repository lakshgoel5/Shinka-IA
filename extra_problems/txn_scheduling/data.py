"""txn_scheduling data: the three fixed workloads of the ADRS / SkyDiscover
Transaction Scheduling benchmark (workloads.py, copied unchanged).

Each instance is one workload: 100 transactions, each a sequence of r-/w- ops
on keys. There is no held-out set in the original benchmark, so train and val
are the same three workloads.

  from data import load
  for name, workload_json in load("val"):
      ...

python data.py [train|val] prints a summary.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from workloads import WORKLOAD_1, WORKLOAD_2, WORKLOAD_3  # noqa: E402

WORKLOADS = [("workload_1", WORKLOAD_1), ("workload_2", WORKLOAD_2), ("workload_3", WORKLOAD_3)]


def load(split: str = "train"):
    """List of (name, workload JSON string). Same for every split."""
    if split not in ("train", "val"):
        raise ValueError(f"unknown split {split!r}")
    return list(WORKLOADS)


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "train"
    for name, w in load(split):
        txns = json.loads(w)
        print(f"{split} {name}: {len(txns)} txns, "
              f"{sum(len(t.split()) for t in txns.values())} ops")
