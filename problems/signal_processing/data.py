"""signal_processing data: noisy time series to filter in real time, with the
clean signal used for scoring. Signal types:
  0 sinusoid + trend, 1 multi-frequency, 2 chirp, 3 step changes, 4 random walk + trend

  data/train.npz   5 signals, one per type
  data/val.npz     20 signals, 4 per type

  from data import load
  for s in load("val"):          # dict: noisy, clean (np.ndarray), type (int)
      ...

python data.py [train|val] prints a summary.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"
TYPES = ["sinusoid+trend", "multi-frequency", "chirp", "steps", "random walk"]


def load(split: str = "train"):
    z = np.load(DATA / f"{split}.npz")
    return [{"noisy": z[f"noisy_{i}"], "clean": z[f"clean_{i}"], "type": int(z[f"type_{i}"])}
            for i in range(int(z["n"]))]


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "train"
    sig = load(split)
    print(f"{split}: {len(sig)} signals")
    for s in sig[:5]:
        print(f"  type {s['type']} ({TYPES[s['type']]}): length {len(s['noisy'])}")
