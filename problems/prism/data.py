"""prism data: each instance is a cluster of `gpu_num` GPUs (80 GB each) and
2 * gpu_num models to place.

  data/train.json   50 instances
  data/val.json     100 instances

  from data import load
  for gpu_num, models in load("val"):      # models: list[Model]
      ...

python data.py [train|val] prints a summary.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
GPU_MEM_SIZE = 80  # GB


@dataclass
class Model:
    model_name: str
    model_size: int  # GB
    req_rate: int
    slo: int
    cur_gpu_id: int


def load(split: str = "train"):
    """List of (gpu_num, [Model, ...])."""
    raw = json.loads((DATA / f"{split}.json").read_text())
    return [(inst["gpu_num"], [Model(**m) for m in inst["models"]]) for inst in raw]


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "train"
    inst = load(split)
    print(f"{split}: {len(inst)} instances")
    g, ms = inst[0]
    print(f"first: {g} GPUs, {len(ms)} models, e.g. {ms[0]}")
