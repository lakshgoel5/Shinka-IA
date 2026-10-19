"""cloudcast data: broadcast one object from a source cloud region to several
destination regions, split into `num_partitions` partitions, over a graph of
regions whose edges carry egress cost ($/GB) and measured throughput.

  sim/profiles/cost.csv, throughput.csv   the graph (download_data.sh)
  data/train/*.json                       the 5 shipped configurations (download_data.sh)
  data/val.json                           20 more source/destination sets on the same graph

  from data import load, graph
  G = graph()                           # networkx.DiGraph; edges have "cost" and "throughput"
  for cfg in load("val"):               # dict: source_node, dest_nodes, num_partitions, ...
      ...

python data.py [train|val] prints a summary.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SIM = HERE / "sim"
TEMPLATES = ["intra_aws", "intra_azure", "intra_gcp", "inter_agz", "inter_gaz2"]


def _sim_path():
    if str(SIM) not in sys.path:
        sys.path.insert(0, str(SIM))  # the simulator files import each other by name


def graph():
    _sim_path()
    if not (SIM / "profiles" / "cost.csv").exists():
        raise FileNotFoundError("run problems/cloudcast/download_data.sh first")
    from utils import make_nx_graph
    return make_nx_graph(num_vms=2)


def load(split: str = "train"):
    if split == "train":
        files = [DATA / "train" / f"{t}.json" for t in TEMPLATES]
        if not all(f.exists() for f in files):
            raise FileNotFoundError("run problems/cloudcast/download_data.sh first")
        return [{**json.loads(f.read_text()), "_name": f.stem} for f in files]
    return json.loads((DATA / f"{split}.json").read_text())


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "train"
    cfgs = load(split)
    print(f"{split}: {len(cfgs)} configurations")
    for c in cfgs[:5]:
        print(f"  {c['_name']}: {c['source_node']} -> {len(c['dest_nodes'])} destinations, "
              f"{c['num_partitions']} partitions")
