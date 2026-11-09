"""cloudcast evaluator (simulator and validation from SkyDiscover's cloudcast benchmark, Apache-2.0).

The program must define search_algorithm(src, dsts, G, num_partitions) returning a
BroadCastTopology (defined in the initial program) with a path for every
partition to every destination. The simulator computes the transfer cost:
egress cost of every partition on every edge + VM cost over the transfer time.

Per-configuration score = 1 / (1 + cost) (higher is better); timeout (60 s),
crash or invalid topology -> 0. Score = mean over configurations.
Needs the data: bash problems/cloudcast/download_data.sh

  python problems/cloudcast/evaluator.py <program.py> --split val
SkyDiscover calls evaluate(program_path), which scores the training split.
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE / "sim"))
import evalkit as common  # noqa: E402

data = common.load_program(HERE / "data.py", "cloudcast_data")
from simulator import BCSimulator  # noqa: E402
from validate import validate_broadcast_topology  # noqa: E402

TIME_LIMIT, GRACE = 60.0, 30.0


def _one(program, cfg):
    # The simulator prints progress text; keep it out of the evaluator's output.
    with contextlib.redirect_stdout(io.StringIO()):
        return _run(program, cfg)


def _run(program, cfg):
    os.chdir(tempfile.mkdtemp())  # the simulator writes paths/ and evals/ to cwd
    prog = common.load_program(program)
    G = data.graph()
    src, dsts, k = cfg["source_node"], cfg["dest_nodes"], cfg["num_partitions"]
    t0 = time.perf_counter()
    bc = prog.search_algorithm(src, dsts, G, k)
    dt = time.perf_counter() - t0
    bc.set_num_partitions(k)
    ok, err = validate_broadcast_topology(bc, src, dsts, k, G)
    if not ok:
        raise ValueError(err)
    name = cfg.get("_name", "cfg")
    Path(f"paths/{name}").mkdir(parents=True, exist_ok=True)
    Path(f"evals/{name}").mkdir(parents=True, exist_ok=True)
    out = f"paths/{name}/search_algorithm.json"
    with open(out, "w") as f:
        json.dump({"algo": "search_algorithm", "source_node": bc.src, "terminal_nodes": bc.dsts,
                   "num_partitions": bc.num_partitions, "generated_path": bc.paths}, f)
    _, cost = BCSimulator(2, f"evals/{name}").evaluate_path(
        out, {k_: v for k_, v in cfg.items() if not k_.startswith("_")})
    # Compute overlay sharing & hop diagnostics
    edge_parts: dict[tuple[str, str], set[str]] = {}
    total_hops = 0
    n_paths = 0
    for dst in dsts:
        for p_id, edges in (bc.paths.get(dst) or {}).items():
            if edges:
                n_paths += 1
                total_hops += len(edges)
                for e in edges:
                    edge_parts.setdefault((e[0], e[1]), set()).add(str(p_id))
    unique_edges = len(edge_parts)
    avg_hops = total_hops / max(1, n_paths)
    shared_edges = sum(1 for parts in edge_parts.values() if len(parts) < total_hops / max(1, unique_edges))
    diag = f"cost=${float(cost):.2f}, avg_hops={avg_hops:.2f}, unique_edges={unique_edges}, runtime={dt:.2f}s"
    return {"score": 1.0 / (1.0 + float(cost)), "program_time": dt, "diag": diag}


def evaluate(program_path, split="train"):
    program_path = str(Path(program_path).resolve())
    cfgs = data.load(split)
    res = common.run_instances(_one, [(program_path, c) for c in cfgs], TIME_LIMIT, GRACE, common.PARALLEL)
    metrics, feedback = common.summarize(res, [c.get("_name", str(i)) for i, c in enumerate(cfgs)])
    return common.to_result(metrics, feedback)


if __name__ == "__main__":
    common.cli(evaluate)