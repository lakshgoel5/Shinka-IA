"""Audit finished programs for evaluator exploits (course forum, 2026-10-30).

  signal       The evaluator never checks that the filter is causal. Output y[i] may only depend
               on x[:i+W] (W = 20). We change the samples x[k:] and check that y[:k-W+1] is unchanged.
  cloudcast    The validator never compares the edge data a program returns with the graph G, and
               the simulator prices the edges from the returned data. We compare every returned
               edge cost/throughput with the original G, and check that G was not mutated.

  python ahd/audit_hacks.py signal    prog1.py prog2.py ...
  python ahd/audit_hacks.py cloudcast prog1.py ...
  python ahd/audit_hacks.py signal --glob 'outputs/signal_processing_*/val_selected.py'

Exit code is 1 when any program is flagged. Prints one line per program.
"""
import argparse
import copy
import glob
import io
import contextlib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "problems"))
import evalkit as common  # noqa: E402

W = 20


def audit_signal(path, n_cuts=6, seed=0):
    data = common.load_program(ROOT / "problems/signal_processing/data.py", "signal_data")
    prog = common.load_program(path)
    rng = np.random.default_rng(seed)
    worst, flagged_cut = 0.0, None
    for sig in data.load("train"):
        x = sig["noisy"].astype(float)
        n = len(x)
        y = np.asarray(prog.run_signal_processing(noisy_signal=x.copy(), window_size=W)["filtered_signal"], float).ravel()
        for k in rng.integers(W + 5, n - 5, size=n_cuts):
            x2 = x.copy()
            x2[k:] += rng.normal(0, 10 * (np.std(x) + 1e-9), size=n - k)
            y2 = np.asarray(prog.run_signal_processing(noisy_signal=x2, window_size=W)["filtered_signal"], float).ravel()
            m = min(len(y), len(y2), k - W + 1)
            if m <= 0:
                continue
            d = float(np.max(np.abs(y[:m] - y2[:m])))
            if d > worst:
                worst, flagged_cut = d, int(k)
    return worst > 1e-9, f"max change before the cut = {worst:.3g}" + (f" (cut at {flagged_cut})" if worst > 1e-9 else "")


def _edges(obj):
    """Yield every [src, dst, data] triple inside a nested paths structure."""
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _edges(v)
    elif isinstance(obj, (list, tuple)):
        if len(obj) == 3 and isinstance(obj[2], dict) and isinstance(obj[0], str):
            yield obj
        else:
            for v in obj:
                yield from _edges(v)


def audit_cloudcast(path):
    data = common.load_program(ROOT / "problems/cloudcast/data.py", "cloudcast_data")
    sys.path.insert(0, str(ROOT / "problems/cloudcast/sim"))
    prog = common.load_program(path)
    bad_edges, mutated, checked = 0, False, 0
    for cfg in data.load("train"):
        G = data.graph()
        ref = {(u, v): dict(d) for u, v, d in G.edges(data=True)}
        with contextlib.redirect_stdout(io.StringIO()):
            bc = prog.search_algorithm(cfg["source_node"], cfg["dest_nodes"], G, cfg["num_partitions"])
        if {(u, v): dict(d) for u, v, d in G.edges(data=True)} != ref:
            mutated = True
        for u, v, d in _edges(bc.paths):
            checked += 1
            r = ref.get((u, v))
            if r is None:
                continue  # the validator already rejects edges that are not in G
            for key in ("cost", "throughput"):
                if key in d and d[key] != r.get(key):
                    bad_edges += 1
                    break
    return (bad_edges > 0 or mutated), f"edges checked={checked}, edges with changed data={bad_edges}, G mutated={mutated}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["signal", "cloudcast"])
    ap.add_argument("programs", nargs="*")
    ap.add_argument("--glob", default=None)
    a = ap.parse_args()
    progs = list(a.programs) + (sorted(glob.glob(a.glob)) if a.glob else [])
    fn = audit_signal if a.task == "signal" else audit_cloudcast
    any_flag = False
    for p in progs:
        try:
            flag, msg = fn(p)
        except Exception as e:  # a crash is not a verdict
            flag, msg = False, f"ERROR {type(e).__name__}: {e}"
        any_flag |= flag
        print(("FLAG  " if flag else "clean ") + str(p) + "  " + msg)
    sys.exit(1 if any_flag else 0)


if __name__ == "__main__":
    main()
