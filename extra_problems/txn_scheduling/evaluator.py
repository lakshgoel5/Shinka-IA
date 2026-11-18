"""txn_scheduling evaluator (ADRS / SkyDiscover Transaction Scheduling).

Order the transactions of a workload so the schedule's makespan is small. The
program must define get_best_schedule(workload, num_seqs) -> (makespan, schedule),
where schedule is a list ordering every transaction id 0..num_txns-1 exactly once.
It is called as get_best_schedule(Workload(<json>), 10), exactly as the seed's
get_random_costs() calls it, once per workload.

The task files (initial_program.py, txn_simulator.py, workloads.py) are copied
unchanged from the benchmark. This wrapper differs from the original evaluator in:
  - the makespan is recomputed here with a fresh copy of the simulator, on a
    fresh Workload; the original used the number the program returned;
  - the schedule must be a permutation of all transactions; the original only
    checked that 0..len(schedule)-1 appear, so a one-element schedule passed;
  - each workload is one instance (own process, TIME_LIMIT s), and `random` /
    numpy are seeded with the instance index before the call, so a score is
    reproducible.

Per-instance score = 1 - makespan / SPAN_REF (higher is better), SPAN_REF = 1600,
the serial length of the largest workload; timeout, crash or invalid schedule -> 0.
Score = mean over the 3 workloads = 1 - total makespan / 4800, so it ranks
programs exactly like the original benchmark's single number,
1e6 / (1 + sum of the 3 makespans), which is reported as `original_score` for
comparison with published results. (Per-workload 1e6 / (1 + makespan) would let
the two easy workloads, makespan ~50, outweigh the hard one, ~250.)

  python problems/txn_scheduling/evaluator.py <program.py>
SkyDiscover / Shinka call evaluate(program_path), which scores the training split.
"""
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))  # programs do `from txn_simulator import Workload`
import evalkit as common  # noqa: E402

data = common.load_program(HERE / "data.py", "txn_data")

TIME_LIMIT, GRACE = 60.0, 5.0
NUM_SEQS = 10  # as in the seed's get_random_costs()
SPAN_REF = 1600.0  # serial length (sum of txn lengths) of the largest workload


def _fresh_workload(workload_json):
    """Simulator loaded under a private name after the program ran, so a
    program that patches txn_simulator cannot change how it is scored."""
    sim = common.load_program(HERE / "txn_simulator.py", f"_txn_sim_eval_{time.monotonic_ns()}")
    return sim.Workload(workload_json)


def _one(program, index, workload_json):
    random.seed(index)
    try:
        import numpy as np
        np.random.seed(index)
    except ImportError:
        pass
    prog = common.load_program(program)
    workload = _fresh_workload(workload_json)
    t0 = time.perf_counter()
    out = prog.get_best_schedule(workload, NUM_SEQS)
    dt = time.perf_counter() - t0
    if not isinstance(out, (tuple, list)) or len(out) != 2:
        raise ValueError("get_best_schedule must return (makespan, schedule)")
    schedule = [int(t) for t in out[1]]
    ref = _fresh_workload(workload_json)
    if sorted(schedule) != list(range(ref.num_txns)):
        raise ValueError(f"schedule is not a permutation of 0..{ref.num_txns - 1} "
                         f"(len {len(schedule)}, distinct {len(set(schedule))})")
    makespan = ref.get_opt_seq_cost(schedule)
    return {"score": max(0.0, 1.0 - makespan / SPAN_REF), "program_time": dt,
            "makespan": makespan}


def evaluate(program_path, split="train"):
    wl = data.load(split)
    res = common.run_instances(_one, [(program_path, i, w) for i, (_, w) in enumerate(wl)],
                               TIME_LIMIT, GRACE, common.PARALLEL)
    spans = [round((1.0 - r["score"]) * SPAN_REF) for r in res if r["status"] == "ok"]
    extra = {}
    if len(spans) == len(res):
        extra = {"total_makespan": float(sum(spans)),
                 "original_score": 1e6 / (1 + sum(spans))}
    metrics, feedback = common.summarize(res, [n for n, _ in wl], **extra)
    detail = [f"  {n} makespan={round((1.0 - r['score']) * SPAN_REF)} runtime={r['program_time']:.2f}s"
              for (n, _), r in zip(wl, res) if r["status"] == "ok"]
    if detail:
        feedback += "\nBreakdown:\n" + "\n".join(detail)
    feedback += "\nScore per workload = 1 - makespan / 1600; lower makespan is better."
    return common.to_result(metrics, feedback)


if __name__ == "__main__":
    common.cli(evaluate)
