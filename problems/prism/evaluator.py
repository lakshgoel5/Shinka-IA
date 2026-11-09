"""prism evaluator.

Place LLMs on GPUs (80 GB each) to minimise the worst KV-cache pressure:
  KVPR(gpu) = sum(req_rate / slo) / (80 - sum(model_size))

The program must define compute_model_placement(gpu_num, models) -> {gpu_id: [Model, ...]}
placing every input model exactly once without exceeding GPU memory.

Per-instance score = 1 / max KVPR (higher is better); timeout (10 s), crash or
infeasible placement -> 0. Score = mean over instances.

  python problems/prism/evaluator.py <program.py> --split val
SkyDiscover calls evaluate(program_path), which scores the training split.
"""
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import evalkit as common  # noqa: E402

data = common.load_program(HERE / "data.py", "prism_data")

TIME_LIMIT, GRACE = 10.0, 2.0


def kv_pressure(placement):
    worst = float("-inf")
    for ms in placement.values():
        free = data.GPU_MEM_SIZE - sum(m.model_size for m in ms)
        load = sum(m.req_rate / m.slo for m in ms)
        worst = max(worst, load / free if free > 0 else 1e6)
    return worst


def _one(program, gpu_num, models):
    prog = common.load_program(program)
    t0 = time.perf_counter()
    placement = prog.compute_model_placement(gpu_num=gpu_num, models=models)
    dt = time.perf_counter() - t0
    if not isinstance(placement, dict):
        raise ValueError(f"expected dict, got {type(placement).__name__}")
    placed = []
    for gid, ms in placement.items():
        if not isinstance(ms, list):
            raise ValueError(f"GPU {gid}: value must be a list")
        placed.extend(ms)
    ids = [id(m) for m in placed]
    if len(ids) != len(set(ids)) or set(ids) != {id(m) for m in models}:
        raise ValueError("models missing, duplicated or not the input objects")
    if any(sum(m.model_size for m in ms) > data.GPU_MEM_SIZE for ms in placement.values()):
        raise ValueError("GPU memory constraint violated")
    kvpr = kv_pressure(placement)
    # Identify bottleneck GPU (highest KVPR) and slackest GPU (lowest KVPR)
    gpu_stats = []
    for gid in range(gpu_num):
        ms = placement.get(gid, [])
        used_mem = sum(m.model_size for m in ms)
        free = data.GPU_MEM_SIZE - used_mem
        load = sum(m.req_rate / m.slo for m in ms)
        g_kvpr = (load / free if free > 0 else 1e6) if ms else 0.0
        gpu_stats.append((g_kvpr, gid, len(ms), used_mem, free, load))
    gpu_stats.sort(reverse=True)
    w_kvpr, w_gid, w_cnt, w_used, w_free, w_load = gpu_stats[0]
    s_kvpr, s_gid, s_cnt, s_used, s_free, s_load = gpu_stats[-1]
    diag = (
        f"max_kvpr={w_kvpr:.3f} on gpu{w_gid}({w_cnt}models, {w_used}/80GB, free={w_free}GB, load={w_load:.2f}) "
        f"vs min_kvpr={s_kvpr:.3f} on gpu{s_gid}(free={s_free}GB)"
    )
    return {"score": 1.0 / kvpr if kvpr > 0 else 0.0, "program_time": dt, "diag": diag}


def evaluate(program_path, split="train"):
    instances = data.load(split)
    res = common.run_instances(_one, [(program_path, g, ms) for g, ms in instances],
                               TIME_LIMIT, GRACE, common.PARALLEL)
    metrics, feedback = common.summarize(res, [f"instance {i}" for i in range(len(res))])
    return common.to_result(metrics, feedback)


if __name__ == "__main__":
    common.cli(evaluate)
