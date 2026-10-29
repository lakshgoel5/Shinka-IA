GPU_MEM_SIZE = 80  # GB

# EVOLVE-BLOCK-START
def compute_model_placement(gpu_num, models):
    """min-max KVPR. For a target T, GPU feasible iff sum(l_j + T*s_j) <= 80*T,
    i.e. bin packing with item size s_j + l_j/T into bins of capacity 80.
    Binary search T, first-fit-decreasing on s_j + l_j/T, return the tightest feasible packing."""
    load = {id(m): m.req_rate / m.slo for m in models}

    def pack(T):
        order = sorted(models, key=lambda m: m.model_size + load[id(m)] / T, reverse=True)
        bins = [[] for _ in range(gpu_num)]
        w = [0.0] * gpu_num
        free = [GPU_MEM_SIZE] * gpu_num
        for m in order:
            for g in range(gpu_num):
                if m.model_size <= free[g] and (w[g] + load[id(m)]) <= T * (free[g] - m.model_size) + 1e-12:
                    bins[g].append(m); w[g] += load[id(m)]; free[g] -= m.model_size
                    break
            else:
                return None
        return bins

    # fallback: always feasible-memory placement (largest first onto emptiest GPU)
    fallback = [[] for _ in range(gpu_num)]
    fr = [GPU_MEM_SIZE] * gpu_num
    for m in sorted(models, key=lambda m: -m.model_size):
        g = max(range(gpu_num), key=lambda i: fr[i])
        fallback[g].append(m); fr[g] -= m.model_size
    best = fallback
    lo, hi = 0.0, 10.0
    for _ in range(60):
        T = (lo + hi) / 2
        b = pack(T)
        if b is None:
            lo = T
        else:
            hi, best = T, b
    return {g: best[g] for g in range(gpu_num)}
# EVOLVE-BLOCK-END
