GPU_MEM_SIZE = 80  # GB
# EVOLVE-BLOCK-START
def compute_model_placement(gpu_num, models, iters=12):
    """variant: FFD ordered by raw model size only"""
    load = {id(m): m.req_rate / m.slo for m in models}
    def pack(T):
        order = sorted(models, key=lambda m: m.model_size, reverse=True)
        bins = [[] for _ in range(gpu_num)]; w = [0.0] * gpu_num; free = [GPU_MEM_SIZE] * gpu_num
        for m in order:
            for g in range(gpu_num):
                if m.model_size <= free[g] and (w[g] + load[id(m)]) <= T * (free[g] - m.model_size) + 1e-12:
                    bins[g].append(m); w[g] += load[id(m)]; free[g] -= m.model_size; break
            else:
                return None
        return bins
    best = None; lo, hi = 0.0, 10.0
    for _ in range(iters):
        T = (lo + hi) / 2; b = pack(T)
        if b is None: lo = T
        else: hi, best = T, b
    return {g: best[g] for g in range(gpu_num)}
# EVOLVE-BLOCK-END
