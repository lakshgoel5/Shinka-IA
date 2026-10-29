GPU_MEM_SIZE = 80  # GB
# EVOLVE-BLOCK-START
def compute_model_placement(gpu_num, models):
    """My reconstruction of the ADRS/OpenEvolve best prism program (from a tool-generated paraphrase):
    greedy with one-step lookahead on global worst KVPR + first-improvement move/swap local search."""
    def kvpr(l, f): return l / f if f > 0 else float("inf")
    def worst(loads, frees): return max(kvpr(l, f) for l, f in zip(loads, frees))
    def lo(m): return m.req_rate / m.slo
    ordered = sorted(models, key=lambda m: (lo(m), m.model_size), reverse=True)
    placement = {g: [] for g in range(gpu_num)}
    free = [GPU_MEM_SIZE] * gpu_num; load = [0.0] * gpu_num
    for m in ordered:
        best_g, best_val, best_free = None, float("inf"), -1.0
        for g in range(gpu_num):
            if m.model_size > free[g]: continue
            tl, tf = load.copy(), free.copy(); tl[g] += lo(m); tf[g] -= m.model_size
            val = worst(tl, tf)
            if val < best_val - 1e-9 or (abs(val - best_val) <= 1e-9 and tf[g] > best_free):
                best_g, best_val, best_free = g, val, tf[g]
        if best_g is None: raise ValueError("does not fit")
        placement[best_g].append(m); load[best_g] += lo(m); free[best_g] -= m.model_size
    improved = True
    while improved:
        improved = False; cur = worst(load, free)
        for s in sorted(range(gpu_num), key=lambda g: kvpr(load[g], free[g]), reverse=True):
            for m in list(placement[s]):
                for t in range(gpu_num):
                    if t == s or m.model_size > free[t]: continue
                    nl, nf = load.copy(), free.copy()
                    nl[s] -= lo(m); nf[s] += m.model_size; nl[t] += lo(m); nf[t] -= m.model_size
                    if worst(nl, nf) < cur - 1e-12:
                        placement[s].remove(m); placement[t].append(m); load, free = nl, nf; improved = True; break
                if improved: break
            if improved: break
        if improved: continue
        for g1 in range(gpu_num):
            for g2 in range(g1 + 1, gpu_num):
                for m1 in placement[g1]:
                    for m2 in placement[g2]:
                        f1 = free[g1] + m1.model_size - m2.model_size; f2 = free[g2] + m2.model_size - m1.model_size
                        if f1 < 0 or f2 < 0: continue
                        nl, nf = load.copy(), free.copy()
                        nl[g1] += lo(m2) - lo(m1); nl[g2] += lo(m1) - lo(m2); nf[g1], nf[g2] = f1, f2
                        if worst(nl, nf) < cur - 1e-12:
                            placement[g1].remove(m1); placement[g2].remove(m2); placement[g1].append(m2); placement[g2].append(m1)
                            load, free = nl, nf; improved = True; break
                    if improved: break
                if improved: break
            if improved: break
    return placement
# EVOLVE-BLOCK-END
