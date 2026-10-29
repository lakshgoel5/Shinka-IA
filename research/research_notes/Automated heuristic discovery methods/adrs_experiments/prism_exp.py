"""Quick CPU experiments for the prism task (does NOT modify starter_kit).
score per instance = 1/maxKVPR ; KVPR(gpu) = sum(r/slo) / (80 - sum(size)).
Run: python prism_exp.py
"""
import json, sys, time, itertools, random
import numpy as np
ROOT = "/Users/vijaybalajinarasimmabharathi/Desktop/7th-sem/spl. topics in ml/project/starter_kit/col8385_project/problems/prism/data/"
M = 80.0

def load(split):
    raw = json.load(open(ROOT + f"{split}.json"))
    out = []
    for inst in raw:
        s = np.array([m["model_size"] for m in inst["models"]], float)
        l = np.array([m["req_rate"] / m["slo"] for m in inst["models"]], float)
        out.append((inst["gpu_num"], s, l))
    return out

def kvpr_of(assign, G, s, l):
    """assign: array of gpu ids per model."""
    worst = 0.0
    for g in range(G):
        idx = np.where(assign == g)[0]
        free = M - s[idx].sum()
        if free <= 0 or s[idx].sum() > M:
            return 1e6
        worst = max(worst, l[idx].sum() / free)
    return worst

# ---- 1. initial greedy (Algorithm 1 without tau): sort by load desc, put on GPU with min current ratio
def greedy_initial(G, s, l):
    order = np.argsort(-l, kind="stable")
    free = np.full(G, M); load = np.zeros(G); asg = np.zeros(len(s), int)
    for j in order:
        best, br = None, 1e18
        for g in range(G):
            if s[j] <= free[g] and free[g] > 0:
                r = load[g] / free[g]
                if r < br: br, best = r, g
        asg[j] = best; free[best] -= s[j]; load[best] += l[j]
    return asg

# ---- 2. "naive" binary search on T with FFD by raw size (the failed attempt), capacity check load<=T*free
def ffd_T_feasible(G, s, l, T, key):
    order = sorted(range(len(s)), key=key, reverse=True)
    free = np.full(G, M); load = np.zeros(G); asg = -np.ones(len(s), int)
    for j in order:
        placed = False
        for g in range(G):
            if s[j] <= free[g] - 1e-12 and (load[g] + l[j]) <= T * (free[g] - s[j]) + 1e-12:
                asg[j] = g; free[g] -= s[j]; load[g] += l[j]; placed = True; break
        if not placed: return None
    return asg

def bs_ffd(G, s, l, mode="size", iters=60):
    lo, hi = 0.0, 1e3
    best = None
    for _ in range(iters):
        T = (lo + hi) / 2
        if mode == "size": key = lambda j: s[j]
        elif mode == "weight": key = lambda j: s[j] + l[j] / T    # T-dependent bin-packing size
        elif mode == "load": key = lambda j: l[j]
        a = ffd_T_feasible(G, s, l, T, key)
        if a is None: lo = T
        else: hi = T; best = a
    return best

# ---- 3. exact optimum: binary search + DFS bin packing with item size s + l/T, capacity 80
def exact_feasible(G, s, l, T, node_limit=2_000_000):
    w = s + l / T
    if w.sum() > G * M + 1e-9: return None
    order = np.argsort(-w)
    ws = w[order]
    rem = np.full(G, M)
    asg = -np.ones(len(s), int)
    cnt = [0]
    suffix = np.cumsum(ws[::-1])[::-1]
    def dfs(i):
        cnt[0] += 1
        if cnt[0] > node_limit: raise TimeoutError
        if i == len(ws): return True
        seen = set()
        for g in range(G):
            r = round(rem[g], 9)
            if r in seen: continue          # symmetry: identical remaining capacity
            if ws[i] <= rem[g] + 1e-9:
                seen.add(r)
                rem[g] -= ws[i]; asg[order[i]] = g
                if dfs(i + 1): return True
                rem[g] += ws[i]
        return False
    ok = dfs(0)
    return asg.copy() if ok else None

def exact_opt(G, s, l, tol=1e-9):
    a0 = greedy_initial(G, s, l); hi = kvpr_of(a0, G, s, l); lo = 0.0
    best = a0
    # lower bound: total load / total free
    lo = l.sum() / (G * M - s.sum()) * 0.99
    while hi - lo > tol:
        T = (lo + hi) / 2
        try:
            a = exact_feasible(G, s, l, T)
        except TimeoutError:
            return None, None
        if a is None: lo = T
        else: hi = T; best = a
    return kvpr_of(best, G, s, l), best

# ---- 4. local search: from a given assignment, try moves & swaps that reduce the max (lexicographic on sorted ratios)
def local_search(G, s, l, asg, max_rounds=200):
    asg = asg.copy()
    def ratios(a):
        r = np.zeros(G)
        for g in range(G):
            idx = a == g
            fr = M - s[idx].sum()
            r[g] = l[idx].sum() / fr if fr > 0 else 1e6
        return r
    cur = ratios(asg)
    for _ in range(max_rounds):
        improved = False
        gmax = int(np.argmax(cur))
        cand = None; candkey = tuple(sorted(cur, reverse=True))
        idx_max = np.where(asg == gmax)[0]
        for j in idx_max:
            for g in range(G):
                if g == gmax: continue
                # move j -> g
                a2 = asg.copy(); a2[j] = g
                if s[a2 == g].sum() <= M:
                    r2 = ratios(a2); k = tuple(sorted(r2, reverse=True))
                    if k < candkey: cand, candkey = a2, k
                # swap j with k in g
                for k2 in np.where(asg == g)[0]:
                    a2 = asg.copy(); a2[j] = g; a2[k2] = gmax
                    if s[a2 == g].sum() <= M and s[a2 == gmax].sum() <= M:
                        r2 = ratios(a2); k = tuple(sorted(r2, reverse=True))
                        if k < candkey: cand, candkey = a2, k
        if cand is None: break
        asg = cand; cur = ratios(asg); improved = True
    return asg

def evaluate(name, fn, data):
    sc = []; t0 = time.time()
    for G, s, l in data:
        a = fn(G, s, l)
        k = kvpr_of(a, G, s, l) if a is not None else 1e6
        sc.append(1.0 / k)
    print(f"{name:55s} mean score {np.mean(sc):8.3f}   (n={len(sc)}, {time.time()-t0:.1f}s)")
    return np.array(sc)

if __name__ == "__main__":
    for split in ["train", "val"]:
        data = load(split)
        print(f"==== {split}: {len(data)} instances")
        r = {}
        r["initial"] = evaluate("initial greedy (Alg1 w/o tau)", greedy_initial, data)
        r["bs_ffd_size"] = evaluate("bin-search T + FFD by raw size (failed attempt)", lambda G,s,l: bs_ffd(G,s,l,"size"), data)
        r["bs_ffd_load"] = evaluate("bin-search T + FFD by load r/slo", lambda G,s,l: bs_ffd(G,s,l,"load"), data)
        r["bs_ffd_weight"] = evaluate("bin-search T + FFD by s + l/T", lambda G,s,l: bs_ffd(G,s,l,"weight"), data)
        r["init+ls"] = evaluate("initial greedy + move/swap local search", lambda G,s,l: local_search(G,s,l,greedy_initial(G,s,l)), data)
        r["bsw+ls"] = evaluate("bs FFD(s+l/T) + local search", lambda G,s,l: local_search(G,s,l,bs_ffd(G,s,l,"weight")), data)
        # exact
        sc = []; none = 0; t0 = time.time()
        for G, s, l in data:
            k, a = exact_opt(G, s, l)
            if k is None: none += 1; sc.append(np.nan)
            else: sc.append(1.0 / k)
        sc = np.array(sc)
        print(f"{'EXACT optimum (bin-packing B&B)':55s} mean score {np.nanmean(sc):8.3f}   (n={np.sum(~np.isnan(sc))}, unsolved={none}, {time.time()-t0:.1f}s)")
        r["exact"] = sc
        np.save(f"prism_{split}_scores.npy", r, allow_pickle=True)
