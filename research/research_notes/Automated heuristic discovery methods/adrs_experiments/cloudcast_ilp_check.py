import numpy as np, time, scipy.sparse as sp
from scipy.optimize import milp, LinearConstraint, Bounds
from cloudcast_exp import *
def ilp(cfg):
    src, dsts = cfg["source_node"], cfg["dest_nodes"]
    nodes = list(G.nodes); idx = {n: i for i, n in enumerate(nodes)}
    E = [(a, b, d["cost"]) for a, b, d in G.edges(data=True) if b != src]
    m, n, K = len(E), len(nodes), len(dsts)
    nv = m + K * m   # x_e then f_{k,e}
    c = np.zeros(nv); c[:m] = [e[2] for e in E]
    rows, cols, vals, lb, ub = [], [], [], [], []
    r = 0
    for k, d in enumerate(dsts):
        for v in nodes:
            rhs = 1 if v == src else (-1 if v == d else 0)
            for ei, (a, b, _) in enumerate(E):
                if a == v: rows.append(r); cols.append(m + k * m + ei); vals.append(1)
                if b == v: rows.append(r); cols.append(m + k * m + ei); vals.append(-1)
            lb.append(rhs); ub.append(rhs); r += 1
    for k in range(K):
        for ei in range(m):
            rows += [r, r]; cols += [m + k * m + ei, ei]; vals += [1, -1]; lb.append(-np.inf); ub.append(0); r += 1
    A = sp.csr_matrix((vals, (rows, cols)), shape=(r, nv))
    integ = np.zeros(nv); integ[:m] = 1
    t0 = time.time()
    res = milp(c, constraints=LinearConstraint(A, lb, ub), integrality=integ, bounds=Bounds(0, 1), options={"time_limit": 120})
    return res.fun * cfg["data_vol"], res.status, time.time() - t0
for cfg in data.load("train")[:5]:
    ex, _ = steiner_arb(cfg)
    v, st, dt = ilp(cfg)
    print("%-12s DP exact %.2f   ILP %.2f (status %d, %.0fs)" % (cfg["_name"], ex * cfg["data_vol"], v, st, dt), flush=True)
