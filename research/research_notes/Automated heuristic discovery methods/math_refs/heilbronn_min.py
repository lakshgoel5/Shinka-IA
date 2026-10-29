"""REFERENCE ONLY -- NOT FOR LEADERBOARD SUBMISSION.  Minimal (~50 line) version of the Heilbronn recipe:
epigraph SLSQP (numerical Jacobians) + mirror-symmetric starts + iterated basin hopping inside the symmetric subspace.
It is the kind of program a small LLM could plausibly write.  Fixed seed, wall-clock guard TIME_GUARD."""
import itertools
import os
import time

import numpy as np
from scipy.optimize import minimize

TIME_GUARD = float(os.environ.get("MIN_GUARD", 60))  # seconds; keep well below the 360 s evaluation limit
SEED = int(os.environ.get("MIN_SEED", 0))


def heilbronn_triangle11() -> np.ndarray:
    t0 = time.perf_counter(); rng = np.random.default_rng(SEED); S3 = np.sqrt(3.0)
    I, J, K = np.array(list(itertools.combinations(range(11), 3))).T

    def areas(v):  # signed triangle areas, normalised by the area of the big triangle
        x, y = v[:11], v[11:22]
        return 0.5 * ((x[J] - x[I]) * (y[K] - y[I]) - (x[K] - x[I]) * (y[J] - y[I])) / (S3 / 4)

    def inside(v):
        return np.concatenate([v[11:22], S3 * v[:11] - v[11:22], S3 * (1 - v[:11]) - v[11:22]])

    def local(v0):  # max t  s.t.  sign_k * area_k >= t  (signs frozen at the start)  and points inside the triangle
        sg = np.where(areas(v0) >= 0, 1.0, -1.0)
        z0 = np.append(v0, np.abs(areas(v0)).min())
        r = minimize(lambda z: -z[22], z0, method="SLSQP", options={"maxiter": 200, "ftol": 1e-14},
                     constraints=[{"type": "ineq", "fun": lambda z: sg * areas(z[:22]) - z[22]},
                                  {"type": "ineq", "fun": lambda z: inside(z[:22])}])
        v = r.x[:22]
        return v, (np.abs(areas(v)).min() if inside(v).min() >= -1e-9 else 0.0)

    def sym(q, ya):  # 5 mirror pairs (left half q) + 1 point on the axis x = 1/2
        return np.concatenate([q[:, 0], 1 - q[:, 0], [0.5], q[:, 1], q[:, 1], [ya]])

    def rand_sym():
        x = rng.uniform(0.02, 0.48, 5); y = rng.uniform(0.02, S3 / 2 - 0.02, 5)
        x = np.clip(x, y / S3 + 0.01, 0.49)  # keep inside the left half of the triangle
        return np.c_[x, y], rng.uniform(0.05, 0.7)

    best_v, best_f = None, -1.0
    while time.perf_counter() - t0 < TIME_GUARD:  # iterated hopping inside the symmetric subspace
        cur_v, cur_f = None, -1.0
        for _ in range(30):  # fresh symmetric multi-start, keep the best as the chain's start
            q, ya = rand_sym(); v, f = local(sym(q, ya))
            if f > cur_f: cur_v, cur_f = v, f
        stall = 0
        while stall < 300 and time.perf_counter() - t0 < TIME_GUARD:  # hop until 300 non-improving moves
            q = np.c_[cur_v[:5], cur_v[11:16]] + rng.normal(0, rng.choice([0.01, 0.03, 0.06]), (5, 2))
            q[:, 1] = np.clip(q[:, 1], 0.01, S3 / 2 - 0.01); q[:, 0] = np.clip(q[:, 0], q[:, 1] / S3 + 0.005, 0.495)
            v, f = local(sym(q, np.clip(cur_v[21] + rng.normal(0, 0.03), 0.01, 0.8)))
            if f > cur_f + 1e-12: cur_v, cur_f, stall = v, f, 0
            else: stall += 1
        if cur_f > best_f: best_v, best_f = cur_v, cur_f
    c = np.array([0.5, S3 / 6]); P = np.c_[best_v[:11], best_v[11:]]
    return c + (P - c) * (1 - 1e-9)  # shrink a hair towards the centroid: strictly inside


if __name__ == "__main__":
    P = heilbronn_triangle11()
    I, J, K = np.array(list(itertools.combinations(range(11), 3))).T
    a = 0.5 * np.abs((P[J, 0] - P[I, 0]) * (P[K, 1] - P[I, 1]) - (P[K, 0] - P[I, 0]) * (P[J, 1] - P[I, 1])) / (np.sqrt(3) / 4)
    print("normalised min area", a.min(), "score", a.min() / 0.036529889880030156)
