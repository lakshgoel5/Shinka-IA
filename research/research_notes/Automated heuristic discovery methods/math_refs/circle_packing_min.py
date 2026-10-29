"""REFERENCE ONLY -- NOT FOR LEADERBOARD SUBMISSION.  Minimal (~55 line) version of the circle-packing recipe:
SLSQP on (x, y, r, w) with numerical Jacobians, LP re-solve of the radii for strict feasibility, multi-start
from mirror-symmetric layouts, then symmetric-free jitter hopping around the best.  Fixed seed + time guard."""
import os
import time

import numpy as np
from scipy.optimize import linprog, minimize

TIME_GUARD = float(os.environ.get("MIN_GUARD", 60))  # seconds; keep well below the 360 s evaluation limit
SEED = int(os.environ.get("MIN_SEED", 0))
N = 21
I, J = np.triu_indices(N, 1)


def circle_packing21() -> np.ndarray:
    t0 = time.perf_counter(); rng = np.random.default_rng(SEED)

    def cons(v):  # all >= 0:  inside the w x (2-w) rectangle and pairwise non-overlap (squared form)
        x, y, r, w = v[:N], v[N:2 * N], v[2 * N:3 * N], v[3 * N]
        return np.concatenate([x - r, w - x - r, y - r, 2 - w - y - r,
                               (x[I] - x[J]) ** 2 + (y[I] - y[J]) ** 2 - (r[I] + r[J]) ** 2])

    def local(v0):
        b = [(0, 2)] * (2 * N) + [(0, 1)] * N + [(0.3, 1.0)]
        v = minimize(lambda v: -v[2 * N:3 * N].sum(), v0, method="SLSQP", bounds=b, options={"maxiter": 200},
                     constraints=[{"type": "ineq", "fun": cons}]).x
        return finish(v)

    def finish(v):  # exact LP for the radii given the centres, then make it strictly valid
        x, y, w = v[:N], v[N:2 * N], v[3 * N]
        d = np.hypot(x[I] - x[J], y[I] - y[J]); A = np.zeros((len(I), N)); A[range(len(I)), I] = 1; A[range(len(I)), J] = 1
        ub = np.maximum(0, np.minimum.reduce([x, w - x, y, 2 - w - y]))
        res = linprog(-np.ones(N), A_ub=A, b_ub=d, bounds=np.c_[np.zeros(N), ub], method="highs")
        r = np.maximum((res.x if res.status == 0 else np.zeros(N)) - 1e-9, 0)
        x, y = x - (x - r).min(), y - (y - r).min()
        s = min(1.0, 2.0 / ((x + r).max() + (y + r).max()))  # bounding rectangle must have w + h <= 2
        return np.c_[x, y, r] * s

    def sym_start():  # mirror about y = h/2: 3 circles on the axis + 9 mirrored pairs
        w = rng.uniform(0.8, 1.0); h = 2 - w
        xp, yp = rng.uniform(0, w, 9), rng.uniform(0, h / 2, 9)
        x = np.concatenate([rng.uniform(0, w, 3), xp, xp]); y = np.concatenate([np.full(3, h / 2), yp, h - yp])
        return np.concatenate([x, y, np.full(N, 0.03), [w]])

    best, best_f = None, -1.0
    while time.perf_counter() - t0 < 0.5 * TIME_GUARD:  # phase 1: symmetric multi-start
        c = local(sym_start()); f = c[:, 2].sum()
        if f > best_f: best, best_f = c, f
    while time.perf_counter() - t0 < TIME_GUARD:  # phase 2: jitter hopping around the best
        v0 = np.concatenate([best[:, 0] + rng.normal(0, 0.02, N), best[:, 1] + rng.normal(0, 0.02, N), best[:, 2] * 0.8,
                             [np.clip((best[:, 0] + best[:, 2]).max() - (best[:, 0] - best[:, 2]).min(), 0.3, 1.0)]])
        c = local(v0); f = c[:, 2].sum()
        if f > best_f + 1e-12: best, best_f = c, f
    return best


if __name__ == "__main__":
    c = circle_packing21()
    print("sum radii", c[:, 2].sum(), "score", c[:, 2].sum() / 2.3658321334167627)
