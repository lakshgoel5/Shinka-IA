"""REFERENCE ONLY -- NOT FOR LEADERBOARD SUBMISSION.

Hand-written baseline for the COL8385 `circle_packing_rect` task (21 circles in a
rectangle with width + height = 2, maximise sum of radii).  The leaderboard needs a
heuristic that was machine-generated inside the evolutionary run, so this file is only
for understanding what a good recipe looks like and how robust validity is obtained.

Recipe (all pieces are standard):
  1. variables v = [x(21), y(21), r(21), w]; height h = 2 - w; w in [0.3, 1.0] (WLOG by symmetry)
  2. SLSQP: max sum r  s.t.  x-r>=0, w-x-r>=0, y-r>=0, h-y-r>=0, |ci-cj|^2-(ri+rj)^2>=0
     with analytic Jacobians (294 constraints, 64 variables -> ~0.05-0.3 s per run)
  3. multi-start: random starts and/or "row" (hexagonal-ish) starts and/or MIRROR-SYMMETRIC starts
     (3 circles on the axis + 9 mirrored pairs is the best-known layout), keep best
  4. basin hopping: perturb the best centres (symmetrically in `symhop`), re-run SLSQP, keep if better
  5. robust finish: LP for the radii given the centres (exact, feasible by construction),
     shrink radii by 1e-9, translate so bbox starts at 0, rescale if bbox w+h > 2.

Environment variables (for experiments only):
  CP_BUDGET  wall-clock seconds for the whole search (default 60)
  CP_SEED    RNG seed (default 0)
  CP_MODE    random | rows | sym | symhop | mixed | hop   (default symhop)
"""
import os
import time

import numpy as np
from scipy.optimize import linprog, minimize

N = 21
PERIM_HALF = 2.0
I, J = np.triu_indices(N, 1)
P = len(I)
AR = np.arange(N)

BUDGET = float(os.environ.get("CP_BUDGET", 60))
SEED = int(os.environ.get("CP_SEED", 0))
MODE = os.environ.get("CP_MODE", "symhop")
STALL = int(os.environ.get("CP_STALL", 150))                  # symhop: non-improving hops before restarting the chain
RESTART_STARTS = int(os.environ.get("CP_RESTART_STARTS", 60)) # symhop: multi-starts used to seed a restarted chain
MULTI_FRAC = float(os.environ.get("CP_MULTI_FRAC", 0.15))  # share of the budget spent on multi-start before hopping
TRACE = []  # (elapsed_s, n_slsqp_runs, best_sum_radii)


# ----------------------------------------------------------------------------- SLSQP
def _cons(v):
    x, y, r, w = v[:N], v[N:2 * N], v[2 * N:3 * N], v[3 * N]
    h = PERIM_HALF - w
    dx, dy, s = x[I] - x[J], y[I] - y[J], r[I] + r[J]
    return np.concatenate([x - r, w - x - r, y - r, h - y - r, dx * dx + dy * dy - s * s])


def _cons_jac(v):
    x, y, r = v[:N], v[N:2 * N], v[2 * N:3 * N]
    dx, dy, s = x[I] - x[J], y[I] - y[J], r[I] + r[J]
    Jm = np.zeros((4 * N + P, 3 * N + 1))
    Jm[AR, AR] = 1; Jm[AR, 2 * N + AR] = -1
    Jm[N + AR, AR] = -1; Jm[N + AR, 2 * N + AR] = -1; Jm[N + AR, 3 * N] = 1
    Jm[2 * N + AR, N + AR] = 1; Jm[2 * N + AR, 2 * N + AR] = -1
    Jm[3 * N + AR, N + AR] = -1; Jm[3 * N + AR, 2 * N + AR] = -1; Jm[3 * N + AR, 3 * N] = -1
    k = 4 * N + np.arange(P)
    Jm[k, I] = 2 * dx; Jm[k, J] = -2 * dx
    Jm[k, N + I] = 2 * dy; Jm[k, N + J] = -2 * dy
    Jm[k, 2 * N + I] = -2 * s; Jm[k, 2 * N + J] = -2 * s
    return Jm


_GRAD = np.concatenate([np.zeros(2 * N), -np.ones(N), [0.0]])
_BOUNDS = [(0, 2)] * (2 * N) + [(0, 1)] * N + [(0.3, 1.0)]


def slsqp(v0, maxiter=200):
    res = minimize(lambda v: -np.sum(v[2 * N:3 * N]), v0, jac=lambda v: _GRAD, method="SLSQP",
                   bounds=_BOUNDS, constraints=[{"type": "ineq", "fun": _cons, "jac": _cons_jac}],
                   options={"maxiter": maxiter, "ftol": 1e-12})
    return res.x


# ----------------------------------------------------------------------------- LP + finishing
def lp_radii(x, y, w):
    """Exact max sum(r) for fixed centres and fixed w (LP).  Always feasible (r=0)."""
    h = PERIM_HALF - w
    d = np.hypot(x[I] - x[J], y[I] - y[J])
    A = np.zeros((P, N)); A[np.arange(P), I] = 1; A[np.arange(P), J] = 1
    ub = np.maximum(0.0, np.minimum.reduce([x, w - x, y, h - y]))
    res = linprog(-np.ones(N), A_ub=A, b_ub=d, bounds=np.c_[np.zeros(N), ub], method="highs")
    return res.x if res.status == 0 else np.zeros(N)


def finish(v):
    """Turn an (almost) feasible SLSQP vector into a strictly valid (21,3) array."""
    x, y, w = v[:N].copy(), v[N:2 * N].copy(), float(v[3 * N])
    r = lp_radii(x, y, w)
    r = np.maximum(r - 1e-9, 0.0)
    # bounding box of the circles themselves is what the evaluator measures
    x -= np.min(x - r); y -= np.min(y - r)
    bw, bh = np.max(x + r), np.max(y + r)
    if bw + bh > PERIM_HALF:  # scale everything down: overlaps stay satisfied
        s = PERIM_HALF / (bw + bh)
        x, y, r = x * s, y * s, r * s
    return np.c_[x, y, r].astype(np.float64)


def check(c, tol=1e-6):
    """Same rules as the course evaluator; returns sum of radii or raises."""
    c = np.asarray(c, dtype=float)
    assert c.shape == (N, 3) and not np.isnan(c).any() and (c[:, 2] >= 0).all()
    d = np.hypot(c[I, 0] - c[J, 0], c[I, 1] - c[J, 1])
    assert (d >= c[I, 2] + c[J, 2] - tol).all(), "overlap"
    r = c[:, 2]
    w = np.max(c[:, 0] + r) - np.min(c[:, 0] - r)
    h = np.max(c[:, 1] + r) - np.min(c[:, 1] - r)
    assert w + h <= PERIM_HALF + tol, "perimeter"
    return float(r.sum())


# ----------------------------------------------------------------------------- initialisations
def random_start(rng):
    w = rng.uniform(0.7, 1.0)
    h = PERIM_HALF - w
    x = rng.uniform(0, w, N); y = rng.uniform(0, h, N)
    return np.concatenate([x, y, np.full(N, 0.03), [w]])


def rows_start(rng):
    """Hex-ish rows: random row counts summing to 21, jittered."""
    while True:
        k = rng.integers(4, 7)  # number of rows
        cnt = rng.integers(3, 7, size=k)
        if cnt.sum() == N:
            break
    w = rng.uniform(0.7, 1.0)
    h = PERIM_HALF - w
    if rng.random() < 0.5:
        w, h = h, w
    xs, ys = [], []
    for ri, c in enumerate(cnt):
        off = (ri % 2) * 0.5 / c
        xs += [(i + 0.5 + off * rng.uniform(0.5, 1.5)) / c * w for i in range(c)]
        ys += [(ri + 0.5) / k * h] * c
    x = np.clip(np.array(xs) + rng.normal(0, 0.01, N), 0.01, w - 0.01)
    y = np.clip(np.array(ys) + rng.normal(0, 0.01, N), 0.01, h - 0.01)
    if w > 1.0:  # keep w<=1 convention
        x, y, w = y, x, h
    return np.concatenate([x, y, np.full(N, 0.03), [min(w, 1.0)]])


def sym_start(rng):
    """Mirror-symmetric start (mirror line = horizontal midline y = h/2): k circles (k odd: 1,3,5) on the
    axis and (21-k)/2 mirrored pairs.  SLSQP started from a symmetric point stays (numerically) in the
    symmetric subspace, which shrinks the search space a lot.  The best known packing has k=3."""
    w = rng.uniform(0.8, 1.0)
    h = PERIM_HALF - w
    k = int(rng.choice([1, 3, 3, 3, 5]))
    npair = (N - k) // 2
    xa = rng.uniform(0, w, k)
    xp = rng.uniform(0, w, npair)
    yp = rng.uniform(0, h / 2, npair)
    x = np.concatenate([xa, xp, xp]); y = np.concatenate([np.full(k, h / 2), yp, h - yp])
    return np.concatenate([x, y, np.full(N, 0.03), [w]])


def sym_perturb(v, rng, sig):
    """Perturb a mirror-symmetric packing symmetrically (mirror line y = h/2).  Returns None if v is not symmetric."""
    x, y, r, w = v[:N].copy(), v[N:2 * N].copy(), v[2 * N:3 * N].copy(), float(v[3 * N])
    h = PERIM_HALF - w
    cost = np.abs(x[:, None] - x[None, :]) + np.abs((h - y)[:, None] - y[None, :]) + np.abs(r[:, None] - r[None, :])
    part = cost.argmin(1)
    if cost[AR, part].max() > 1e-4 or not np.all(part[part] == AR):
        return None
    dx, dy = rng.normal(0, sig, N), rng.normal(0, sig, N)
    for i in range(N):
        j = part[i]
        if j == i:
            dy[i] = 0.0
        elif i < j:
            dx[j], dy[j] = dx[i], -dy[i]
    if rng.random() < 0.3:  # relocate one pair / axis circle to a random spot
        i = int(rng.integers(N)); j = part[i]
        nx, ny = rng.uniform(0, w), rng.uniform(0, h / 2)
        x[i] = nx; y[i] = h / 2 if j == i else ny
        if j != i:
            x[j], y[j] = nx, h - ny
        dx[i] = dy[i] = dx[j] = dy[j] = 0.0
    out = v.copy()
    out[:N] = np.clip(x + dx, 0, 2); out[N:2 * N] = np.clip(y + dy, 0, 2); out[2 * N:3 * N] = r * 0.8
    return out


def objective_of(v):
    return float(np.sum(finish(v)[:, 2]))


def solve(budget=BUDGET, seed=SEED, mode=MODE, log=False):
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    best_v, best_f, runs = None, -1.0, 0
    # phase 1: multi-start (in 'hop' mode only MULTI_FRAC of the budget; the rest is basin hopping)
    t_multi = budget if mode in ("random", "rows", "mixed", "sym") else MULTI_FRAC * budget
    while time.perf_counter() - t0 < t_multi:
        use_rows = mode == "rows" or (mode in ("mixed", "hop") and rng.random() < 0.5)
        v0 = sym_start(rng) if mode in ("sym", "symhop") else rows_start(rng) if use_rows else random_start(rng)
        try:
            v = slsqp(v0)
            c = finish(v)
            f = check(c)
        except Exception:
            runs += 1
            continue
        runs += 1
        if f > best_f:
            best_f, best_v = f, v
        TRACE.append((time.perf_counter() - t0, runs, best_f))
    # phase 2: basin hopping around the best
    if mode == "symhop" and best_v is not None:
        cur_v, cur_f, stall = best_v.copy(), best_f, 0
        while time.perf_counter() - t0 < budget:
            if stall >= STALL:  # restart the chain from the best of a few fresh symmetric starts
                cand, cf = None, -1.0
                for _ in range(RESTART_STARTS):
                    runs += 1
                    try:
                        vv = slsqp(sym_start(rng)); ff = check(finish(vv))
                    except Exception:
                        continue
                    if ff > cf:
                        cand, cf = vv, ff
                if cand is not None:
                    cur_v, cur_f = cand, cf
                    if cf > best_f + 1e-12:
                        best_f, best_v = cf, cand
                stall = 0
                continue
            v0 = sym_perturb(cur_v, rng, rng.choice([0.01, 0.03, 0.06]))
            if v0 is None:
                stall = STALL; continue
            runs += 1
            try:
                vv = slsqp(v0); ff = check(finish(vv))
            except Exception:
                stall += 1; continue
            if ff > cur_f + 1e-12:
                cur_v, cur_f, stall = vv, ff, 0
            else:
                stall += 1
            if ff > best_f + 1e-12:
                best_f, best_v = ff, vv
            TRACE.append((time.perf_counter() - t0, runs, best_f))
    if mode == "hop" and best_v is not None:
        sig = 0.03
        while time.perf_counter() - t0 < budget:
            v0 = best_v.copy()
            v0[:2 * N] += rng.normal(0, sig, 2 * N)
            v0[:N] = np.clip(v0[:N], 0.0, 2.0); v0[N:2 * N] = np.clip(v0[N:2 * N], 0.0, 2.0)
            v0[2 * N:3 * N] *= 0.8
            if rng.random() < 0.3:  # relocate the smallest circle into a random spot
                k = int(np.argmin(v0[2 * N:3 * N]))
                v0[k] = rng.uniform(0, v0[3 * N]); v0[N + k] = rng.uniform(0, 2 - v0[3 * N])
            try:
                v = slsqp(v0)
                f = check(finish(v))
            except Exception:
                runs += 1
                continue
            runs += 1
            if f > best_f + 1e-12:
                best_f, best_v = f, v
            TRACE.append((time.perf_counter() - t0, runs, best_f))
    if log:
        print(f"[cp] runs={runs} best={best_f:.10f} elapsed={time.perf_counter() - t0:.1f}s")
    return finish(best_v)


def circle_packing21() -> np.ndarray:
    return solve()


if __name__ == "__main__":
    out = circle_packing21()
    print("sum radii", check(out), "score", check(out) / 2.3658321334167627)
