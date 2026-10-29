"""REFERENCE ONLY -- NOT FOR LEADERBOARD SUBMISSION.

Hand-written baseline for the COL8385 `heilbronn_triangle` task (11 points in the
equilateral triangle (0,0),(1,0),(1/2,sqrt3/2), maximise the smallest triangle area).
The leaderboard needs a heuristic that was machine-generated inside the evolutionary
run, so this file only documents what a strong recipe looks like.

Recipe (default mode `symhop` finds the AlphaEvolve value in ~5-15 s on one core, see notes):
  1. epigraph / minimax NLP:  max t   s.t.  sgn_k * A_k(p) >= t  for all 165 triples k,
     p inside the triangle (3 linear constraints per point).  sgn_k = orientation of the
     triple at the starting point (this removes the |.| non-smoothness; the optimum for
     a fixed order type is a smooth NLP).  Analytic Jacobians; SLSQP (198 constraints, 23 vars).
  2. multi-start from random points, or from MIRROR-SYMMETRIC points (1 point on the axis x=1/2 + 5 mirror
     pairs) which is what makes the global optimum easy to hit; keep best;
  3. basin hopping: jitter the best configuration (or re-draw a few points), re-solve; in `symhop` the hopping
     happens inside the 12-variable symmetric subspace and restarts after HB_STALL non-improving hops;
  4. robust finish: shrink towards the centroid by 1e-9 so every point is strictly inside.

Areas are normalised by the triangle area (sqrt3/4), exactly as the evaluator does.

Environment variables (for experiments only):
  HB_BUDGET  wall-clock seconds (default 60)    HB_SEED  RNG seed (default 0)
  HB_MODE    random | sym | symred | hop | symhop | mixed (default symhop)
"""
import itertools
import os
import time

import numpy as np
from scipy.optimize import minimize

NP = 11
SQ3 = np.sqrt(3.0)
AREA_T = SQ3 / 4.0
TRI = np.array(list(itertools.combinations(range(NP), 3)))
TI, TJ, TK = TRI[:, 0], TRI[:, 1], TRI[:, 2]
NT = len(TRI)
AR = np.arange(NP)

BUDGET = float(os.environ.get("HB_BUDGET", 60))
SEED = int(os.environ.get("HB_SEED", 0))
MODE = os.environ.get("HB_MODE", "symhop")
STALL = int(os.environ.get("HB_STALL", 400))              # symhop: non-improving hops before restarting the chain
RESTART_STARTS = int(os.environ.get("HB_RESTART_STARTS", 150))  # symhop: multi-starts used to seed a restarted chain
MULTI_FRAC = float(os.environ.get("HB_MULTI_FRAC", 0.1))  # share of the budget spent on random multi-start before hopping
TRACE = []  # (elapsed_s, n_slsqp_runs, best_min_area_normalised)


def signed_areas(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * ((x[TJ] - x[TI]) * (y[TK] - y[TI]) - (x[TK] - x[TI]) * (y[TJ] - y[TI])) / AREA_T


def min_area(p):
    return float(np.min(np.abs(signed_areas(p))))


def in_triangle(p, tol=1e-6):
    x, y = p[:, 0], p[:, 1]
    return bool(np.all(y >= -tol) and np.all(SQ3 * x <= SQ3 - y + tol) and np.all(y <= SQ3 * x + tol))


def random_points(rng, n=NP):
    u = rng.random((n, 2))
    flip = u.sum(1) > 1
    u[flip] = 1 - u[flip]
    return np.c_[u[:, 0] + 0.5 * u[:, 1], (SQ3 / 2) * u[:, 1]]


def sym_points(rng):
    """Mirror symmetry about x=1/2: 1 point on the axis + 5 mirrored pairs (11 = 1 + 2*5)."""
    q = random_points(rng, 5)
    q[:, 0] = np.where(q[:, 0] > 0.5, 1 - q[:, 0], q[:, 0])  # reflect (not clip) into the left half
    q[:, 0] = np.minimum(q[:, 0], 0.5 - 1e-3)               # keep every pair a genuine pair
    pts = np.vstack([q, np.c_[1 - q[:, 0], q[:, 1]], [[0.5, rng.uniform(0.0, SQ3 / 2 * 0.9)]]])
    return pts


def solve_nlp(p0, maxiter=150):
    sg = np.sign(signed_areas(p0))
    sg[sg == 0] = 1.0
    v0 = np.concatenate([p0[:, 0], p0[:, 1], [np.min(np.abs(signed_areas(p0)))]])

    def cons(v):
        x, y, t = v[:NP], v[NP:2 * NP], v[-1]
        a = 0.5 * ((x[TJ] - x[TI]) * (y[TK] - y[TI]) - (x[TK] - x[TI]) * (y[TJ] - y[TI])) / AREA_T
        return np.concatenate([sg * a - t, y, SQ3 * x - y, SQ3 * (1 - x) - y])

    def jac(v):
        x, y = v[:NP], v[NP:2 * NP]
        Jm = np.zeros((NT + 3 * NP, 2 * NP + 1))
        k = np.arange(NT)
        s = sg / (2 * AREA_T)
        Jm[k, TI] = s * (y[TJ] - y[TK]); Jm[k, TJ] = s * (y[TK] - y[TI]); Jm[k, TK] = s * (y[TI] - y[TJ])
        Jm[k, NP + TI] = s * (x[TK] - x[TJ]); Jm[k, NP + TJ] = s * (x[TI] - x[TK]); Jm[k, NP + TK] = s * (x[TJ] - x[TI])
        Jm[:NT, -1] = -1.0
        Jm[NT + AR, NP + AR] = 1.0
        Jm[NT + NP + AR, AR] = SQ3; Jm[NT + NP + AR, NP + AR] = -1.0
        Jm[NT + 2 * NP + AR, AR] = -SQ3; Jm[NT + 2 * NP + AR, NP + AR] = -1.0
        return Jm

    g = np.zeros(2 * NP + 1); g[-1] = -1.0
    res = minimize(lambda v: -v[-1], v0, jac=lambda v: g, method="SLSQP",
                   constraints=[{"type": "ineq", "fun": cons, "jac": jac}],
                   options={"maxiter": maxiter, "ftol": 1e-14})
    return np.c_[res.x[:NP], res.x[NP:2 * NP]]


# Reduced variables u = [x_1..x_5, y_1..y_5, y_axis, t]; full points: (x_k,y_k), (1-x_k,y_k), (1/2,y_axis).
_MX = np.zeros((NP, 5)); _MY = np.zeros((NP, 5)); _MYA = np.zeros(NP)
_MX[np.arange(5), np.arange(5)] = 1; _MX[5 + np.arange(5), np.arange(5)] = -1
_MY[np.arange(5), np.arange(5)] = 1; _MY[5 + np.arange(5), np.arange(5)] = 1; _MYA[10] = 1
_BX = np.zeros(NP); _BX[5:10] = 1.0; _BX[10] = 0.5
_RED = np.zeros((2 * NP + 1, 12)); _OFF = np.zeros(2 * NP + 1)
_RED[:NP, :5] = _MX; _RED[NP:2 * NP, 5:10] = _MY; _RED[NP:2 * NP, 10] = _MYA; _RED[-1, 11] = 1.0
_OFF[:NP] = _BX


def solve_nlp_symred(p0, maxiter=150):
    """Same epigraph NLP, but restricted to mirror-symmetric configurations (12 variables)."""
    sg = np.sign(signed_areas(p0)); sg[sg == 0] = 1.0
    u0 = np.concatenate([p0[:5, 0], p0[:5, 1], [p0[10, 1]], [np.min(np.abs(signed_areas(p0)))]])

    def full(u):
        return _RED @ u + _OFF

    def cons(u):
        v = full(u); x, y, t = v[:NP], v[NP:2 * NP], v[-1]
        a = 0.5 * ((x[TJ] - x[TI]) * (y[TK] - y[TI]) - (x[TK] - x[TI]) * (y[TJ] - y[TI])) / AREA_T
        return np.concatenate([sg * a - t, y, SQ3 * x - y, SQ3 * (1 - x) - y])

    def jac(u):
        v = full(u); x, y = v[:NP], v[NP:2 * NP]
        Jm = np.zeros((NT + 3 * NP, 2 * NP + 1)); k = np.arange(NT); s = sg / (2 * AREA_T)
        Jm[k, TI] = s * (y[TJ] - y[TK]); Jm[k, TJ] = s * (y[TK] - y[TI]); Jm[k, TK] = s * (y[TI] - y[TJ])
        Jm[k, NP + TI] = s * (x[TK] - x[TJ]); Jm[k, NP + TJ] = s * (x[TI] - x[TK]); Jm[k, NP + TK] = s * (x[TJ] - x[TI])
        Jm[:NT, -1] = -1.0
        Jm[NT + AR, NP + AR] = 1.0
        Jm[NT + NP + AR, AR] = SQ3; Jm[NT + NP + AR, NP + AR] = -1.0
        Jm[NT + 2 * NP + AR, AR] = -SQ3; Jm[NT + 2 * NP + AR, NP + AR] = -1.0
        return Jm @ _RED

    g = np.zeros(12); g[-1] = -1.0
    res = minimize(lambda u: -u[-1], u0, jac=lambda u: g, method="SLSQP",
                   constraints=[{"type": "ineq", "fun": cons, "jac": jac}],
                   options={"maxiter": maxiter, "ftol": 1e-14})
    v = full(res.x)
    return np.c_[v[:NP], v[NP:2 * NP]]


def finish(p):
    c = np.array([0.5, SQ3 / 6])
    return c + (p - c) * (1 - 1e-9)


def solve(budget=BUDGET, seed=SEED, mode=MODE, log=False):
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    best_p, best_f, runs = None, -1.0, 0
    t_multi = budget if mode in ("random", "sym", "symred", "mixed") else MULTI_FRAC * budget  # hop / symhop: multi-start then hop

    def attempt(p0, red=False):
        nonlocal best_p, best_f, runs
        runs += 1
        try:
            p = finish(solve_nlp_symred(p0) if red else solve_nlp(p0))
        except Exception:
            return
        if not in_triangle(p):
            return
        f = min_area(p)
        if f > best_f + 1e-13:
            best_f, best_p = f, p
        TRACE.append((time.perf_counter() - t0, runs, best_f))

    while time.perf_counter() - t0 < t_multi:
        use_sym = mode == "sym" or (mode == "mixed" and rng.random() < 0.5)
        if mode in ("symred", "symhop"):
            attempt(sym_points(rng), red=True)
        else:
            attempt(sym_points(rng) if use_sym else random_points(rng))
    if mode == "symhop" and best_p is not None:
        # Basin hopping *inside* the mirror-symmetric subspace (points 0-4 = left half, 5-9 = mirror images,
        # point 10 on the axis).  After STALL consecutive non-improving hops the chain is restarted from the
        # best of a fresh batch of symmetric multi-starts (iterated hopping); the global best is kept.
        cur_p, cur_f, stall = best_p.copy(), best_f, 0
        while time.perf_counter() - t0 < budget:
            if stall >= STALL:
                cand = None; cf = -1.0
                for _ in range(RESTART_STARTS):
                    runs += 1
                    try:
                        q = finish(solve_nlp_symred(sym_points(rng)))
                    except Exception:
                        continue
                    if in_triangle(q) and min_area(q) > cf:
                        cand, cf = q, min_area(q)
                if cand is not None:
                    cur_p, cur_f = cand, cf
                    if cf > best_f + 1e-13:
                        best_f, best_p = cf, cand
                stall = 0
                continue
            p0 = cur_p.copy()
            if rng.random() < 0.6:
                p0[:5] += rng.normal(0, rng.choice([0.01, 0.03, 0.06]), (5, 2)); p0[10, 1] += rng.normal(0, 0.03)
            else:
                k = rng.integers(1, 3)
                q = sym_points(rng)
                idx = rng.choice(5, k, replace=False)
                p0[idx] = q[idx]
                if rng.random() < 0.3:
                    p0[10, 1] = q[10, 1]
            p0[5:10] = np.c_[1 - p0[:5, 0], p0[:5, 1]]; p0[10, 0] = 0.5
            y = np.clip(p0[:, 1], 0, SQ3 / 2)
            x = np.clip(p0[:, 0], y / SQ3, 1 - y / SQ3)
            x[:5] = np.minimum(x[:5], 0.5 - 1e-3); x[5:10] = 1 - x[:5]; x[10] = 0.5
            runs += 1
            try:
                p = finish(solve_nlp_symred(np.c_[x, y]))
            except Exception:
                stall += 1; continue
            if not in_triangle(p):
                stall += 1; continue
            f = min_area(p)
            if f > cur_f + 1e-13:
                cur_p, cur_f, stall = p, f, 0
            else:
                stall += 1
            if f > best_f + 1e-13:
                best_f, best_p = f, p
            TRACE.append((time.perf_counter() - t0, runs, best_f))
    if mode == "hop" and best_p is not None:
        while time.perf_counter() - t0 < budget:
            p0 = best_p.copy()
            u = rng.random()
            if u < 0.5:  # jitter everything
                p0 += rng.normal(0, rng.choice([0.01, 0.03, 0.06]), p0.shape)
            else:  # re-draw 1-3 random points
                k = rng.integers(1, 4)
                idx = rng.choice(NP, k, replace=False)
                p0[idx] = random_points(rng, k)
            # push back inside
            y = np.clip(p0[:, 1], 0, SQ3 / 2)
            x = np.clip(p0[:, 0], y / SQ3, 1 - y / SQ3)
            attempt(np.c_[x, y])
    if log:
        print(f"[hb] runs={runs} best={best_f:.10f} elapsed={time.perf_counter() - t0:.1f}s")
    return best_p


def heilbronn_triangle11() -> np.ndarray:
    return solve()


if __name__ == "__main__":
    out = heilbronn_triangle11()
    print("min area (normalised)", min_area(out), "score", min_area(out) / 0.036529889880030156,
          "inside", in_triangle(out))
