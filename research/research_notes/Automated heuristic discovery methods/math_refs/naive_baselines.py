"""REFERENCE ONLY -- NOT FOR LEADERBOARD SUBMISSION.

What a typical *first-generation* LLM program does for the two tasks (random search / hill climbing /
simulated annealing for Heilbronn; grid or ring layouts for circles), to show where those land.
Usage:  python naive_baselines.py hb|cp
"""
import sys
import time

import numpy as np

B_HB = 0.036529889880030156
B_CP = 2.3658321334167627
SQ3 = np.sqrt(3.0)
AREA_T = SQ3 / 4
import itertools
TRI = np.array(list(itertools.combinations(range(11), 3)))
TI, TJ, TK = TRI.T


def min_area(p):
    x, y = p[:, 0], p[:, 1]
    a = 0.5 * np.abs((x[TJ] - x[TI]) * (y[TK] - y[TI]) - (x[TK] - x[TI]) * (y[TJ] - y[TI])) / AREA_T
    return a.min()


def rand_pts(rng, n):
    u = rng.random((n, 2)); f = u.sum(1) > 1; u[f] = 1 - u[f]
    return np.c_[u[:, 0] + 0.5 * u[:, 1], SQ3 / 2 * u[:, 1]]


def clip_tri(p):
    y = np.clip(p[:, 1], 0, SQ3 / 2)
    x = np.clip(p[:, 0], y / SQ3, 1 - y / SQ3)
    return np.c_[x, y]


def hb_random_search(rng, secs):
    best, t0, n = 0, time.perf_counter(), 0
    while time.perf_counter() - t0 < secs:
        best = max(best, min_area(rand_pts(rng, 11))); n += 1
    return best, n


def hb_hillclimb(rng, secs, sigma0=0.1):
    t0 = time.perf_counter(); n = 0
    p = rand_pts(rng, 11); f = min_area(p)
    while time.perf_counter() - t0 < secs:
        q = p.copy(); i = rng.integers(11)
        q[i] += rng.normal(0, sigma0 * rng.choice([1, 0.1, 0.01]), 2)
        q = clip_tri(q); g = min_area(q); n += 1
        if g >= f: p, f = q, g
    return f, n


def hb_anneal(rng, secs, T0=0.003, T1=1e-5):
    t0 = time.perf_counter(); n = 0
    p = rand_pts(rng, 11); f = min_area(p); best = f
    while True:
        el = time.perf_counter() - t0
        if el > secs: break
        T = T0 * (T1 / T0) ** (el / secs)
        q = p.copy(); i = rng.integers(11)
        q[i] += rng.normal(0, 0.05 * (1 - el / secs) + 0.002, 2)
        q = clip_tri(q); g = min_area(q); n += 1
        if g >= f or rng.random() < np.exp((g - f) / T): p, f = q, g
        best = max(best, f)
    return best, n


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "hb"
    if which == "hb":
        for secs in (5, 20, 60):
            for name, fn in (("random search", hb_random_search), ("hill climb", hb_hillclimb), ("anneal", hb_anneal)):
                vals = []
                for s in range(3):
                    v, n = fn(np.random.default_rng(s), secs); vals.append(v / B_HB)
                print(f"{name:14s} {secs:3d}s  score median {np.median(vals):.4f}  range {min(vals):.4f}-{max(vals):.4f}  (last run {n} evals)")
