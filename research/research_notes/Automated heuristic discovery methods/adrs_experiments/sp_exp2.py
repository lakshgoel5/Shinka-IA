import numpy as np, itertools, time
from scipy import signal as ss
from sp_common import *
from sp_exp import *

def lf(x, kind, fc, order):
    if kind == "butter": b, a = ss.butter(order, fc)
    elif kind == "bessel": b, a = ss.bessel(order, fc)
    elif kind == "cheby1": b, a = ss.cheby1(order, 1, fc)
    zi = ss.lfilter_zi(b, a) * x[0]; z, _ = ss.lfilter(b, a, x, zi=zi); return tail(z)
def play(x, a, delta, eps=0.0):
    """EMA prefilter (a) then play/backlash operator of half-width delta; eps adds a tiny persistent drift so diffs are never exactly 0"""
    e = np.empty_like(x); e[0] = x[0]
    for t in range(1, len(x)): e[t] = e[t - 1] + a * (x[t] - e[t - 1])
    y = np.empty_like(x); y[0] = e[0]; d = 1
    for t in range(1, len(x)):
        lo, hi = e[t] - delta, e[t] + delta
        yn = min(max(y[t - 1], lo), hi)
        if yn > y[t - 1]: d = 1
        elif yn < y[t - 1]: d = -1
        y[t] = yn + eps * d
    return tail(y)
t0 = time.time()
# broad lfilter grid, select on train
res = []
for kind in ["butter", "bessel", "cheby1"]:
    for order in [1, 2, 3, 4, 6]:
        for fc in [0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.15, 0.2, 0.3]:
            f = lambda x, kind=kind, fc=fc, order=order: lf(x, kind, fc, order)
            try: tr = score_fn(f, "train")[0]
            except Exception: continue
            res.append((tr, kind, fc, order))
res.sort(reverse=True)
print("causal lfilter grid: top-6 by train, with val")
for tr, kind, fc, order in res[:6]:
    f = lambda x: lf(x, kind, fc, order); s, parts, per, types = score_fn(f, "val")
    print("   %-7s fc=%.2f order=%d  train %.4f val %.4f  (S=%.0f R=%.0f corr=%.3f)" % (kind, fc, order, tr, s, parts["S"], parts["R"], parts["corr"]))
res2 = []
for a in [0.1, 0.2, 0.3, 0.5]:
    for delta in [0.0, 0.1, 0.2, 0.3, 0.5, 0.8]:
        for eps in [0.0, 1e-4]:
            f = lambda x, a=a, delta=delta, eps=eps: play(x, a, delta, eps)
            res2.append((score_fn(f, "train")[0], a, delta, eps))
res2.sort(reverse=True)
print("EMA + play-operator (hysteresis) grid: top-6 by train, with val")
for tr, a, delta, eps in res2[:6]:
    f = lambda x: play(x, a, delta, eps); s, parts, per, types = score_fn(f, "val")
    print("   a=%.1f delta=%.2f eps=%g train %.4f val %.4f  (S=%.0f R=%.0f corr=%.3f nr=%.3f)" % (a, delta, eps, tr, s, parts["S"], parts["R"], parts["corr"], parts["nr"]))
print("elapsed %.0fs" % (time.time() - t0))
