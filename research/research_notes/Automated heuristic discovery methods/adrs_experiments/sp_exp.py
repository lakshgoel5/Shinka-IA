import itertools, time
import numpy as np
from scipy import signal as ss
from scipy.ndimage import gaussian_filter1d
from sp_common import *

def tail(z): return np.asarray(z)[D:]          # align: y[i] <-> time i+19

def identity(x): return x[D:]
def initial_prog(x):                              # the starter's "enhanced" exp-weighted window mean
    w = np.exp(np.linspace(-2, 0, W)); w /= w.sum()
    return np.array([np.dot(x[i:i + W], w) for i in range(len(x) - W + 1)])
def sma(x, k=W):
    c = np.cumsum(np.insert(x, 0, 0)); z = np.array([(c[t + 1] - c[max(0, t + 1 - k)]) / min(k, t + 1) for t in range(len(x))]); return tail(z)
def ema(x, a):
    z = np.empty_like(x); z[0] = x[0]
    for t in range(1, len(x)): z[t] = z[t - 1] + a * (x[t] - z[t - 1])
    return tail(z)
def holt(x, a, b):
    l, s = x[0], 0.0; z = np.empty_like(x); z[0] = l
    for t in range(1, len(x)):
        lp = l + s; l = lp + a * (x[t] - lp); s = s + b * (l - lp - s) if False else b * (l - (z[t-1] if False else (l - (l - lp)))) if False else s
        # standard Holt:
    return None
def holt2(x, a, b, damp=1.0, ahead=0.0):
    l, s = x[0], 0.0; z = np.empty_like(x); z[0] = l
    for t in range(1, len(x)):
        l_prev = l
        l = a * x[t] + (1 - a) * (l + damp * s)
        s = b * (l - l_prev) + (1 - b) * damp * s
        z[t] = l + ahead * s
    return tail(z)
def kalman_llt(x, q, r=1.0):
    """local linear trend Kalman; q = slope-noise var ratio, state [level, slope]"""
    F = np.array([[1, 1], [0, 1.0]]); H = np.array([[1.0, 0]]); Q = np.array([[q * 0.25, q * 0.5], [q * 0.5, q]]); Rr = r
    s = np.array([x[0], 0.0]); P = np.eye(2) * 10; z = np.empty_like(x)
    for t in range(len(x)):
        s = F @ s; P = F @ P @ F.T + Q
        S = (H @ P @ H.T)[0, 0] + Rr; K = (P @ H.T / S)[:, 0]
        s = s + K * (x[t] - (H @ s)[0]); P = (np.eye(2) - np.outer(K, H[0])) @ P
        z[t] = s[0]
    return tail(z)
def kalman_rw(x, q):                                # local level (random walk) == EMA with adaptive gain
    s, P = x[0], 1.0; z = np.empty_like(x)
    for t in range(len(x)):
        P += q; K = P / (P + 1); s += K * (x[t] - s); P *= (1 - K); z[t] = s
    return tail(z)
def sg_causal(x, w, p, ahead=0):
    z = np.empty_like(x); n = len(x)
    for t in range(n):
        lo = max(0, t - w + 1); seg = x[lo:t + 1]
        if len(seg) <= p: z[t] = x[t] if len(seg) == 1 else seg.mean(); continue
        tt = np.arange(len(seg)) - (len(seg) - 1)
        c = np.polyfit(tt, seg, p); z[t] = np.polyval(c, ahead)
    return tail(z)
def median_causal(x, w):
    z = np.array([np.median(x[max(0, t - w + 1):t + 1]) for t in range(len(x))]); return tail(z)
def butter_causal(x, fc, order=2):
    b, a = ss.butter(order, fc); zi = ss.lfilter_zi(b, a) * x[0]; z, _ = ss.lfilter(b, a, x, zi=zi); return tail(z)
def cascade_ema(x, a, k=2):
    z = x.copy()
    for _ in range(k):
        o = np.empty_like(z); o[0] = z[0]
        for t in range(1, len(z)): o[t] = o[t - 1] + a * (z[t] - o[t - 1])
        z = o
    return tail(z)
def dema(x, a):                                   # 2*EMA - EMA(EMA): lag-reduced
    e1 = np.empty_like(x); e1[0] = x[0]
    for t in range(1, len(x)): e1[t] = e1[t - 1] + a * (x[t] - e1[t - 1])
    e2 = np.empty_like(x); e2[0] = e1[0]
    for t in range(1, len(x)): e2[t] = e2[t - 1] + a * (e1[t] - e2[t - 1])
    return tail(2 * e1 - e2)
# ---- non-causal references (uses future samples; the evaluator cannot detect this)
def filtfilt_ref(x, fc, order=2): return tail(ss.filtfilt(*ss.butter(order, fc), x))
def gauss_ref(x, sig): return tail(gaussian_filter1d(x, sig, mode="nearest"))
def sg_centered_ref(x, w, p): return tail(ss.savgol_filter(x, w, p))

def grid(name, make, params, key=None):
    rows = []
    for pr in params:
        f = (lambda x, pr=pr: make(x, *pr)) if isinstance(pr, tuple) else (lambda x, pr=pr: make(x, pr))
        tr, _, _, _ = score_fn(f, "train")
        rows.append((tr, pr))
    rows.sort(key=lambda r: -r[0]); return rows

def report(name, make, params):
    t0 = time.time(); rows = grid(name, make, params); best = rows[0]
    pr = best[1]; f = (lambda x: make(x, *pr)) if isinstance(pr, tuple) else (lambda x: make(x, pr))
    va, parts, per, types = score_fn(f, "val")
    # val-oracle (headroom of the family on val): evaluate top-8 train params on val, report best
    vals = []
    for tr, p in rows[:8]:
        g = (lambda x, p=p: make(x, *p)) if isinstance(p, tuple) else (lambda x, p=p: make(x, p))
        vals.append(score_fn(g, "val")[0])
    print("%-34s train %.4f  val %.4f  (best-of-top8 val %.4f)  params %s   S=%.0f R=%.0f corr=%.3f nr=%.3f [%.0fs]" % (
        name, best[0], va, max(vals), pr, parts["S"], parts["R"], parts["corr"], parts["nr"], time.time() - t0), flush=True)
    return pr, va

if __name__ == "__main__":
    for nm, f in [("identity (no filter)", identity), ("initial program (exp-weighted window mean)", initial_prog), ("SMA 20 causal", sma)]:
        tr = score_fn(f, "train"); va = score_fn(f, "val")
        print("%-34s train %.4f  val %.4f   S=%.0f R=%.0f Lr=%.3f La=%.3f corr=%.3f nr=%.3f" % (nm, tr[0], va[0], va[1]["S"], va[1]["R"], va[1]["Lr"], va[1]["La"], va[1]["corr"], va[1]["nr"]), flush=True)
    report("EMA(alpha)", ema, [round(a, 3) for a in [0.02, 0.03, 0.04, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5]])
    report("Holt(alpha,beta)", holt2, [(a, b) for a in [0.03, 0.05, 0.08, 0.12, 0.2, 0.3] for b in [0.005, 0.01, 0.03, 0.1, 0.3]])
    report("Holt damped (phi=.9)", lambda x, a, b: holt2(x, a, b, 0.9), [(a, b) for a in [0.03, 0.05, 0.08, 0.12, 0.2, 0.3] for b in [0.005, 0.01, 0.03, 0.1, 0.3]])
    report("Kalman local-level(q)", kalman_rw, [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1])
    report("Kalman LLT(q)", kalman_llt, [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2])
    report("SG causal(w,p)", sg_causal, [(w, p) for w in [8, 12, 16, 20] for p in [1, 2, 3]])
    report("SG causal(w,p) + ahead 3", lambda x, w, p: sg_causal(x, w, p, 3), [(w, p) for w in [12, 16, 20] for p in [1, 2]])
    report("median causal(w)", median_causal, [5, 9, 15, 21, 31, 41])
    report("Butterworth lfilter(fc,order)", butter_causal, [(fc, o) for fc in [0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.2] for o in [1, 2, 3, 4]])
    report("cascaded EMA(a,k)", cascade_ema, [(a, k) for a in [0.03, 0.05, 0.08, 0.12, 0.2] for k in [2, 3, 4]])
    report("DEMA(a)", dema, [0.03, 0.05, 0.08, 0.12, 0.2])
    print("--- NON-CAUSAL references (use future samples; metric cannot detect it) ---")
    report("filtfilt Butterworth(fc,order)", filtfilt_ref, [(fc, o) for fc in [0.02, 0.04, 0.06, 0.1, 0.15, 0.2] for o in [1, 2, 3]])
    report("gaussian smoothing(sigma)", gauss_ref, [2, 3, 5, 8, 12, 20])
    report("SG centered(w,p)", sg_centered_ref, [(w, p) for w in [11, 21, 31, 51, 81] for p in [2, 3, 4]])
