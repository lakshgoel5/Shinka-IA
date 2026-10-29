import numpy as np
from sp_common import *
from sp_exp import *
from sp_exp2 import play
def play_adapt(x, a, c, eps=1e-4, causal_sigma=True):
    """delta = c * sigma_hat; sigma_hat from running MAD of first differences of the past (causal)."""
    d = np.abs(np.diff(x, prepend=x[0]))
    e = np.empty_like(x); e[0] = x[0]
    for t in range(1, len(x)): e[t] = e[t - 1] + a * (x[t] - e[t - 1])
    y = np.empty_like(x); y[0] = e[0]; dirn = 1
    for t in range(1, len(x)):
        seg = d[max(1, t - 49):t + 1]; sig = 1.4826 * np.median(seg) / np.sqrt(2) if len(seg) > 5 else 0.3
        delta = c * sig
        yn = min(max(y[t - 1], e[t] - delta), e[t] + delta)
        dirn = 1 if yn > y[t - 1] else (-1 if yn < y[t - 1] else dirn)
        y[t] = yn + eps * dirn
    return tail(y)
rows = []
for a in [0.1, 0.2, 0.3, 0.5]:
    for c in [0.5, 1.0, 1.5, 2.0, 3.0]:
        rows.append((score_fn(lambda x: play_adapt(x, a, c), "train")[0], a, c))
rows.sort(reverse=True)
print("EMA + play operator with noise-adaptive delta=c*sigma_hat; top-5 by train")
for tr, a, c in rows[:5]:
    s, parts, per, types = score_fn(lambda x: play_adapt(x, a, c), "val"); per = np.array(per); types = np.array(types)
    print("  a=%.1f c=%.1f train %.4f val %.4f  by type %s" % (a, c, tr, s, np.round([per[types == t].mean() for t in range(5)], 3)))
# with last sample := noisy last
tr, a, c = rows[0]
f = lambda x: np.concatenate([play_adapt(x, a, c)[:-1], x[-1:]])
print("  + last output sample := raw last noisy sample: train %.4f val %.4f" % (score_fn(f, "train")[0], score_fn(f, "val")[0]))
