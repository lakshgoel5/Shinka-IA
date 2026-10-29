import numpy as np
from scipy.ndimage import gaussian_filter1d
from sp_common import *
from sp_exp import tail
def play_nc(x, sig, delta, eps=1e-4):
    e = gaussian_filter1d(x, sig, mode="nearest"); y = np.empty_like(e); y[0] = e[0]; d = 1
    for t in range(1, len(e)):
        yn = min(max(y[t-1], e[t]-delta), e[t]+delta); d = 1 if yn > y[t-1] else (-1 if yn < y[t-1] else d); y[t] = yn + eps*d
    return tail(y)
rows = []
for sig in [3, 6, 10, 15, 20, 30]:
    for delta in [0.0, 0.05, 0.1, 0.2]:
        rows.append((score_fn(lambda x: play_nc(x, sig, delta), "train")[0], sig, delta))
rows.sort(reverse=True)
for tr, sig, delta in rows[:4]:
    print("non-causal gaussian(sigma=%d)+play(delta=%.2f): train %.4f val %.4f" % (sig, delta, tr, score_fn(lambda x: play_nc(x, sig, delta), "val")[0]))
print("(oracle y=clean[19:] gives train 0.784 / val 0.780)")
