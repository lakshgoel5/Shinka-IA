"""(1) train signals == seeded noise of SkyDiscover generate_test_signals (seeds 42..46);
   (2) score under the ORIGINAL SkyDiscover aggregation (average metrics first)."""
import numpy as np
from sp_common import *
from sp_exp import identity, initial_prog, gauss_ref, filtfilt_ref
from sp_exp2 import play, lf
tr = data.load("train")
for i, (L, sig) in enumerate([(500, .2), (600, .3), (700, .4), (800, .5)]):
    np.random.seed(42 + i); nz = np.random.normal(0, sig, L)
    print("train signal", i, "noise == seed", 42 + i, "normal(0,%.1f):" % sig, bool(np.allclose(tr[i]["noisy"] - tr[i]["clean"], nz)))
def orig_agg(fn, split="train"):
    sigs = data.load(split); P = [score_parts(fn(s["noisy"].copy()), s["noisy"], s["clean"]) for s in sigs]
    J = np.mean([p["J"] for p in P]); S = np.mean([p["S"] for p in P]); c = np.mean([p["corr"] for p in P]); nr = np.mean([p["nr"] for p in P])
    return 0.0 if c < 0.1 else 0.4 * J + 0.2 / (1 + S / 20) + 0.2 * max(0, c) + 0.1 * nr + 0.1
for nm, f in [("identity", identity), ("initial program", initial_prog), ("causal butter .1/2", lambda x: lf(x, "butter", .1, 2)),
              ("causal EMA+play(a=.3,d=.5)", lambda x: play(x, .3, .5, 1e-4)), ("noncausal gauss 20", lambda x: gauss_ref(x, 20)),
              ("noncausal filtfilt .04/3", lambda x: filtfilt_ref(x, .04, 3))]:
    print("%-30s original aggregation (train): %.4f" % (nm, orig_agg(f)))
