"""Structure of the optimal prism solutions + fraction of instances where bs+FFD(s+l/T) is exactly optimal."""
import numpy as np, collections
from prism_exp import *
for sp in ["train", "val"]:
    d = load(sp); cnt = collections.Counter(); gap = []; mem = []; opt = []; bsw = []
    for G, s, l in d:
        k, a = exact_opt(G, s, l); opt.append(k); bsw.append(kvpr_of(bs_ffd(G, s, l, "weight"), G, s, l))
        for g in range(G): cnt[int((a == g).sum())] += 1
        gap.append(k / max(l.sum() / (G * M - s.sum()), max(l / (M - s)))); mem.append(s.sum() / (G * M))
    opt, bsw = np.array(opt), np.array(bsw)
    print(sp, "models-per-GPU histogram in an optimal solution:", dict(sorted(cnt.items())),
          "| opt/LB mean %.3f | weight-memory fraction mean %.2f | opt KVPR range %.4f..%.4f | bs+FFD exactly optimal on %d/%d" % (
              np.mean(gap), np.mean(mem), opt.min(), opt.max(), int(np.sum(bsw <= opt * (1 + 1e-7))), len(opt)))
