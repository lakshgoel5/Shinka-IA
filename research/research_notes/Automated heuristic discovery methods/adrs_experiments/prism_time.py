import time, numpy as np
from prism_exp import *
for sp in ["train","val"]:
    ts=[]
    for G,s,l in load(sp):
        t=time.time(); exact_opt(G,s,l); ts.append(time.time()-t)
    ts=np.array(ts); print(sp,"exact B&B per-instance sec: mean %.2f median %.2f p95 %.2f max %.2f"%(ts.mean(),np.median(ts),np.percentile(ts,95),ts.max()),flush=True)
