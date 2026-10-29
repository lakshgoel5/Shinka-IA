# REFERENCE ONLY (experiment driver) -- see ../README.txt
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import sys, json, time
import numpy as np, heilbronn_ref as m
seed=int(sys.argv[1]); n=int(sys.argv[2]); mode=sys.argv[3]; out=sys.argv[4]
rng=np.random.default_rng(seed)
vals=[]; t0=time.perf_counter(); bestp=None; bestf=-1
for i in range(n):
    p0 = m.sym_points(rng) if mode in ("sym","symred") else m.random_points(rng)
    try:
        q = m.solve_nlp_symred(p0) if mode=="symred" else m.solve_nlp(p0)
        p=m.finish(q)
        f=m.min_area(p) if m.in_triangle(p) else 0.0
    except Exception:
        f=0.0; p=p0
    vals.append(f)
    if f>bestf: bestf=f; bestp=p.tolist()
json.dump({"seed":seed,"mode":mode,"vals":vals,"time":time.perf_counter()-t0,"best":bestp}, open(out,"w"))
print(seed,mode,n,max(vals),time.perf_counter()-t0)
