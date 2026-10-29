# REFERENCE ONLY (experiment driver) -- see ../README.txt
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import sys, json, time
import numpy as np, circle_packing_ref as m
seed=int(sys.argv[1]); n=int(sys.argv[2]); mode=sys.argv[3]; out=sys.argv[4]
rng=np.random.default_rng(seed)
vals=[]; t0=time.perf_counter(); fails=0
for i in range(n):
    v0 = m.sym_start(rng) if mode=="sym" else m.rows_start(rng) if mode=="rows" else m.random_start(rng)
    try:
        from scipy.optimize import minimize
        res = minimize(lambda v:-np.sum(v[2*m.N:3*m.N]),v0,jac=lambda v:m._GRAD,method="SLSQP",bounds=m._BOUNDS,
              constraints=[{"type":"ineq","fun":m._cons,"jac":m._cons_jac}],options={"maxiter":200,"ftol":1e-12})
        if res.status!=0: fails+=1
        f=m.check(m.finish(res.x))
    except Exception:
        f=0.0
    vals.append(f)
json.dump({"seed":seed,"mode":mode,"vals":vals,"fails":fails,"time":time.perf_counter()-t0}, open(out,"w"))
print(seed,mode,n,max(vals),fails,time.perf_counter()-t0)
