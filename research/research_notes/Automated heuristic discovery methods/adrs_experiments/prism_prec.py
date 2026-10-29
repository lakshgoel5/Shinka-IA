import numpy as np
from prism_exp import *
d=load("train")
def bs(G,s,l,mode,hi0,iters):
    lo,hi=0.0,hi0;best=None
    for _ in range(iters):
        T=(lo+hi)/2
        key=(lambda j:s[j]) if mode=="size" else (lambda j:s[j]+l[j]/T)
        a=ffd_T_feasible(G,s,l,T,key)
        if a is None: lo=T
        else: hi=T;best=a
    return best
print("train score vs bracket [0,hi0] and #iterations (FFD by raw size / by s+l/T); None=never feasible -> score 0")
for mode in ["size","weight"]:
    for hi0 in [1,10,1000]:
        row=[]
        for it in [6,10,15,20,30,60]:
            sc=[]
            for G,s,l in d:
                a=bs(G,s,l,mode,hi0,it)
                sc.append(0 if a is None else 1/kvpr_of(a,G,s,l))
            row.append(np.mean(sc))
        print(mode,"hi0=",hi0," iters 6/10/15/20/30/60:"," ".join("%.2f"%x for x in row))
# idea: "load-first" variants: ordering by load only, or placing into GPU with max remaining capacity (worst fit)
def bs_wf(G,s,l,T):
    order=sorted(range(len(s)),key=lambda j:-(s[j]+l[j]/T))
    free=np.full(G,M);load=np.zeros(G);asg=-np.ones(len(s),int)
    for j in order:
        cands=[g for g in range(G) if s[j]<=free[g] and (load[g]+l[j])<=T*(free[g]-s[j])+1e-12]
        if not cands: return None
        g=min(cands,key=lambda g:(load[g]+l[j])/(free[g]-s[j]))   # best ratio after placing
        asg[j]=g;free[g]-=s[j];load[g]+=l[j]
    return asg
sc=[]
for G,s,l in d:
    lo,hi=0.0,10.0;best=None
    for _ in range(60):
        T=(lo+hi)/2;a=bs_wf(G,s,l,T)
        if a is None: lo=T
        else: hi=T;best=a
    sc.append(1/kvpr_of(best,G,s,l))
print("bs + weight-FFD + place on GPU w/ min resulting ratio: %.3f"%np.mean(sc))
