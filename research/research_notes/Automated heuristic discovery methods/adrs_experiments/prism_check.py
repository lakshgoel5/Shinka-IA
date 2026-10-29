import numpy as np
from prism_exp import *
d=load("train")
ex=[];ini=[];bsw=[]
for G,s,l in d:
    k,_=exact_opt(G,s,l); ex.append(k)
    ini.append(kvpr_of(greedy_initial(G,s,l),G,s,l))
    bsw.append(kvpr_of(bs_ffd(G,s,l,"weight"),G,s,l))
ex,ini,bsw=map(np.array,(ex,ini,bsw))
print("train: mean(1/k): exact %.3f initial %.3f bsw %.3f"%((1/ex).mean(),(1/ini).mean(),(1/bsw).mean()))
print("train: 1/mean(k) [SkyDiscover original aggregation]: exact %.3f initial %.3f bsw %.3f"%(1/ex.mean(),1/ini.mean(),1/bsw.mean()))
print("per-instance ratio initial/exact KVPR: mean %.3f max %.3f; fraction initial optimal %.2f"%((ini/ex).mean(),(ini/ex).max(),np.mean(ini/ex<1+1e-9)))
print("bsw suboptimal instances:", np.sum(bsw>ex*(1+1e-7)), "of", len(ex))
# independent MILP check of feasibility just below the optimum for first 10 instances
from scipy.optimize import milp, LinearConstraint, Bounds
def feas_milp(G,s,l,T):
    n=len(s); w=s+l/T
    # x[j,g] binary
    nv=n*G
    A=[];lb=[];ub=[]
    for j in range(n):
        row=np.zeros(nv); row[j*G:(j+1)*G]=1; A.append(row); lb.append(1); ub.append(1)
    for g in range(G):
        row=np.zeros(nv); row[g::G]=w; A.append(row); lb.append(-np.inf); ub.append(M)
    r=milp(c=np.zeros(nv),constraints=LinearConstraint(np.array(A),lb,ub),integrality=np.ones(nv),bounds=Bounds(0,1))
    return r.status==0
bad=0
for (G,s,l),k in list(zip(d,ex))[:12]:
    up=feas_milp(G,s,l,k*(1+1e-6)); dn=feas_milp(G,s,l,k*(1-1e-4))
    if not up or dn: bad+=1; print("MISMATCH",G,k,up,dn)
print("MILP cross-check mismatches on 12 instances:",bad)
