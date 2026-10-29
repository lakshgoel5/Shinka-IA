import numpy as np, random
from prism_exp import *
def greedy_post(G,s,l,order_key):
    order=sorted(range(len(s)),key=order_key,reverse=True)
    free=np.full(G,M);load=np.zeros(G);asg=np.zeros(len(s),int)
    for j in order:
        best,bv=None,1e18
        for g in range(G):
            if s[j]<=free[g]-1e-9:
                v=(load[g]+l[j])/(free[g]-s[j]) if free[g]-s[j]>0 else 1e9
                if v<bv:bv,best=v,g
        asg[j]=best;free[best]-=s[j];load[best]+=l[j]
    return asg
def greedy_lookahead(G,s,l,order_key):
    order=sorted(range(len(s)),key=order_key,reverse=True)
    free=np.full(G,M);load=np.zeros(G);asg=np.zeros(len(s),int)
    for j in order:
        best,bv=None,(1e18,0)
        for g in range(G):
            if s[j]<=free[g]-1e-9:
                tl=load.copy();tf=free.copy();tl[g]+=l[j];tf[g]-=s[j]
                v=(np.max(tl/np.maximum(tf,1e-9)),-tf[g])
                if v<bv:bv,best=v,g
        asg[j]=best;free[best]-=s[j];load[best]+=l[j]
    return asg
def multistart_ls(G,s,l,k=20,seed=0):
    rng=random.Random(seed);best=None;bv=1e18
    for r in range(k):
        noise=[rng.random()*0.3 for _ in range(len(s))]
        a=greedy_post(G,s,l,lambda j:l[j]*(1+noise[j]))
        a=local_search(G,s,l,a)
        v=kvpr_of(a,G,s,l)
        if v<bv:bv,best=v,a
    return best
for sp in ["train","val"]:
    d=load(sp);print("==",sp,len(d))
    evaluate("greedy: order by load, min post-add ratio of GPU",lambda G,s,l:greedy_post(G,s,l,lambda j:l[j]),d)
    evaluate("greedy: order by load/(80-size) (pressure of item alone)",lambda G,s,l:greedy_post(G,s,l,lambda j:l[j]/(M-s[j])),d)
    evaluate("greedy: order by size, min post-add ratio",lambda G,s,l:greedy_post(G,s,l,lambda j:s[j]),d)
    evaluate("greedy lookahead(global worst), order by load",lambda G,s,l:greedy_lookahead(G,s,l,lambda j:(l[j],s[j])),d)
    evaluate("greedy lookahead + move/swap LS",lambda G,s,l:local_search(G,s,l,greedy_lookahead(G,s,l,lambda j:(l[j],s[j]))),d)
    evaluate("multistart(20) noisy greedy + LS",multistart_ls,d)
