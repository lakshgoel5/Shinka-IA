import numpy as np, json
from prism_exp import *
def gen(num_tests=50, seed=42):
    np.random.seed(seed)
    out=[]
    for i in range(num_tests):
        g=np.random.randint(5,10); ms=[]
        for j in range(g*2):
            ms.append((np.random.randint(10,30), np.random.randint(1,10), np.random.randint(5,10)))
        out.append((g,ms))
    return out
tr=json.load(open(ROOT+"train.json")); va=json.load(open(ROOT+"val.json"))
g=gen(50,42)
print("regen seed42 first inst G",g[0][0], g[0][1][:3], " train0:", tr[0]['gpu_num'], [(m['model_size'],m['req_rate'],m['slo']) for m in tr[0]['models'][:3]])
same=sum(1 for a,b in zip(g,tr) if a[0]==b['gpu_num'] and [tuple(x) for x in a[1]]==[(m['model_size'],m['req_rate'],m['slo']) for m in b['models']])
print("train == seed-42 gen:", same, "/50")
g100=gen(100,42)
same=sum(1 for a,b in zip(g100,va) if a[0]==b['gpu_num'] and [tuple(x) for x in a[1]]==[(m['model_size'],m['req_rate'],m['slo']) for m in b['models']])
print("val == seed-42 gen(100):", same)
# distribution of score under random fresh draws: exact optimum on 20 independent draws of 50 instances
res=[]
for seed in range(1,9):
    gg=gen(50,seed)
    sc=[]
    for G,ms in gg:
        s=np.array([m[0] for m in ms],float); l=np.array([m[1]/m[2] for m in ms])
        k,_=exact_opt(G,s,l)
        a0=greedy_initial(G,s,l)
        sc.append((1/k,1/kvpr_of(a0,G,s,l)))
    sc=np.array(sc).mean(0); res.append(sc); print("seed",seed,"exact %.2f initial %.2f"%tuple(sc), flush=True)
# seed 42 itself
sc=[]
for G,ms in g:
    s=np.array([m[0] for m in ms],float); l=np.array([m[1]/m[2] for m in ms])
    k,_=exact_opt(G,s,l); a0=greedy_initial(G,s,l)
    sc.append((1/k,1/kvpr_of(a0,G,s,l)))
print("seed42 (SkyDiscover eval set, 50 inst): exact %.2f initial %.2f"%tuple(np.array(sc).mean(0)))
