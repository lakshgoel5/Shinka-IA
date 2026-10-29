# REFERENCE ONLY (experiment driver) -- see ../README.txt
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import sys, json, os
mode, seed, budget = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
os.environ["CP_MODE"]=mode
import circle_packing_ref as m
c = m.solve(budget=budget, seed=seed, mode=mode)
f = m.check(c)
json.dump({"mode":mode,"seed":seed,"budget":budget,"final":f,"trace":m.TRACE, "c":c.tolist()}, open(f"{sys.argv[4]}/cp_{mode}_{seed}_{int(budget)}.json","w"))
print(mode, seed, budget, f, len(m.TRACE))
