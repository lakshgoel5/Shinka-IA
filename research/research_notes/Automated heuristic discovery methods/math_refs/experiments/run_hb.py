# REFERENCE ONLY (experiment driver) -- see ../README.txt
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import sys, json, os
mode, seed, budget = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
import heilbronn_ref as m
p = m.solve(budget=budget, seed=seed, mode=mode)
f = m.min_area(p)
json.dump({"mode":mode,"seed":seed,"budget":budget,"final":f,"trace":m.TRACE,"p":p.tolist()}, open(f"{sys.argv[4]}/hb_{mode}_{seed}_{int(budget)}.json","w"))
print(mode, seed, budget, f, f/0.036529889880030156, len(m.TRACE))
