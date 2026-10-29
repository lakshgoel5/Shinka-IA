import time, random, numpy as np, networkx as nx
from cloudcast_exp import *
cfg = data.load("train")[4]   # inter_gaz2, 7 dsts
src, dsts, k = cfg["source_node"], cfg["dest_nodes"], cfg["num_partitions"]
rng = random.Random(0)
nodes = [n for n in G.nodes if n != src]
def multipath(nrelay):
    """for each (dst, partition) route via a random relay chain of length nrelay (cheapest-ish relays)"""
    pn = {}
    for d in dsts:
        for j in range(k):
            relays = rng.sample([n for n in nodes if n not in dsts], nrelay) if nrelay else []
            chain = [src] + relays + [d]
            pn[(d, j)] = chain
    return topo_from_paths(src, dsts, k, pn)
for nr in [0, 1, 2]:
    bc = multipath(nr); t0 = time.time()
    try:
        c, t = sim_cost(bc, cfg)
        print("random relay chains of length %d per (dst,partition): sim cost %.1f runtime %.1fs   simulator wall time %.1fs" % (nr, c, t, time.time() - t0), flush=True)
    except Exception as e:
        print("error", e)
# Steiner tree for all partitions (reference)
lb, E = steiner_arb(cfg); t0 = time.time(); c, t = sim_cost(tree_to_topo(cfg, E), cfg)
print("exact Steiner tree: cost %.2f wall %.2fs" % (c, time.time() - t0))
