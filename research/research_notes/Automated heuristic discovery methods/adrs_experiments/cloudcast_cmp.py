import numpy as np, networkx as nx, itertools, random
from cloudcast_exp import *

def tm_tree(cfg, order_bias=None, rng=None):
    src, dsts = cfg["source_node"], cfg["dest_nodes"]
    h = G.copy(); h.remove_edges_from(list(h.in_edges(src)) + list(nx.selfloop_edges(h)))
    tree = {src}; edges = set(); remaining = set(dsts)
    while remaining:
        dist, paths = nx.multi_source_dijkstra(h, list(tree), weight="cost")
        if rng is None: d = min(remaining, key=lambda x: dist[x])
        else: d = min(remaining, key=lambda x: dist[x] * (1 + 0.3 * rng.random()))
        p = paths[d]
        for a, b in zip(p[:-1], p[1:]): edges.add((a, b)); tree.add(b)
        remaining -= tree
    return sum(G[a][b]["cost"] for a, b in edges) * cfg["data_vol"], edges

def spt_cost(cfg):
    src, dsts = cfg["source_node"], cfg["dest_nodes"]
    h = G.copy(); h.remove_edges_from(list(h.in_edges(src)) + list(nx.selfloop_edges(h)))
    E = set()
    for d in dsts:
        p = nx.dijkstra_path(h, src, d, weight="cost"); E |= set(zip(p[:-1], p[1:]))
    return sum(G[a][b]["cost"] for a, b in E) * cfg["data_vol"]

def direct_cost(cfg):
    return sum(G[cfg["source_node"]][d]["cost"] for d in cfg["dest_nodes"]) * cfg["data_vol"]

for split in ["train", "val"]:
    cfgs = data.load(split); R = []
    for cfg in cfgs:
        lb, _ = steiner_arb(cfg); lb *= cfg["data_vol"]
        tm, _ = tm_tree(cfg)
        rng = random.Random(0)
        best = min(tm_tree(cfg, rng=rng)[0] for _ in range(30)); best = min(best, tm)
        R.append((direct_cost(cfg), spt_cost(cfg), tm, best, lb))
    R = np.array(R)
    sc = lambda c: (1 / (1 + c)).mean()
    print(f"{split} (n={len(cfgs)}): mean egress cost / mean score(1/(1+cost)) [VM cost ~+0.03 ignored]")
    for name, col in zip(["direct src->dst", "Dijkstra SPT (initial)", "Takahashi-Matsuyama greedy", "TM best of 30 randomised", "exact directed Steiner (DP)"], range(5)):
        print("   %-30s cost %8.2f  score %.5f" % (name, R[:, col].mean(), sc(R[:, col])))
    print("   configs where TM == exact:", int(np.sum(np.isclose(R[:, 2], R[:, 4]))), "/", len(R), "; TM-30 == exact:", int(np.sum(np.isclose(R[:, 3], R[:, 4]))), "/", len(R), "; SPT==exact:", int(np.sum(np.isclose(R[:, 1], R[:, 4]))))
