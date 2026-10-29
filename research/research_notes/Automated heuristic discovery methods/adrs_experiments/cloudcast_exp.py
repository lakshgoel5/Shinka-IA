"""Cloudcast local experiments (does not modify starter_kit). Uses the local simulator."""
import sys, io, os, json, time, contextlib, tempfile, itertools
from pathlib import Path
import numpy as np, networkx as nx
HERE = Path("/Users/vijaybalajinarasimmabharathi/Desktop/7th-sem/spl. topics in ml/project/starter_kit/col8385_project/problems/cloudcast")
sys.path.insert(0, str(HERE / "sim")); sys.path.insert(0, str(HERE))
import importlib.util
def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m; spec.loader.exec_module(m); return m
data = _load(HERE / "data.py", "cc_data")
from simulator import BCSimulator
_ip = _load(HERE / 'initial_program.py', 'cc_init')
BroadCastTopology = _ip.BroadCastTopology   # the program-side class uses str partition keys
os.chdir(tempfile.mkdtemp())
with contextlib.redirect_stdout(io.StringIO()):
    G = data.graph()

def sim_cost(bc, cfg):
    """returns (total cost, runtime s, egress part)"""
    cfg2 = {k: v for k, v in cfg.items() if not k.startswith("_")}
    bc.set_num_partitions(cfg["num_partitions"])
    with contextlib.redirect_stdout(io.StringIO()):
        sim = BCSimulator(2, ".")
        t, cost = sim.evaluate_path(bc, cfg2)
    return cost, t

def topo_from_paths(src, dsts, k, path_nodes):
    """path_nodes[(dst, part)] -> node list"""
    bc = BroadCastTopology(src, dsts, k)
    for (dst, j), nodes in path_nodes.items():
        for a, b in zip(nodes[:-1], nodes[1:]):
            bc.append_dst_partition_path(dst, j, [a, b, G[a][b]])
    return bc

def sp_tree(cfg):
    src, dsts, k = cfg["source_node"], cfg["dest_nodes"], cfg["num_partitions"]
    h = G.copy(); h.remove_edges_from(list(h.in_edges(src)) + list(nx.selfloop_edges(h)))
    pn = {}
    for d in dsts:
        p = nx.dijkstra_path(h, src, d, weight="cost")
        for j in range(k): pn[(d, j)] = p
    return topo_from_paths(src, dsts, k, pn)

# ---- exact minimum-cost directed Steiner arborescence (Dreyfus-Wagner style DP on directed graph)
def steiner_arb(cfg, return_edges=True):
    src, dsts = cfg["source_node"], cfg["dest_nodes"]
    nodes = list(G.nodes); idx = {n: i for i, n in enumerate(nodes)}; n = len(nodes)
    W = np.full((n, n), np.inf)
    for a, b, dd in G.edges(data=True):
        if dd["cost"] is not None and b != src: W[idx[a], idx[b]] = dd["cost"]
    # all-pairs shortest path distances (directed) with predecessor for path reconstruction
    D = W.copy(); np.fill_diagonal(D, 0); nxt = np.where(np.isfinite(W), np.arange(n)[None, :], -1)
    for kk in range(n):
        alt = D[:, kk:kk+1] + D[kk:kk+1, :]
        m = alt < D - 1e-12
        D = np.where(m, alt, D); nxt = np.where(m, nxt[:, kk:kk+1].repeat(n, 1), nxt)
    T = [idx[d] for d in dsts]; kT = len(T)
    INF = np.inf
    dp = np.full((1 << kT, n), INF); back = {}
    for i, t in enumerate(T): dp[1 << i] = D[:, t]; back[(1 << i, None)] = None
    for S in range(1, 1 << kT):
        if S & (S - 1) == 0: continue
        best = np.full(n, INF); arg = [None] * n
        sub = (S - 1) & S
        while sub:
            other = S ^ sub
            if sub < other:
                c = dp[sub] + dp[other]
                better = c < best
                for v in np.where(better)[0]: arg[v] = (sub, other)
                best = np.minimum(best, c)
            sub = (sub - 1) & S
        # relax: dp[S][v] = min_u D[v][u] + best[u]
        relaxed = (D + best[None, :]); u_arg = relaxed.argmin(1); dp[S] = relaxed.min(1)
        back[S] = (arg, u_arg, best)
    full = (1 << kT) - 1; s = idx[src]
    cost = dp[full][s]
    # reconstruct edge set
    edges = set()
    def path(a, b):
        cur = a
        while cur != b:
            nx_ = nxt[cur, b]; edges.add((cur, nx_)); cur = nx_
    def rec(S, v):
        if S & (S - 1) == 0:
            t = T[S.bit_length() - 1]; path(v, t); return
        arg, u_arg, best = back[S]
        u = u_arg[v]; path(v, u)
        a, b = arg[u]; rec(a, u); rec(b, u)
    rec(full, s)
    E = [(nodes[a], nodes[b]) for a, b in edges]
    return cost, E

def tree_to_topo(cfg, E):
    src, dsts, k = cfg["source_node"], cfg["dest_nodes"], cfg["num_partitions"]
    T = nx.DiGraph(); T.add_edges_from(E)
    # keep a spanning arborescence from src (BFS), in case of redundancy
    pn = {}
    for d in dsts:
        p = nx.shortest_path(T, src, d, weight=lambda a, b, dd: G[a][b]["cost"])
        for j in range(k): pn[(d, j)] = p
    return topo_from_paths(src, dsts, k, pn)

if __name__ == "__main__":
    print("graph nodes", G.number_of_nodes(), "edges", G.number_of_edges(),
          "edges with None cost", sum(1 for *_, d in G.edges(data=True) if d["cost"] is None))
    costs = np.array([d["cost"] for *_, d in G.edges(data=True) if d["cost"] is not None])
    print("edge cost $/GB: min %.4f median %.4f mean %.4f max %.4f" % (costs.min(), np.median(costs), costs.mean(), costs.max()))
    tp = np.array([d["throughput"] for *_, d in G.edges(data=True)])
    print("edge throughput Gbps (2 VMs): min %.3f p10 %.3f median %.3f max %.3f" % (tp.min(), np.percentile(tp, 10), np.median(tp), tp.max()))
    for split in ["train", "val"]:
        cfgs = data.load(split); rows = []
        print(f"==== {split}: {len(cfgs)} configs")
        for cfg in cfgs:
            t0 = time.time()
            c_sp, t_sp = sim_cost(sp_tree(cfg), cfg)
            lb, E = steiner_arb(cfg)
            c_st, t_st = sim_cost(tree_to_topo(cfg, E), cfg)
            dt = time.time() - t0
            egress_lb = lb * cfg["data_vol"]
            rows.append((cfg.get("_name"), c_sp, t_sp, egress_lb, c_st, t_st, len(E), dt))
            print("%-18s dst=%d  SPT(initial) cost %8.2f time %6.1fs | steiner-opt egress %8.2f  sim cost %8.2f time %6.1fs  tree edges %d  (%.1fs)" % (
                cfg.get("_name"), len(cfg["dest_nodes"]), c_sp, t_sp, egress_lb, c_st, t_st, len(E), dt), flush=True)
        r = np.array([[x[1], x[4]] for x in rows])
        print("MEAN score 1/(1+cost): initial SPT %.5f   exact-Steiner %.5f   | mean cost %.2f -> %.2f (%.1f%% lower)" % (
            (1 / (1 + r[:, 0])).mean(), (1 / (1 + r[:, 1])).mean(), r[:, 0].mean(), r[:, 1].mean(), 100 * (1 - r[:, 1].mean() / r[:, 0].mean())))
