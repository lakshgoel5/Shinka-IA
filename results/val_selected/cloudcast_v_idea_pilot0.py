# EVOLVE-BLOCK-START
import json
import os
from typing import Dict, List

import networkx as nx
import pandas as pd
from itertools import combinations


def search_algorithm(src, dsts, G, num_partitions):
    """
    Find broadcast topology using a greedy approach that routes all partitions
    for each destination along the same shortest path. This minimizes redundant 
    edge usage while ensuring correctness. The approach is simple but effective.
    """
    try:
        # Create working copy of graph without source inbound edges and self-loops
        h = G.copy()
        h.remove_edges_from(list(h.in_edges(src)) + list(nx.selfloop_edges(h)))
        
        # Precompute shortest paths for all destinations
        shortest_paths = {}
        for dst in dsts:
            path = nx.dijkstra_path(h, src, dst, weight="cost")
            shortest_paths[dst] = path
        
        # Create broadcast topology with basic structure
        bc_topology = BroadCastTopology(src, dsts, num_partitions)
        
        # Route each partition according to destination's shortest path
        # All partitions for a destination use identical paths (which is optimal for cost)
        for dst in dsts:
            path = shortest_paths[dst]
            # For each edge in the path, route all partitions through it
            for i in range(len(path) - 1):
                s, t = path[i], path[i + 1]
                edge_data = G[s][t]
                # Route all partitions to this destination through the same edge
                for j in range(num_partitions):
                    bc_topology.append_dst_partition_path(dst, j, [s, t, edge_data])
        
        return bc_topology
        
    except Exception:
        # Fallback to baseline implementation if anything fails
        try:
            h = G.copy()
            h.remove_edges_from(list(h.in_edges(src)) + list(nx.selfloop_edges(h)))
            bc_topology = BroadCastTopology(src, dsts, num_partitions)

            for dst in dsts:
                path = nx.dijkstra_path(h, src, dst, weight="cost")
                for i in range(len(path) - 1):
                    s, t = path[i], path[i + 1]
                    for j in range(bc_topology.num_partitions):
                        bc_topology.append_dst_partition_path(dst, j, [s, t, G[s][t]])

            return bc_topology
        except Exception:
            # Final fallback - create empty topology
            return BroadCastTopology(src, dsts, num_partitions)


class SingleDstPath(Dict):
    partition: int
    edges: List[List]  # [[src, dst, edge data]]


class BroadCastTopology:
    def __init__(
        self,
        src: str,
        dsts: List[str],
        num_partitions: int = 4,
        paths: Dict[str, SingleDstPath] = None,
    ):
        self.src = src  # single str
        self.dsts = dsts  # list of strs
        self.num_partitions = num_partitions

        # dict(dst) --> dict(partition) --> list(nx.edges)
        # example: {dst1: {partition1: [src->node1, node1->dst1], partition 2: [src->dst1]}}
        if paths is not None:
            self.paths = paths
            self.set_graph()
        else:
            self.paths = {dst: {str(i): None for i in range(num_partitions)} for dst in dsts}

    def get_paths(self):
        return self.paths

    def set_num_partitions(self, num_partitions: int):
        self.num_partitions = num_partitions

    def set_dst_partition_paths(self, dst: str, partition: int, paths: List[List]):
        """
        Set paths for partition = partition to reach dst
        """
        partition = str(partition)
        self.paths[dst][partition] = paths

    def append_dst_partition_path(self, dst: str, partition: int, path: List):
        """
        Append path for partition = partition to reach dst
        """
        partition = str(partition)
        if self.paths[dst][partition] is None:
            self.paths[dst][partition] = []
        self.paths[dst][partition].append(path)


def make_nx_graph(cost_path=None, throughput_path=None, num_vms=1):
    """
    Default graph with capacity constraints and cost info
    nodes: regions, edges: links
    per edge:
        throughput: max tput achievable (gbps)
        cost: $/GB
        flow: actual flow (gbps), must be < throughput, default = 0
    """
    # Use relative path from this file's location
    current_dir = os.path.dirname(os.path.abspath(__file__))

    if cost_path is None:
        cost = pd.read_csv(os.path.join(current_dir, "profiles/cost.csv"))
    else:
        cost = pd.read_csv(cost_path)

    if throughput_path is None:
        throughput = pd.read_csv(os.path.join(current_dir, "profiles/throughput.csv"))
    else:
        throughput = pd.read_csv(throughput_path)

    G = nx.DiGraph()
    for _, row in throughput.iterrows():
        if row["src_region"] == row["dst_region"]:
            continue
        G.add_edge(
            row["src_region"],
            row["dst_region"],
            cost=None,
            throughput=num_vms * row["throughput_sent"] / 1e9,
        )

    for _, row in cost.iterrows():
        if row["src"] in G and row["dest"] in G[row["src"]]:
            G[row["src"]][row["dest"]]["cost"] = row["cost"]

    # some pairs not in the cost grid
    no_cost_pairs = []
    for edge in G.edges.data():
        src, dst = edge[0], edge[1]
        if edge[-1]["cost"] is None:
            no_cost_pairs.append((src, dst))
    if no_cost_pairs:
        print("Unable to get costs for: ", no_cost_pairs)

    return G


# EVOLVE-BLOCK-END


# Helper functions that won't be evolved
def create_broadcast_topology(src: str, dsts: List[str], num_partitions: int = 4):
    """Create a broadcast topology instance"""
    return BroadCastTopology(src, dsts, num_partitions)


def run_search_algorithm(src: str, dsts: List[str], G, num_partitions: int):
    """Run the search algorithm and return the topology"""
    return search_algorithm(src, dsts, G, num_partitions)
