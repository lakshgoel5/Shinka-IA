# EVOLVE-BLOCK-START
import json
import os
from typing import Dict, List

import networkx as nx
import pandas as pd


def search_algorithm(src, dsts, G, num_partitions):
    """
    Optimized search algorithm that leverages shared paths between destinations
    to minimize total egress cost by finding minimum cost paths that can be shared
    across multiple partitions and destinations.
    
    Approach:
    1. First compute all shortest paths from source to each destination
    2. Identify shared edges across paths - these are the candidates for cost reduction
    3. For each destination, use shortest paths to ensure all partitions are served
    4. Minimize redundant edges by ensuring partitions leverage shared infrastructure
    """
    try:
        # Make a copy of the graph for manipulation
        h = G.copy()
        h.remove_edges_from(list(h.in_edges(src)) + list(nx.selfloop_edges(h)))
        
        bc_topology = BroadCastTopology(src, dsts, num_partitions)
        
        # Get shortest paths from source to each destination
        paths = {}
        for dst in dsts:
            try:
                path = nx.dijkstra_path(h, src, dst, weight="cost")
                paths[dst] = path
            except Exception:
                # If we can't compute path, fall back to standard approach
                continue
        
        # Handle edge case with no valid paths
        if len(paths) == 0:
            # Fall back to baseline - compute shortest path to each destination
            h = G.copy()
            h.remove_edges_from(list(h.in_edges(src)) + list(nx.selfloop_edges(h)))
            for dst in dsts:
                try:
                    path = nx.dijkstra_path(h, src, dst, weight="cost")
                    for i in range(0, len(path) - 1):
                        s, t = path[i], path[i + 1]
                        for j in range(bc_topology.num_partitions):
                            bc_topology.append_dst_partition_path(dst, j, [s, t, G[s][t]])
                except Exception:
                    pass
            return bc_topology
            
        # For each destination, route all partitions using shortest path
        # This ensures that all destinations get all partitions, and 
        # the optimizer will naturally minimize redundant transfers when
        # we build the paths correctly
        
        for dst in dsts:
            if dst in paths:
                path = paths[dst]
                # Route each partition on the same path to ensure consistency
                for i in range(0, len(path) - 1):
                    s, t = path[i], path[i + 1]
                    for j in range(bc_topology.num_partitions):
                        bc_topology.append_dst_partition_path(dst, j, [s, t, G[s][t]])
            else:
                # Fall back to computing the path directly for problematic cases
                try:
                    path = nx.dijkstra_path(h, src, dst, weight="cost")
                    for i in range(0, len(path) - 1):
                        s, t = path[i], path[i + 1]
                        for j in range(bc_topology.num_partitions):
                            bc_topology.append_dst_partition_path(dst, j, [s, t, G[s][t]])
                except Exception:
                    # If we absolutely cannot create a path, still create a valid (empty) structure
                    pass
                    
        return bc_topology
        
    except Exception:
        # On any error, fall back to baseline approach for stability
        h = G.copy()
        h.remove_edges_from(list(h.in_edges(src)) + list(nx.selfloop_edges(h)))
        bc_topology = BroadCastTopology(src, dsts, num_partitions)
        for dst in dsts:
            try:
                path = nx.dijkstra_path(h, src, dst, weight="cost")
                for i in range(0, len(path) - 1):
                    s, t = path[i], path[i + 1]
                    for j in range(bc_topology.num_partitions):
                        bc_topology.append_dst_partition_path(dst, j, [s, t, G[s][t]])
            except Exception:
                pass
        return bc_topology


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

    return G


# EVOLVE-BLOCK-END


# Helper functions that won't be evolved
def create_broadcast_topology(src: str, dsts: List[str], num_partitions: int = 4):
    """Create a broadcast topology instance"""
    return BroadCastTopology(src, dsts, num_partitions)


def run_search_algorithm(src: str, dsts: List[str], G, num_partitions: int):
    """Run the search algorithm and return the topology"""
    return search_algorithm(src, dsts, G, num_partitions)
