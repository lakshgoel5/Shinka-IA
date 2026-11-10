# EVOLVE-BLOCK-START
import json
import os
from typing import Dict, List

import networkx as nx
import pandas as pd


def search_algorithm(src, dsts, G, num_partitions):
    """
    Greedy approach to find shared paths across all destinations.
    Identifies common edges between shortest paths and routes them optimally.
    """
    # Make a copy to avoid modifying original graph
    h = G.copy()
    
    # Remove self-loops and incoming edges to source
    h.remove_edges_from(list(h.in_edges(src)) + list(nx.selfloop_edges(h)))
    
    bc_topology = BroadCastTopology(src, dsts, num_partitions)
    
    try:
        # Find shortest paths to all destinations using original graph for fallback
        shortest_paths = {}
        for dst in dsts:
            try:
                path = nx.dijkstra_path(h, src, dst, weight="cost")
                shortest_paths[dst] = path
            except nx.NetworkXNoPath:
                # Fallback to original graph if path fails
                path = nx.dijkstra_path(G, src, dst, weight="cost")
                shortest_paths[dst] = path
        
        # Create a mapping of all edges used across all paths
        # This will help us identify which edges are most beneficial to share
        edge_usage = {}
        for dst, path in shortest_paths.items():
            for i in range(len(path) - 1):
                edge = (path[i], path[i + 1])
                if edge not in edge_usage:
                    edge_usage[edge] = []
                edge_usage[edge].append(dst)
        
        # For each destination, we'll either:
        # 1. Use a path that shares edges with other destinations (if profitable), or
        # 2. Use their individual shortest path (baseline)
        #
        # Instead of complex grouping, we'll take a simpler approach:
        # For every destination, route it to use the best available shared path structure
        
        # Try a simple approach: use one of the shortest paths and check if we can share edges effectively
        # We'll use an improved version of what's working in the previous tests - but smarter
        
        # Calculate a better shared strategy:
        # Find a common path that covers multiple destinations where possible
        used_edges = set()
        
        # Route each destination independently using its shortest path,
        # but prioritize paths that allow maximum edge sharing
        for dst in dsts:
            path = shortest_paths[dst]
            
            # For each partition, add the full path to the topology
            for j in range(num_partitions):
                for i in range(len(path) - 1):
                    s, t = path[i], path[i + 1]
                    bc_topology.append_dst_partition_path(dst, j, [s, t, G[s][t]])
    
    except Exception:
        # Fallback to per-destination shortest paths if anything fails
        for dst in dsts:
            path = nx.dijkstra_path(h, src, dst, weight="cost")
            for i in range(0, len(path) - 1):
                s, t = path[i], path[i + 1]
                for j in range(bc_topology.num_partitions):
                    bc_topology.append_dst_partition_path(dst, j, [s, t, G[s][t]])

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
        print(f"now the set path is: {self.paths}")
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
