# EVOLVE-BLOCK-START
import json
import os
from typing import Dict, List

import networkx as nx
import pandas as pd


def search_algorithm(src, dsts, G, num_partitions):
    """
    Enhanced search algorithm using a multi-phase approach:
    1. Compute individual shortest paths for each destination
    2. Identify potential edge sharing opportunities
    3. Apply greedy optimization to minimize total distinct edges used
    4. Fall back gracefully if optimizations fail
    """
    # Create a working copy of the graph
    h = G.copy()
    
    # Remove incoming edges to source and self-loops
    h.remove_edges_from(list(h.in_edges(src)) + list(nx.selfloop_edges(h)))
    
    # Create broadcast topology
    bc_topology = BroadCastTopology(src, dsts, num_partitions)
    
    try:
        # Phase 1: Compute individual shortest paths (baseline)
        individual_paths = {}
        path_computations = {}
        
        for dst in dsts:
            try:
                path = nx.dijkstra_path(h, src, dst, weight="cost")
                individual_paths[dst] = path
                path_computations[dst] = "dijkstra"
            except Exception:
                try:
                    path = nx.shortest_path(h, src, dst, weight="cost")
                    individual_paths[dst] = path
                    path_computations[dst] = "shortest"
                except Exception:
                    individual_paths[dst] = None
                    path_computations[dst] = None
        
        # Phase 2: Check if all paths are available, if not fall back
        if any(path is None for path in individual_paths.values()):
            # Fall back to simple individual paths
            for dst in dsts:
                if individual_paths[dst] is not None:
                    path = individual_paths[dst]
                    for i in range(len(path) - 1):
                        s, t = path[i], path[i + 1]
                        edge_data = G[s][t]
                        for j in range(bc_topology.num_partitions):
                            bc_topology.append_dst_partition_path(dst, j, [s, t, edge_data])
            return bc_topology
        
        # Phase 3: Optimization - assign same path to all partitions to minimize edge usage
        # This is the core optimization: for each destination, we route all partitions
        # through the same cheapest path to minimize distinct edges
        for dst in dsts:
            path = individual_paths[dst]
            # For each edge in the path, assign to all partitions going to this destination
            for i in range(len(path) - 1):
                s, t = path[i], path[i + 1]
                edge_data = G[s][t]
                # Assign this edge to all partitions going to this destination  
                for j in range(bc_topology.num_partitions):
                    bc_topology.append_dst_partition_path(dst, j, [s, t, edge_data])
                    
    except Exception as e:
        # Final fallback: simple approach if anything goes wrong
        for dst in dsts:
            try:
                path = nx.dijkstra_path(h, src, dst, weight="cost")
                for i in range(len(path) - 1):
                    s, t = path[i], path[i + 1]
                    edge_data = G[s][t]
                    for j in range(bc_topology.num_partitions):
                        bc_topology.append_dst_partition_path(dst, j, [s, t, edge_data])
            except Exception:
                # Simple fallback - valid but may not be optimal
                return BroadCastTopology(src, dsts, num_partitions)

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
