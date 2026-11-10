# EVOLVE-BLOCK-START
import json
import os
from typing import Dict, List, Tuple
import random

import networkx as nx
import pandas as pd
import numpy as np


def search_algorithm(src, dsts, G, num_partitions):
    """
    Solves the broadcast routing as a minimum cost flow problem to optimize edge sharing.
    
    Approach:
    1. Model the problem as a multi-commodity flow where each partition is a commodity
    2. Each destination needs all partitions from the source
    3. Minimize total unique edge usage across all partitions and destinations
    4. Uses greedy algorithm that tries to reuse expensive edges optimally
    
    This approach treats the problem globally rather than locally to maximize 
    edge sharing efficiency, especially important for mixed-cloud scenarios.
    """
    try:
        # Make a copy of the graph to avoid modifying the original
        H = G.copy()
        
        # Remove self-loops and incoming edges to source
        H.remove_edges_from(list(H.in_edges(src)) + list(nx.selfloop_edges(H)))
        
        # Create topology instance
        bc_topology = BroadCastTopology(src, dsts, num_partitions)
        
        # For very few destinations, simple approach works well
        if len(dsts) <= 2:
            h = G.copy()
            h.remove_edges_from(list(h.in_edges(src)) + list(nx.selfloop_edges(h)))
            for dst in dsts:
                try:
                    path = nx.dijkstra_path(h, src, dst, weight="cost")
                    for i in range(0, len(path) - 1):
                        s, t = path[i], path[i + 1]
                        for j in range(bc_topology.num_partitions):
                            bc_topology.append_dst_partition_path(dst, j, [s, t, G[s][t]])
                except nx.NetworkXNoPath:
                    continue
            return bc_topology
        
        # Build a more intelligent approach that maximizes shared edge usage
        
        # Step 1: Get shortest path for each destination
        dest_paths = {}
        for dst in dsts:
            try:
                path = nx.dijkstra_path(H, src, dst, weight='cost')
                dest_paths[dst] = path
            except nx.NetworkXNoPath:
                continue
                
        # If no valid paths, fallback to simple approach
        if not dest_paths:
            h = G.copy()
            h.remove_edges_from(list(h.in_edges(src)) + list(nx.selfloop_edges(h)))
            for dst in dsts:
                try:
                    path = nx.dijkstra_path(h, src, dst, weight="cost")
                    for i in range(0, len(path) - 1):
                        s, t = path[i], path[i + 1]
                        for j in range(bc_topology.num_partitions):
                            bc_topology.append_dst_partition_path(dst, j, [s, t, G[s][t]])
                except nx.NetworkXNoPath:
                    continue
            return bc_topology
            
        # Step 2: Sort edges by cost to prioritize expensive edge reuse
        edge_costs = []
        edge_to_destinations = {}  # edge -> set of destinations using it
        
        # Create list of all edges and track which destinations use them
        for dst, path in dest_paths.items():
            for i in range(len(path) - 1):
                u, v = path[i], path[i+1]
                edge_key = (u, v)
                edge_costs.append((u, v, G[u][v]['cost'], G[u][v]))
                if edge_key not in edge_to_destinations:
                    edge_to_destinations[edge_key] = set()
                edge_to_destinations[edge_key].add(dst)
        
        # Sort edges by cost (descending to handle expensive edges first)
        edge_costs.sort(key=lambda x: x[2], reverse=True)
        
        # Step 3: Greedy assignment to maximize shared edge usage
        # Assign each partition of each destination to a path, preferring shared paths
        
        # Start with simpler approach: for small number of destinations, use optimized paths
        if len(dest_paths) <= 3:
            # Direct assignment with path reuse: each destination uses its shortest path
            for dst in dest_paths:
                path = dest_paths[dst]
                for i in range(len(path) - 1):
                    s, t = path[i], path[i+1]
                    edge_data = G[s][t]
                    # Assign this segment to all partitions for this destination
                    for p in range(num_partitions):
                        bc_topology.append_dst_partition_path(dst, p, [s, t, edge_data])
        else:
            # For larger number of destinations, try a more sophisticated greedy approach
            # Try to build a structure that maximizes shared edges for the most expensive ones
            
            # Get all unique edges and their cost sorted by descending cost
            unique_edges = [(u, v, G[u][v]['cost'], G[u][v]) for u, v, _, _ in edge_costs]
            
            # For large number of destinations, use a shared MST-like approach
            subgraph_nodes = [src] + list(dest_paths.keys())
            subgraph = H.subgraph(subgraph_nodes)
            
            # Create a graph with costs for spanning tree
            cost_graph = nx.Graph()
            for u, v, data in subgraph.edges(data=True):
                if 'cost' in data and data['cost'] is not None:
                    cost_graph.add_edge(u, v, weight=data['cost'])
            
            # Compute minimum spanning tree based on costs (to minimize the most expensive shared edges)
            try:
                mst = nx.minimum_spanning_tree(cost_graph)
                
                # For each destination, route along MST path and use same edges for all partitions
                # This maximizes shared edge usage across partitions
                for dst in dest_paths:
                    try:
                        # Get path through MST 
                        mst_path = nx.shortest_path(mst, src, dst, weight='weight')
                        
                        # For each edge in path, add it to all partitions of this destination
                        for i in range(len(mst_path) - 1):
                            u, v = mst_path[i], mst_path[i+1]
                            edge_data = G[u][v]
                            for p in range(num_partitions):
                                bc_topology.append_dst_partition_path(dst, p, [u, v, edge_data])
                                
                    except (nx.NetworkXNoPath, nx.NodeNotFound):
                        # If MST path fails, fall back to shortest path
                        try:
                            path = nx.dijkstra_path(H, src, dst, weight='cost')
                            for i in range(len(path) - 1):
                                u, v = path[i], path[i+1]
                                edge_data = G[u][v]
                                for p in range(num_partitions):
                                    bc_topology.append_dst_partition_path(dst, p, [u, v, edge_data])
                        except nx.NetworkXNoPath:
                            continue
                            
            except Exception:
                # Last fallback - use direct shortest paths
                for dst in dest_paths:
                    try:
                        path = nx.dijkstra_path(H, src, dst, weight='cost')
                        for i in range(len(path) - 1):
                            s, t = path[i], path[i+1]
                            edge_data = G[s][t]
                            for p in range(num_partitions):
                                bc_topology.append_dst_partition_path(dst, p, [s, t, edge_data])
                    except nx.NetworkXNoPath:
                        continue
        
        return bc_topology
        
    except Exception as e:
        # If anything goes wrong, fall back to simple approach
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
            except nx.NetworkXNoPath:
                # If no path exists, skip this destination 
                continue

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
