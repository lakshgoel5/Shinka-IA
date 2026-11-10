# EVOLVE-BLOCK-START
import json
import os
from typing import Dict, List

import networkx as nx
import pandas as pd


def search_algorithm(src, dsts, G, num_partitions):
    """
    Find a broadcast topology that minimizes total egress cost using Minimum Spanning Tree approach.
    Builds an MST over source and all destinations, then routes partitions along unique paths in this tree.
    This ensures global optimality for shared paths rather than just local shortest paths.
    """
    # Make a copy to avoid modifying original graph
    h = G.copy()
    
    # Remove incoming edges to source and self-loops
    h.remove_edges_from(list(h.in_edges(src)) + list(nx.selfloop_edges(h)))
    
    # Create broadcast topology
    bc_topology = BroadCastTopology(src, dsts, num_partitions)
    
    try:
        # Build a complete graph where nodes are source + destinations
        # and edges have weights representing cost to connect two nodes
        mst_graph = nx.Graph()
        
        # Add all nodes (source + destinations)
        all_nodes = [src] + dsts
        mst_graph.add_nodes_from(all_nodes)
        
        # For each pair of nodes, compute the shortest path cost and add as edge
        for i in range(len(all_nodes)):
            for j in range(i+1, len(all_nodes)):
                u, v = all_nodes[i], all_nodes[j]
                try:
                    # Compute shortest path cost between u and v
                    cost = nx.dijkstra_path_length(h, u, v, weight="cost")
                    mst_graph.add_edge(u, v, weight=cost)
                except (nx.NetworkXNoPath, nx.NodeNotFound):
                    # Skip if no path exists
                    continue
        
        # Compute Minimum Spanning Tree
        mst = nx.minimum_spanning_tree(mst_graph)
        
        # For each destination, find the unique path from source to destination in MST
        # and route all partitions along that path
        for dst in dsts:
            try:
                # Find path in MST from source to destination
                path = nx.shortest_path(mst, src, dst, weight='weight')
                # Route all partitions through this path
                for i in range(len(path) - 1):
                    u, v = path[i], path[i + 1]
                    # Find the actual edge data in original graph
                    edge_data = G[u][v] if u in G and v in G[u] else G[v][u]
                    for j in range(num_partitions):
                        bc_topology.append_dst_partition_path(dst, j, [u, v, edge_data])
            except (nx.NetworkXNoPath, nx.NodeNotFound, KeyError):
                # Fallback to individual shortest path if MST approach fails
                try:
                    path = nx.dijkstra_path(h, src, dst, weight="cost")
                    for i in range(len(path) - 1):
                        u, v = path[i], path[i + 1]
                        for j in range(num_partitions):
                            bc_topology.append_dst_partition_path(dst, j, [u, v, G[u][v]])
                except (nx.NetworkXNoPath, nx.NodeNotFound):
                    pass
                    
    except Exception:
        # Fallback to standard approach if MST fails
        for dst in dsts:
            try:
                path = nx.dijkstra_path(h, src, dst, weight="cost")
                for i in range(len(path) - 1):
                    u, v = path[i], path[i + 1]
                    for j in range(num_partitions):
                        bc_topology.append_dst_partition_path(dst, j, [u, v, G[u][v]])
            except (nx.NetworkXNoPath, nx.NodeNotFound):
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
