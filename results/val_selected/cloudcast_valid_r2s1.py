# EVOLVE-BLOCK-START
import json
import os
from typing import Dict, List

import networkx as nx
import pandas as pd
from itertools import combinations


def search_algorithm(src, dsts, G, num_partitions):
    """
    Find the minimum cost broadcast topology using a minimum spanning tree based approach.
    
    Approach:
    1. Build a minimum cost multicast tree from source to all destinations
    2. For each partition, assign paths that utilize the MST while minimizing overall cost
    3. Optimize by sharing edges between destinations where beneficial
    4. Fall back gracefully to shortest path approach if needed
    
    This is a fundamentally different approach than the previous greedy path reuse method,
    instead modeling the problem as finding a minimal cost tree structure that serves all
    destinations, then assigning partitions optimally to that structure.
    """
    try:
        # Create a copy to avoid modifying the original graph
        h = G.copy()
        
        # Remove self-loops and incoming edges to source
        h.remove_edges_from(list(h.in_edges(src)) + list(nx.selfloop_edges(h)))
        
        # Check if there are any valid paths first
        valid_dsts = []
        for dst in dsts:
            try:
                nx.dijkstra_path(h, src, dst, weight="cost")
                valid_dsts.append(dst)
            except nx.NetworkXNoPath:
                pass
        
        if not valid_dsts:
            # Fallback to simple approach when no paths exist
            bc_topology = BroadCastTopology(src, dsts, num_partitions)
            for dst in dsts:
                try:
                    path = nx.dijkstra_path(h, src, dst, weight="cost")
                    for i in range(len(path) - 1):
                        s, t = path[i], path[i + 1]
                        for j in range(num_partitions):
                            bc_topology.append_dst_partition_path(dst, j, [s, t, G[s][t]])
                except nx.NetworkXNoPath:
                    pass
            return bc_topology
        
        # Build minimum spanning tree to connect source to all destinations
        # First, compute all pairwise distances from source to destinations
        dist_to_dst = {}
        mst_graph = nx.Graph()  # Graph for MST construction
        mst_graph.add_node(src)
        
        # Add all destinations as nodes with their shortest distances
        for dst in valid_dsts:
            try:
                distance = nx.dijkstra_path_length(h, src, dst, weight="cost")
                dist_to_dst[dst] = distance
                mst_graph.add_node(dst)
            except nx.NetworkXNoPath:
                continue
        
        # Add edges between source and destinations (with weights being distances)
        for dst in valid_dsts:
            try:
                distance = nx.dijkstra_path_length(h, src, dst, weight="cost")
                mst_graph.add_edge(src, dst, weight=distance)
            except nx.NetworkXNoPath:
                continue
        
        # For more complex scenarios, also include intermediate paths for richer MST selection
        # Add additional internal edges to allow for better spanning tree construction  
        for dst1, dst2 in combinations(valid_dsts, 2):
            try:
                # Add connection between destinations through the graph 
                # (this makes the tree building more flexible)
                distance = nx.dijkstra_path_length(h, dst1, dst2, weight="cost")
                # Only add if it improves the spanning tree structure
                mst_graph.add_edge(dst1, dst2, weight=distance)
            except nx.NetworkXNoPath:
                continue
        
        # Compute minimum spanning tree over the extended graph
        if len(mst_graph.nodes()) >= 2:
            try:
                mst = nx.minimum_spanning_tree(mst_graph)
            except Exception:
                # Fall back to simpler MST approach if the more complex one fails
                simple_mst = nx.Graph()
                simple_mst.add_node(src)
                for dst in valid_dsts:
                    try:
                        simple_mst.add_edge(src, dst, weight=dist_to_dst.get(dst, float('inf')))
                    except:
                        pass
                mst = nx.minimum_spanning_tree(simple_mst)
        else:
            # Simple case with minimal setup 
            mst = nx.Graph()
            mst.add_node(src)
            for dst in valid_dsts:
                mst.add_edge(src, dst, weight=float('inf'))
        
        # Extract the tree structure as a set of paths
        # We need to convert the MST structure to paths that each destination follows
        # Start with the source
        paths_from_source = {}  # dict of destination -> [path_edges]
        
        # For each destination, compute its path in the MST 
        for dst in valid_dsts:
            if dst in mst.nodes():
                try:
                    path_in_mst = nx.shortest_path(mst, src, dst)
                    # Convert MST path to actual graph edges with their properties
                    path_edges = []
                    for i in range(len(path_in_mst) - 1):
                        u, v = path_in_mst[i], path_in_mst[i + 1]
                        if h.has_edge(u, v):
                            path_edges.append([u, v, h[u][v]])
                        elif h.has_edge(v, u):
                            path_edges.append([v, u, h[v][u]])
                    paths_from_source[dst] = path_edges
                except Exception:
                    # If we can't construct path through MST, fall back to direct path
                    try:
                        path = nx.dijkstra_path(h, src, dst, weight="cost")
                        path_edges = []
                        for i in range(len(path) - 1):
                            u, v = path[i], path[i + 1]
                            path_edges.append([u, v, h[u][v]])
                        paths_from_source[dst] = path_edges
                    except Exception:
                        pass
        
        # Create broadcast topology
        bc_topology = BroadCastTopology(src, dsts, num_partitions)
        
        # If we got valid paths, use them for all destinations
        if paths_from_source:
            # Assign the same path structure to all partitions for each destination
            for dst, edges in paths_from_source.items():
                # Ensure we store edges in correct format for each partition
                for j in range(num_partitions):
                    for edge_info in edges:
                        bc_topology.append_dst_partition_path(dst, j, edge_info)
                        
        else:
            # Fallback to simple direct paths
            for dst in dsts:
                try:
                    path = nx.dijkstra_path(h, src, dst, weight="cost")
                    for i in range(len(path) - 1):
                        u, v = path[i], path[i + 1]
                        for j in range(num_partitions):
                            bc_topology.append_dst_partition_path(dst, j, [u, v, G[u][v]])
                except nx.NetworkXNoPath:
                    pass
        
        return bc_topology
        
    except Exception as e:
        # Final fallback - compute shortest path for each destination individually
        h = G.copy()
        h.remove_edges_from(list(h.in_edges(src)) + list(nx.selfloop_edges(h)))
        bc_topology = BroadCastTopology(src, dsts, num_partitions)

        for dst in dsts:
            try:
                path = nx.dijkstra_path(h, src, dst, weight="cost")
            except nx.NetworkXNoPath:
                path = nx.shortest_path(h, src, dst, weight="cost") 
            for i in range(len(path) - 1):
                s, t = path[i], path[i + 1]
                for j in range(num_partitions):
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
