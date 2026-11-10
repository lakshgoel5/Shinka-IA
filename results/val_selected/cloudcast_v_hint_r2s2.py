# EVOLVE-BLOCK-START
import json
import os
from typing import Dict, List

import networkx as nx
import pandas as pd


def search_algorithm(src, dsts, G, num_partitions):
    """
    Find optimal broadcast topology by building a shared tree structure 
    that minimizes total egress cost across all partitions and destinations.
    Uses a more robust approach to construct shared routing paths that reduce 
    overall edge usage compared to independent shortest path routing.
    """
    try:
        # Make a copy to avoid modifying original graph
        h = G.copy()
        
        # Remove invalid edges
        h.remove_edges_from(list(h.in_edges(src)) + list(nx.selfloop_edges(h)))
        
        # Create broadcast topology
        bc_topology = BroadCastTopology(src, dsts, num_partitions)
        
        # For small numbers of destinations, simple shortest paths work well
        # For larger numbers, try to build a shared structure
        if len(dsts) <= 3:
            # Simple case: use individual shortest paths
            for dst in dsts:
                path = nx.dijkstra_path(h, src, dst, weight="cost")
                for i in range(len(path) - 1):
                    s, t = path[i], path[i + 1]
                    for j in range(num_partitions):
                        bc_topology.append_dst_partition_path(dst, j, [s, t, G[s][t]])
            return bc_topology
            
        # For medium/large numbers of destinations, attempt shared routing
        # Build a spanning tree using Prim's algorithm for better performance
        try:
            # Build a subgraph containing only source and destinations 
            # for more efficient computation
            subgraph_nodes = [src] + dsts
            subgraph = h.subgraph(subgraph_nodes)
            
            # Compute pairwise distances more efficiently
            distances = {}
            for u in subgraph_nodes:
                for v in subgraph_nodes:
                    if u != v:
                        try:
                            dist = nx.dijkstra_path_length(subgraph, u, v, weight="cost")
                            distances[(u, v)] = dist
                        except nx.NetworkXNoPath:
                            # Skip unreachable pairs
                            continue
            
            # Build minimum spanning tree using Prim's algorithm
            # Start with source
            mst_nodes = set([src])
            mst_edges = []
            
            # Keep expanding the MST until all destinations are included
            while len(mst_nodes) < len(subgraph_nodes):
                min_edge = None
                min_cost = float('inf')
                
                # Find the minimum cost edge connecting MST to unvisited nodes
                for node in mst_nodes:
                    for neighbor in subgraph.neighbors(node):
                        if neighbor not in mst_nodes:
                            cost = distances.get((node, neighbor), float('inf'))
                            if cost < min_cost:
                                min_cost = cost
                                min_edge = (node, neighbor)
                
                if min_edge is None:
                    # Could not expand MST, break to fallback
                    break
                    
                mst_edges.append(min_edge)
                mst_nodes.add(min_edge[1])
            
            # Check if we were able to connect all destinations
            if len(mst_nodes) >= len(dsts) + 1:  # +1 because we include src
                # Successfully built a tree - route all partitions optimally
                tree = nx.DiGraph()
                tree.add_edges_from(mst_edges)
                
                # For each destination, find path in the tree structure
                # and use it for all partitions
                for dst in dsts:
                    if dst in tree:
                        # Find path from src to dst in the tree
                        try:
                            path = nx.shortest_path(tree, src, dst)
                        except nx.NetworkXNoPath:
                            # Fallback to direct path if needed
                            path = nx.dijkstra_path(h, src, dst, weight="cost")
                    else:
                        # Direct path if not in tree
                        path = nx.dijkstra_path(h, src, dst, weight="cost")
                    
                    # Route all partitions through the same path
                    for i in range(len(path) - 1):
                        s, t = path[i], path[i + 1]
                        for j in range(num_partitions):
                            bc_topology.append_dst_partition_path(dst, j, [s, t, G[s][t]])
                return bc_topology
        
        except Exception:
            # If MST construction fails for any reason, continue to fallback
            pass
        
        # Final fallback: use individual shortest paths
        for dst in dsts:
            path = nx.dijkstra_path(h, src, dst, weight="cost")
            for i in range(len(path) - 1):
                s, t = path[i], path[i + 1]
                for j in range(num_partitions):
                    bc_topology.append_dst_partition_path(dst, j, [s, t, G[s][t]])
        
        return bc_topology
    
    except Exception:
        # Ultimate fallback - this should almost never be reached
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
        except:
            raise ValueError("Could not construct broadcast topology")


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
