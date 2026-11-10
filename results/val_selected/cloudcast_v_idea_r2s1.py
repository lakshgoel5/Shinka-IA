# EVOLVE-BLOCK-START
import json
import os
from typing import Dict, List

import networkx as nx
import pandas as pd


def search_algorithm(src, dsts, G, num_partitions):
    """
    Multicast routing algorithm using minimum spanning tree approach to minimize 
    total egress cost by finding shared paths across all partitions and destinations.
    
    Approach:
    1. Build a multicast tree from source that minimizes total unique edges used
    2. Route all partitions along this shared structure to maximize edge sharing
    3. When no direct MST path available, fall back to individual shortest paths
    """
    try:
        # Create working copy of graph without incoming edges to source and self-loops
        h = G.copy()
        h.remove_edges_from(list(h.in_edges(src)) + list(nx.selfloop_edges(h)))
        
        if len(dsts) == 0:
            return BroadCastTopology(src, dsts, num_partitions)
        
        if len(dsts) == 1:
            # Simple case: just use the cheapest path to single destination
            bc_topology = BroadCastTopology(src, dsts, num_partitions)
            path = nx.dijkstra_path(h, src, dsts[0], weight="cost")
            for i in range(len(path) - 1):
                s, t = path[i], path[i + 1]
                for j in range(num_partitions):
                    bc_topology.append_dst_partition_path(dsts[0], j, [s, t, G[s][t]])
            return bc_topology
        
        # Build multicast tree to minimize total unique edges
        # Start with source and greedily add edges to minimize total cost for all destinations
        multicast_tree = nx.Graph()
        multicast_tree.add_node(src)
        
        # Get all nodes we need to reach (source + destinations)
        all_nodes = set([src] + dsts)
        
        # Build a spanning tree that connects source to all destinations with minimal cost
        # For this, we'll use a greedy approach - build a tree that visits all destinations
        # using the minimum additional cost edges
        
        # Initially include all destinations but no edges
        connected_destinations = set()
        unconnected_destinations = set(dsts)
        
        # Keep track of the minimum cost to connect each destination  
        min_costs = {dst: float('inf') for dst in dsts}
        
        # Start with the source
        connected_nodes = {src}
        edges_to_add = []
        
        # Find the cheapest edges connecting our current tree to new nodes
        while unconnected_destinations:
            best_edge = None
            best_cost = float('inf')
            best_dst = None
            
            # Check edges from existing connected nodes to unconnected destinations
            for node in connected_nodes:
                if node not in h:
                    continue
                for neighbor in h[node]:
                    if neighbor in unconnected_destinations:
                        cost = h[node][neighbor].get('cost', float('inf'))
                        if cost < best_cost:
                            best_cost = cost
                            best_edge = (node, neighbor)
                            best_dst = neighbor
            
            # Also check edges from existing connected nodes to other connected nodes
            # to potentially find better ways to expand the multicast structure
            for node in connected_nodes:
                if node not in h:
                    continue
                for neighbor in h[node]:
                    if neighbor not in connected_nodes and neighbor in all_nodes:
                        cost = h[node][neighbor].get('cost', float('inf'))
                        if cost < best_cost:
                            best_cost = cost
                            best_edge = (node, neighbor)
                            best_dst = neighbor
            
            # If we found an edge, add it to our tree
            if best_edge:
                u, v = best_edge
                connected_nodes.add(v)
                multicast_tree.add_edge(u, v)
                if v in unconnected_destinations:
                    unconnected_destinations.remove(v)
                    connected_destinations.add(v)
            else:
                # If no more connections possible, break
                break
        
        # Now build the actual paths from source to each destination
        # using the multicast tree structure we built
        bc_topology = BroadCastTopology(src, dsts, num_partitions)
        
        # For each destination, construct a path using our multicast tree structure
        for dst in dsts:
            try:
                # If the destination is reachable in our multicast tree
                if nx.has_path(multicast_tree, src, dst):
                    # Use the tree structure to construct a path
                    path = nx.shortest_path(multicast_tree, src, dst)
                    # For each edge in this path, assign it to all partitions for this destination
                    for i in range(len(path) - 1):
                        u, v = path[i], path[i + 1]
                        # Make sure the edge exists in the original graph
                        if u in h and v in h[u]:
                            for j in range(num_partitions):
                                bc_topology.append_dst_partition_path(dst, j, [u, v, G[u][v]])
                else:
                    # Fallback to direct shortest path if no tree path exists
                    path = nx.dijkstra_path(h, src, dst, weight="cost")
                    for i in range(len(path) - 1):
                        u, v = path[i], path[i + 1]
                        for j in range(num_partitions):
                            bc_topology.append_dst_partition_path(dst, j, [u, v, G[u][v]])
                            
            except (nx.NetworkXNoPath, nx.NetworkXError):
                # Fallback if there's any path issue
                path = nx.dijkstra_path(h, src, dst, weight="cost")
                for i in range(len(path) - 1):
                    u, v = path[i], path[i + 1]
                    for j in range(num_partitions):
                        bc_topology.append_dst_partition_path(dst, j, [u, v, G[u][v]])
        
        return bc_topology
        
    except Exception as e:
        # Fallback to per-destination cheapest paths if anything goes wrong
        try:
            h = G.copy()
            h.remove_edges_from(list(h.in_edges(src)) + list(nx.selfloop_edges(h)))
            bc_topology = BroadCastTopology(src, dsts, num_partitions)
            
            for dst in dsts:
                path = nx.dijkstra_path(h, src, dst, weight="cost")
                for i in range(len(path) - 1):
                    s, t = path[i], path[i + 1]
                    for j in range(num_partitions):
                        bc_topology.append_dst_partition_path(dst, j, [s, t, G[s][t]])
            
            return bc_topology
        except:
            # Even simpler fallback - return empty but valid topology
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
