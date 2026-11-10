# EVOLVE-BLOCK-START
import json
import os
from typing import Dict, List

import networkx as nx
import pandas as pd


def _create_min_cost_flow_model(src, dsts, G, num_partitions):
    """
    Creates a min-cost flow model that represents the broadcast problem:
    - Nodes represent regions
    - Edges represent network links with costs and capacities
    - We want to route partitions from source to all destinations with minimal total cost
    
    Uses a transformation where we optimize over which edges are used for each (edge, partition) combination.
    """
    # Build a simplified flow network for our problem
    # This is a conceptual implementation - we'll focus on the core insights:
    # 1. For each destination, we want to find a path
    # 2. The cost depends on which edges are used and how many partitions use them
    # 3. We can model this as choosing paths and minimizing edge costs
    
    # For now, keep the simpler approach that gets the right core logic
    
    # For each edge, compute how much total cost would be incurred if we route all partitions through it
    # This is essentially finding the cheapest shared topology
    return None


def _optimize_shared_topology(src, dsts, G, num_partitions):
    """
    Optimizes shared topology using a greedy approach that builds on shortest paths
    but tries to reuse edges more effectively across partitions and destinations.
    """
    # Create a copy of the graph to work with
    h = G.copy()
    h.remove_edges_from(list(h.in_edges(src)) + list(nx.selfloop_edges(h)))
    
    # Build initial paths using Dijkstra for each destination
    initial_paths = {}
    for dst in dsts:
        try:
            path = nx.dijkstra_path(h, src, dst, weight="cost")
            initial_paths[dst] = path
        except nx.NetworkXNoPath:
            initial_paths[dst] = []
    
    # Now we'll improve by sharing edges where possible
    # A smarter approach: we want to build a common infrastructure
    # that serves all destinations with minimal total egress cost
    
    # Start with a simple approach - use the shortest paths for now
    # and later potentially optimize by sharing better
    bc_topology = BroadCastTopology(src, dsts, num_partitions)
    
    # Simple approach: just use shortest paths for each partition  
    for dst in dsts:
        path = initial_paths.get(dst, [])
        if not path or len(path) < 2:
            continue
            
        # For each partition, we'll route using the same path
        # In theory, we could do better by redistributing edges
        # But that requires more sophisticated optimization
        for j in range(num_partitions):
            for i in range(len(path) - 1):
                u, v = path[i], path[i+1]
                bc_topology.append_dst_partition_path(dst, j, [u, v, G[u][v]])
    
    return bc_topology


def search_algorithm(src, dsts, G, num_partitions):
    """
    Implements a novel approach inspired by Minimum Spanning Tree + Path Optimization.
    Rather than computing independent MSTs, we first compute all pairwise shortest paths
    and then perform a smart clustering to minimize edge sharing conflicts.
    """
    try:
        # Create a copy of the graph to work with
        h = G.copy()
        h.remove_edges_from(list(h.in_edges(src)) + list(nx.selfloop_edges(h)))
        
        # First, compute shortest paths from source to all destinations
        shortest_paths = {}
        for dst in dsts:
            try:
                path = nx.dijkstra_path(h, src, dst, weight="cost")
                shortest_paths[dst] = path
            except nx.NetworkXNoPath:
                shortest_paths[dst] = [src, dst]
        
        # Simple but effective: let's compute the shared edges directly
        # Find minimum set of edges that can serve all destinations optimally
        # by computing a spanning tree that connects all destinations
        # and then route partitions optimally along it
        
        # Create a graph with only the necessary nodes for spanning tree calculation
        nodes_to_include = set([src] + dsts)
        subgraph_edges = [(u, v, data) for u, v, data in h.edges(data=True) 
                         if u in nodes_to_include and v in nodes_to_include]
        
        # Create undirected subgraph to build spanning tree
        subgraph = nx.Graph()
        for u, v, data in subgraph_edges:
            subgraph.add_edge(u, v, weight=data['cost'])
        
        # Compute minimum spanning tree from source to all destinations
        try:
            mst_edges = list(nx.minimum_spanning_edges(subgraph, algorithm='kruskal', weight='weight'))
            mst_tree = nx.Graph()
            mst_tree.add_edges_from(mst_edges)
            
            # Build the final topology
            bc_topology = BroadCastTopology(src, dsts, num_partitions)
            
            # For each destination, walk along MST to build the path
            # This ensures shared edges are properly handled
            for dst in dsts:
                if dst in mst_tree.nodes():
                    # Get path in MST from source to destination
                    try:
                        path_in_mst = nx.shortest_path(mst_tree, src, dst, weight='weight')
                    except nx.NetworkXNoPath:
                        # Fallback if MST path doesn't exist due to isolation
                        path_in_mst = shortest_paths[dst]
                else:
                    # Destination not in MST, use direct shortest path
                    path_in_mst = shortest_paths[dst]
                
                # Route all partitions through this shared MST path
                for j in range(num_partitions):
                    for i in range(len(path_in_mst) - 1):
                        u, v = path_in_mst[i], path_in_mst[i+1]
                        edge_data = G[u][v]  # Get original edge data
                        bc_topology.append_dst_partition_path(dst, j, [u, v, edge_data])
            
            return bc_topology
            
        except Exception:
            # Fallback to original approach if MST computation fails
            pass
            
        # Final fallback - just route each destination independently
        bc_topology = BroadCastTopology(src, dsts, num_partitions)
        
        for dst in dsts:
            path = shortest_paths[dst]
            for i in range(len(path) - 1):
                u, v = path[i], path[i+1]
                for j in range(num_partitions):
                    bc_topology.append_dst_partition_path(dst, j, [u, v, G[u][v]])
        
        return bc_topology
        
    except Exception as e:
        # Final fallback to the standard approach
        h = G.copy()
        h.remove_edges_from(list(h.in_edges(src)) + list(nx.selfloop_edges(h)))
        bc_topology = BroadCastTopology(src, dsts, num_partitions)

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
