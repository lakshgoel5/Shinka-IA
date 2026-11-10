# EVOLVE-BLOCK-START
import json
import os
from typing import Dict, List

import networkx as nx
import pandas as pd


def search_algorithm(src, dsts, G, num_partitions):
    """
    Find shared broadcast topology that minimizes total egress cost.
    Uses a greedy Steiner tree approach: builds minimum spanning tree of 
    destinations plus source, then expands to full routing paths.
    """
    # Create working copy of graph
    h = G.copy()
    h.remove_edges_from(list(h.in_edges(src)) + list(nx.selfloop_edges(h)))
    
    # Build broadcast topology
    bc_topology = BroadCastTopology(src, dsts, num_partitions)
    
    try:
        # Handle edge cases
        if len(dsts) <= 1:
            for dst in dsts:
                path = nx.dijkstra_path(h, src, dst, weight="cost")
                for i in range(len(path) - 1):
                    s, t = path[i], path[i + 1]
                    for j in range(num_partitions):
                        bc_topology.append_dst_partition_path(dst, j, [s, t, G[s][t]])
            return bc_topology
        
        # Build a minimal shared infrastructure graph that includes:
        # - All destinations 
        # - Source
        # - All necessary intermediate nodes based on shortest paths
        infra_graph = nx.Graph()
        infra_graph.add_node(src)
        infra_graph.add_nodes_from(dsts)
        
        # Compute pairwise shortest path lengths for infrastructure building
        all_pairs_distances = dict(nx.all_pairs_dijkstra_path_length(h, weight="cost"))
        
        # Connect all destinations via a minimum spanning tree on their pairwise distances
        # This creates shared infrastructure that minimizes redundant connections
        complete_graph = nx.Graph()
        complete_graph.add_nodes_from([src] + dsts)
        
        # Add edges with costs being shortest path distances
        for i, u in enumerate([src] + dsts):
            for j, v in enumerate([src] + dsts):
                if i < j:
                    try:
                        cost = all_pairs_distances[u][v]
                        complete_graph.add_edge(u, v, weight=cost)
                    except KeyError:
                        # Skip unreachable pairs - should be rare but possible
                        continue
        
        # Create MST of this complete graph to form the shared core
        mst = nx.minimum_spanning_tree(complete_graph)
        
        # For each destination, construct its path in the original graph
        # using the MST structure to guide where to go through shared links
        all_shared_edges = set()  # Track what edges will be used by partitions
        
        # Create a mapping of paths in original graph to ensure we don't duplicate
        destination_paths = {}
        
        for dst in dsts:
            # First get the path from source to destination in MST
            try:
                mst_path = nx.shortest_path(mst, src, dst, weight='weight')
                if len(mst_path) < 2:
                    continue
                    
                # Now convert that MST path to real graph paths
                real_path_edges = []
                for i in range(len(mst_path) - 1):
                    u, v = mst_path[i], mst_path[i+1]
                    try:
                        # Get the actual path between these nodes in the real network
                        path_in_real = nx.dijkstra_path(h, u, v, weight="cost")
                        # Convert to edge list
                        for j in range(len(path_in_real) - 1):
                            edge = (path_in_real[j], path_in_real[j+1])
                            real_path_edges.append(edge)
                    except nx.NetworkXNoPath:
                        # If no path exists, we can't route this destination
                        continue
                
                destination_paths[dst] = real_path_edges
                
                # Add edges to our shared list
                for edge in real_path_edges:
                    all_shared_edges.add(tuple(sorted(edge)))
                    
            except nx.NetworkXNoPath:
                # Direct fallback for unreachable destinations
                destination_paths[dst] = []
        
        # Now route all partitions using the shared paths
        # Each destination gets the same shared path for all partitions
        for dst in dsts:
            if dst not in destination_paths:
                # Fallback to single shortest path for this destination
                path = nx.dijkstra_path(h, src, dst, weight="cost")
                real_path_edges = [(path[i], path[i+1]) for i in range(len(path)-1)]
                destination_paths[dst] = real_path_edges
                
            for edge in destination_paths[dst]:
                u, v = edge
                if u in G and v in G[u]:  # Check if edge exists in original graph
                    edge_data = G[u][v]
                    for j in range(num_partitions):
                        bc_topology.append_dst_partition_path(dst, j, [u, v, edge_data])
        
    except Exception as e:
        # Debugging - print exception to understand failures
        # Final fallback to baseline approach
        for dst in dsts:
            path = nx.dijkstra_path(h, src, dst, weight="cost")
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
