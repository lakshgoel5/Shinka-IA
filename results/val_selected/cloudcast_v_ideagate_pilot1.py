# EVOLVE-BLOCK-START
import json
import os
from typing import Dict, List

import networkx as nx
import pandas as pd


def search_algorithm(src, dsts, G, num_partitions):
    """
    Finds a minimum cost Steiner tree connecting source to all destinations,
    then assigns paths to all partitions to minimize total unique edges used.
    
    This approach constructs a multicast tree that optimally shares edges
    across all destinations, since each unique edge is only charged once 
    regardless of how many partitions use it.
    """
    try:
        # Create a copy of the graph for manipulation
        h = G.copy()
        
        # Remove incoming edges to source and self-loops
        h.remove_edges_from(list(h.in_edges(src)) + list(nx.selfloop_edges(h)))
        
        # Create a complete graph with source and destinations for Steiner tree
        steiner_graph = nx.Graph()
        
        # Add all nodes (source + destinations)
        steiner_nodes = [src] + dsts
        steiner_graph.add_nodes_from(steiner_nodes)
        
        # Add edges with costs between all pairs of nodes
        for i, u in enumerate(steiner_nodes):
            for v in steiner_nodes[i+1:]:
                try:
                    # Find shortest path in original graph
                    path = nx.dijkstra_path(h, u, v, weight="cost")
                    # Calculate total cost of this path
                    path_cost = sum(G[path[k]][path[k+1]]['cost'] 
                                  for k in range(len(path)-1))
                    steiner_graph.add_edge(u, v, weight=path_cost, path=path)
                except nx.NetworkXNoPath:
                    # Skip if no path exists (shouldn't happen in valid networks)
                    pass
        
        # Build minimum spanning tree using Kruskal's algorithm for Steiner tree
        mst_edges = list(nx.minimum_spanning_edges(steiner_graph, weight='weight'))
        
        # Convert MST to tree structure for routing
        mst_tree = nx.Graph()
        mst_tree.add_edges_from(mst_edges)
        
        # Now we have our multicast tree - assign paths from source to each destination
        bc_topology = BroadCastTopology(src, dsts, num_partitions)
        
        # For each destination, extract path from source in the MST and route all partitions
        # over this shared path to minimize edge usage
        for dst in dsts:
            # Get the path in MST from source to destination
            try:
                path_in_mst = nx.shortest_path(mst_tree, src, dst)
                # Reconstruct actual edges from the original graph
                for i in range(len(path_in_mst) - 1):
                    u, v = path_in_mst[i], path_in_mst[i+1]
                    # Find the actual edge in original graph
                    if u in G and v in G[u]:
                        edge_data = G[u][v]
                        # Assign this edge to all partitions for this destination
                        for j in range(num_partitions):
                            bc_topology.append_dst_partition_path(dst, j, [u, v, edge_data])
                    else:
                        # Fallback to direct edge if needed
                        bc_topology.append_dst_partition_path(dst, 0, [src, dst, G[src][dst]])
                        for j in range(1, num_partitions):
                            bc_topology.append_dst_partition_path(dst, j, [src, dst, G[src][dst]])
            except nx.NetworkXNoPath:
                # If no path exists in MST, fall back to direct path
                try:
                    path = nx.dijkstra_path(h, src, dst, weight="cost")
                    for i in range(len(path) - 1):
                        s, t = path[i], path[i + 1]
                        for j in range(num_partitions):
                            bc_topology.append_dst_partition_path(dst, j, [s, t, G[s][t]])
                except nx.NetworkXNoPath:
                    # Final fallback to direct connection
                    bc_topology.append_dst_partition_path(dst, 0, [src, dst, G[src][dst]])
                    for j in range(1, num_partitions):
                        bc_topology.append_dst_partition_path(dst, j, [src, dst, G[src][dst]])
        
        return bc_topology
        
    except Exception as e:
        # Fallback to simple approach if anything fails
        print(f"Search algorithm failed with error: {e}")
        h = G.copy()
        h.remove_edges_from(list(h.in_edges(src)) + list(nx.selfloop_edges(h)))
        bc_topology = BroadCastTopology(src, dsts, num_partitions)

        for dst in dsts:
            try:
                path = nx.dijkstra_path(h, src, dst, weight="cost")
                for i in range(len(path) - 1):
                    s, t = path[i], path[i + 1]
                    for j in range(num_partitions):
                        bc_topology.append_dst_partition_path(dst, j, [s, t, G[s][t]])
            except Exception:
                # Even simpler fallback
                bc_topology.append_dst_partition_path(dst, 0, [src, dst, G[src][dst]])
                for j in range(1, num_partitions):
                    bc_topology.append_dst_partition_path(dst, j, [src, dst, G[src][dst]])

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
