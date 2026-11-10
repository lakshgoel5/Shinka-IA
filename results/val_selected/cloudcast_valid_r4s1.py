# EVOLVE-BLOCK-START
import json
import os
from typing import Dict, List

import networkx as nx
import pandas as pd


def search_algorithm(src, dsts, G, num_partitions):
    """
    Find optimal broadcast topology using minimum spanning tree approach.
    This computes a shared minimum cost path structure connecting source to 
    all destinations, then routes all partitions along this shared infrastructure
    to maximize edge reuse and minimize total egress cost.
    """
    # Make a working copy of the graph
    h = G.copy()
    h.remove_edges_from(list(h.in_edges(src)) + list(nx.selfloop_edges(h)))
    
    try:
        # Special case: no destinations
        if len(dsts) == 0:
            return BroadCastTopology(src, dsts, num_partitions)
        
        # Try to compute a shared infrastructure using MST approach
        # First, check connectivity to all destinations
        undirected_h = h.to_undirected()
        
        # Get all nodes reachable from source
        try:
            reachable = set(nx.single_source_shortest_path_length(undirected_h, src).keys())
        except:
            # If we can't compute reachability, fall back to standard approach
            raise Exception("Cannot determine reachability")
        
        # Filter destinations that are reachable
        reachable_dsts = [dst for dst in dsts if dst in reachable]
        
        if not reachable_dsts:
            # No reachable destinations - use baseline approach
            raise Exception("No reachable destinations")
        
        # Create a subgraph with source and all reachable destinations
        subgraph_nodes = set([src]) | set(reachable_dsts)
        subgraph = undirected_h.subgraph(subgraph_nodes)
        
        # Compute minimum spanning tree of this subgraph
        mst = nx.minimum_spanning_tree(subgraph, weight="cost")
        
        # Build topology using the MST
        bc_topology = BroadCastTopology(src, dsts, num_partitions)
        
        # For each destination, route all partitions along the MST path
        for dst in dsts:
            try:
                # Find path from source to destination in MST
                if dst in mst.nodes():
                    path = nx.shortest_path(mst, src, dst, weight="cost")
                    
                    # Route all partitions for this destination along the shared path
                    for i in range(len(path) - 1):
                        u, v = path[i], path[i + 1]
                        for j in range(num_partitions):
                            bc_topology.append_dst_partition_path(dst, j, [u, v, G[u][v]])
                else:
                    # Fallback if destination not in MST (shouldn't happen in ideal case)
                    raise Exception("Destination not in MST")
            except Exception:
                # Fallback to standard shortest path approach for this destination
                try:
                    path = nx.dijkstra_path(h, src, dst, weight="cost")
                except (nx.NetworkXNoPath, nx.NodeNotFound):
                    try:
                        path = nx.shortest_path(h, src, dst, weight="cost")
                    except (nx.NetworkXNoPath, nx.NodeNotFound):
                        path = nx.shortest_path(h, src, dst)
                
                for i in range(len(path) - 1):
                    s, t = path[i], path[i + 1]
                    for j in range(num_partitions):
                        bc_topology.append_dst_partition_path(dst, j, [s, t, G[s][t]])
        
        return bc_topology
        
    except Exception:
        # Fallback to baseline approach if MST method fails
        bc_topology = BroadCastTopology(src, dsts, num_partitions)
        for dst in dsts:
            try:
                path = nx.dijkstra_path(h, src, dst, weight="cost")
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                try:
                    path = nx.shortest_path(h, src, dst, weight="cost")
                except (nx.NetworkXNoPath, nx.NodeNotFound):
                    path = nx.shortest_path(h, src, dst)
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
