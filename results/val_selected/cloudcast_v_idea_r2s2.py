# EVOLVE-BLOCK-START
import json
import os
from typing import Dict, List

import networkx as nx
import pandas as pd


def search_algorithm(src, dsts, G, num_partitions):
    """
    Advanced approach using Minimum Spanning Tree (MST) to find shared paths across destinations.
    For each destination, routes all partitions along the same path to maximize edge reuse.
    First builds an MST connecting source to all destinations to minimize total network traversal.
    Then assigns all partitions for each destination to follow the path from MST to that destination.
    
    Key innovation: Rather than computing separate shortest paths for each destination,
    this approach constructs a multicast-like topology where shared edges between destinations
    are exploited to reduce overall egress costs. The MST provides a global optimization
    that respects both the source and all destination requirements.
    
    This can dramatically reduce egress costs compared to independent paths for each destination,
    especially when destinations are geographically or network-topologically close.
    """
    try:
        # Create a working copy of the graph without inbound edges to source
        h = G.copy()
        h.remove_edges_from(list(h.in_edges(src)) + list(nx.selfloop_edges(h)))
        
        # If we have very few destinations, just use baseline approach
        if len(dsts) <= 1:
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
            
        # Build a subgraph with source and all destinations for MST computation
        subgraph_nodes = set([src] + dsts)
        subgraph = h.subgraph(subgraph_nodes)
        
        # Create a new graph for MST calculation using original costs
        mst_graph = nx.Graph()
        
        # Add all edges in the subgraph with their cost as weight
        for u, v, data in subgraph.edges(data=True):
            if 'cost' in data and data['cost'] is not None:
                mst_graph.add_edge(u, v, weight=data['cost'])
        
        # Compute minimum spanning tree (MST) of destinations from source
        try:
            mst = nx.minimum_spanning_tree(mst_graph)
        except Exception:
            # Fallback to simple baseline if MST computation fails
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
        
        # Build broadcast topology: route all partitions for each destination along
        # the unique path from source to that destination in the MST
        bc_topology = BroadCastTopology(src, dsts, num_partitions)
        
        # For each destination, reconstruct the path from source using MST edges
        for dst in dsts:
            try:
                # Get path from source to destination using the MST structure
                path = nx.shortest_path(mst, src, dst, weight='weight')
                
                # Route each partition along the same path
                for i in range(len(path) - 1):
                    u, v = path[i], path[i + 1]
                    for j in range(num_partitions):
                        bc_topology.append_dst_partition_path(dst, j, [u, v, G[u][v]])
                        
            except (nx.NetworkXNoPath, Exception):
                # Fallback to regular shortest path if MST path doesn't work
                try:
                    path = nx.dijkstra_path(h, src, dst, weight="cost")
                    for i in range(len(path) - 1):
                        s, t = path[i], path[i + 1]
                        for j in range(num_partitions):
                            bc_topology.append_dst_partition_path(dst, j, [s, t, G[s][t]])
                except nx.NetworkXNoPath:
                    # If no valid path even for fallback, continue without this destination
                    continue
                    
        return bc_topology
    
    except Exception as e:
        # Final fallback to baseline approach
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
