# EVOLVE-BLOCK-START
import json
import os
from typing import Dict, List

import networkx as nx
import pandas as pd


def search_algorithm(src, dsts, G, num_partitions):
    """
    Optimizes broadcast topology using Minimum Spanning Tree approach to identify 
    shared infrastructure paths that minimize total unique edges across all 
    destinations and partitions.
    """
    # Make a copy to avoid modifying the original graph
    h = G.copy()
    
    # Remove incoming edges to source and self-loops
    h.remove_edges_from(list(h.in_edges(src)) + list(nx.selfloop_edges(h)))
    
    # Create broadcast topology
    bc_topology = BroadCastTopology(src, dsts, num_partitions)
    
    try:
        if not dsts:
            return bc_topology
            
        if len(dsts) == 1:
            dst = dsts[0]
            if dst != src:
                try:
                    path = nx.dijkstra_path(h, src, dst, weight="cost")
                    for i in range(len(path) - 1):
                        u, v = path[i], path[i+1]
                        for j in range(num_partitions):
                            bc_topology.append_dst_partition_path(dst, j, [u, v, G[u][v]])
                except nx.NetworkXNoPath:
                    try:
                        path = nx.shortest_path(h, src, dst)
                        for i in range(len(path) - 1):
                            u, v = path[i], path[i+1]
                            for j in range(num_partitions):
                                bc_topology.append_dst_partition_path(dst, j, [u, v, G[u][v]])
                    except:
                        pass
            return bc_topology
        
        # Build Minimum Spanning Tree over source + all destinations to identify shared infrastructure
        all_nodes = [src] + dsts
        subgraph = h.subgraph(all_nodes)
        
        # Create undirected graph with weights based on cost for MST
        mst_graph = nx.Graph()
        for u, v, data in subgraph.edges(data=True):
            if 'cost' in data and data['cost'] is not None:
                mst_graph.add_edge(u, v, weight=data['cost'])
        
        # Find MST connecting source and all destinations
        try:
            mst = nx.minimum_spanning_tree(mst_graph)
        except Exception:
            # Fallback to individual paths if MST creation fails
            for dst in dsts:
                if dst == src:
                    continue
                try:
                    path = nx.dijkstra_path(h, src, dst, weight="cost")
                    for i in range(len(path) - 1):
                        u, v = path[i], path[i+1]
                        for j in range(num_partitions):
                            bc_topology.append_dst_partition_path(dst, j, [u, v, G[u][v]])
                except nx.NetworkXNoPath:
                    try:
                        path = nx.shortest_path(h, src, dst)
                        for i in range(len(path) - 1):
                            u, v = path[i], path[i+1]
                            for j in range(num_partitions):
                                bc_topology.append_dst_partition_path(dst, j, [u, v, G[u][v]])
                    except:
                        continue
            return bc_topology

        # For each destination, route all partitions along the path in MST from source
        # This creates a shared backbone infrastructure while ensuring all partitions 
        # traverse the same edges for each destination
        for dst in dsts:
            if dst == src:
                continue
            try:
                # Find path from source to destination in MST (guarantees shared infrastructure)
                mst_path = nx.shortest_path(mst, src, dst, weight='weight')
                
                # Route all partitions for this destination along same MST path
                # This minimizes the total unique edges used across all destinations
                for i in range(len(mst_path) - 1):
                    u, v = mst_path[i], mst_path[i+1]
                    # Use the original edge data (not MST edges) for accurate cost calculation
                    if u in h and v in h[u]:
                        edge_data = G[u][v]
                    elif v in h and u in h[v]:
                        edge_data = G[v][u]
                    else:
                        raise Exception(f"Edge ({u}, {v}) not found in original graph")
                    
                    for j in range(num_partitions):
                        bc_topology.append_dst_partition_path(dst, j, [u, v, edge_data])
                        
            except (nx.NetworkXNoPath, Exception):
                # Fallback to direct path if MST path fails
                try:
                    path = nx.dijkstra_path(h, src, dst, weight="cost")
                    for i in range(len(path) - 1):
                        u, v = path[i], path[i+1]
                        for j in range(num_partitions):
                            bc_topology.append_dst_partition_path(dst, j, [u, v, G[u][v]])
                except nx.NetworkXNoPath:
                    try:
                        path = nx.shortest_path(h, src, dst)
                        for i in range(len(path) - 1):
                            u, v = path[i], path[i+1]
                            for j in range(num_partitions):
                                bc_topology.append_dst_partition_path(dst, j, [u, v, G[u][v]])
                    except:
                        continue
                        
    except Exception:
        # Final fallback to individual shortest paths for each destination
        for dst in dsts:
            if dst == src:
                continue
            try:
                path = nx.dijkstra_path(h, src, dst, weight="cost")
                for i in range(len(path) - 1):
                    s, t = path[i], path[i + 1]
                    for j in range(num_partitions):
                        bc_topology.append_dst_partition_path(dst, j, [s, t, G[s][t]])
            except nx.NetworkXNoPath:
                try:
                    path = nx.shortest_path(h, src, dst)
                    for i in range(len(path) - 1):
                        s, t = path[i], path[i + 1]
                        for j in range(num_partitions):
                            bc_topology.append_dst_partition_path(dst, j, [s, t, G[s][t]])
                except:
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
