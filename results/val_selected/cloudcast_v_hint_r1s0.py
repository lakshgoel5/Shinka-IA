# EVOLVE-BLOCK-START
import json
import os
from typing import Dict, List

import networkx as nx
import pandas as pd
from itertools import combinations


def search_algorithm(src, dsts, G, num_partitions):
    """
    Find shared broadcast topology using a greedy Minimum Spanning Tree approach.
    Construct a shared backbone that minimizes total unique edges by building
    a minimal spanning tree over source and destinations, then routing all 
    partitions along this structure for maximum edge reuse.
    """
    try:
        # Create a copy to avoid modifying the original graph
        h = G.copy()
        
        # Remove incoming edges to source and self-loops
        h.remove_edges_from(list(h.in_edges(src)) + list(nx.selfloop_edges(h)))
        
        # If no destinations, return empty topology
        if not dsts:
            return BroadCastTopology(src, dsts, num_partitions)
        
        # Build a simplified MST focusing on essential connections
        mst_nodes = set([src] + dsts)
        
        # More efficient MST construction - only add edges that exist
        mst_graph = nx.Graph()
        mst_graph.add_nodes_from(mst_nodes)
        
        # Add edges with appropriate weights directly from original graph
        edges_added = set()
        for u in mst_nodes:
            for v in mst_nodes:
                if u != v and (u, v) not in edges_added and (v, u) not in edges_added:
                    if u in h and v in h[u]:
                        mst_graph.add_edge(u, v, weight=h[u][v]["cost"])
                        edges_added.add((u, v))
                    elif v in h and u in h[v]:
                        mst_graph.add_edge(u, v, weight=h[v][u]["cost"])
                        edges_added.add((u, v))
        
        # Compute minimum spanning tree
        if len(mst_graph.edges()) > 0:
            mst = nx.minimum_spanning_tree(mst_graph)
        else:
            # If no edges available, fall back to individual paths
            raise nx.NetworkXError("No valid MST edges")
        
        # Create broadcast topology using the MST backbone
        bc_topology = BroadCastTopology(src, dsts, num_partitions)
        
        # For each destination, route all partitions along the MST path
        for dst in dsts:
            try:
                # Find the path from source to destination in MST
                mst_path = nx.shortest_path(mst, src, dst, weight='weight')
                
                # Route all partitions using the same edge sequence
                if len(mst_path) > 1:
                    for i in range(len(mst_path) - 1):
                        u, v = mst_path[i], mst_path[i+1]
                        
                        # Get edge data from original graph, handling both directions
                        if u in h and v in h[u]:
                            edge_data = h[u][v]
                        elif v in h and u in h[v]:
                            edge_data = h[v][u]
                        else:
                            # This shouldn't happen with valid MST construction
                            edge_data = G[u][v]
                        
                        # All partitions for this destination take the same path
                        for j in range(num_partitions):
                            bc_topology.append_dst_partition_path(dst, j, [u, v, edge_data])
                else:
                    # Single hop - fallback to shortest path
                    raise nx.NetworkXError("Single hop path detected")
                        
            except Exception:
                # Fallback to direct shortest path if MST path fails
                try:
                    path = nx.dijkstra_path(h, src, dst, weight="cost")
                    for i in range(len(path) - 1):
                        u, v = path[i], path[i+1]
                        for j in range(num_partitions):
                            bc_topology.append_dst_partition_path(dst, j, [u, v, G[u][v]])
                except Exception:
                    # If even that fails, continue to next destination
                    continue
        
        return bc_topology
        
    except Exception:
        # Final fallback to per-destination shortest paths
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
            # Last resort - return valid but empty topology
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
    
    return G


# EVOLVE-BLOCK-END


# Helper functions that won't be evolved
def create_broadcast_topology(src: str, dsts: List[str], num_partitions: int = 4):
    """Create a broadcast topology instance"""
    return BroadCastTopology(src, dsts, num_partitions)


def run_search_algorithm(src: str, dsts: List[str], G, num_partitions: int):
    """Run the search algorithm and return the topology"""
    return search_algorithm(src, dsts, G, num_partitions)
