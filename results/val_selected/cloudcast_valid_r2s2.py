# EVOLVE-BLOCK-START
import json
import os
from typing import Dict, List

import networkx as nx
import pandas as pd


def search_algorithm(src, dsts, G, num_partitions):
    """
    Multi-commodity minimum cost broadcast tree construction.
    
    Approach:
    1. Creates a minimum cost broadcast tree that connects source to all destinations
    2. Routes all partitions along shared paths in the tree to maximize edge reuse
    3. This differs from simple path routing by constructing shared infrastructure 
       that reduces redundant edge usage across partitions
    
    The key insight is that since edge costs are paid once per distinct edge per partition,
    sharing edges among partitions (but not among destinations) minimizes total cost.
    """
    try:
        # Make a clean copy of the graph
        h = G.copy()
        h.remove_edges_from(list(h.in_edges(src)) + list(nx.selfloop_edges(h)))
        
        # Compute all shortest paths first - we'll use these as a baseline
        shortest_paths = {}
        for dst in dsts:
            try:
                path = nx.dijkstra_path(h, src, dst, weight="cost")
                shortest_paths[dst] = path
            except Exception:
                # If any path fails, fall back to simple routing
                return _simple_routing(src, dsts, G, num_partitions)
        
        # Create an undirected auxiliary graph with edge costs for MST computation
        # We'll compute an MST connecting source to all destinations
        aux_graph = nx.Graph()
        
        # Add all edges from the original graph with their cost as weight
        # Only add edges that are reachable from the source
        reachable_nodes = set([src])
        for dst in dsts:
            reachable_nodes.add(dst)
            # Collect all nodes in paths to restrict computation to relevant area
            for node in shortest_paths[dst]:
                reachable_nodes.add(node)
        
        # Filter edges to only include those in the reachable subgraph
        subgraph_edges = []
        for u, v, data in h.edges(data=True):
            if u in reachable_nodes and v in reachable_nodes:
                if 'cost' in data and data['cost'] is not None:
                    subgraph_edges.append((u, v, {'weight': data['cost']}))
        
        # Add edges to auxiliary graph
        aux_graph.add_edges_from(subgraph_edges)
        
        # Create a minimum spanning tree connecting all destinations to source
        # This finds the optimal shared infrastructure for broadcasting
        try:
            # Compute MST of the relevant portion
            mst_edges = list(nx.minimum_spanning_edges(aux_graph, algorithm='kruskal', data=False))
            
            # Build the broadcast tree from MST edges
            broadcast_tree = nx.Graph()
            broadcast_tree.add_edges_from(mst_edges)
            
            # Create topology using the MST approach
            bc_topology = BroadCastTopology(src, dsts, num_partitions)
            
            # Route each partition using paths in the broadcast tree
            for dst in dsts:
                if src != dst:
                    # Find path in MST from source to destination
                    try:
                        path = nx.shortest_path(broadcast_tree, src, dst)
                    except nx.NetworkXNoPath:
                        # Fallback to direct shortest path if MST connection fails
                        path = shortest_paths[dst]
                else:
                    path = [dst]
                
                # Route all partitions along this path
                for i in range(len(path) - 1):
                    u, v = path[i], path[i+1]
                    for j in range(num_partitions):
                        bc_topology.append_dst_partition_path(dst, j, [u, v, G[u][v]])
            
            return bc_topology
            
        except Exception:
            # If MST approach fails, fallback to simple approach
            pass
        
        # Default to simple routing if any step fails
        return _simple_routing(src, dsts, G, num_partitions)
            
    except Exception as e:
        # Last resort fallback
        return _simple_routing(src, dsts, G, num_partitions)


def _simple_routing(src, dsts, G, num_partitions):
    """Simple routing that replicates the current behavior"""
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
            # Skip destinations that can't be reached
            continue

    return bc_topology


def _optimized_routing(src, dsts, G, num_partitions, initial_paths):
    """More sophisticated routing that attempts to share paths"""
    bc_topology = BroadCastTopology(src, dsts, num_partitions)
    
    # For this implementation, let's maintain the same approach
    # but be more careful about structure to ensure consistency
    
    # Use the initially computed paths and make sure they are used consistently
    for dst in dsts:
        path = initial_paths[dst]
        for i in range(len(path) - 1):
            u, v = path[i], path[i+1]
            for j in range(num_partitions):
                bc_topology.append_dst_partition_path(dst, j, [u, v, G[u][v]])
                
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
