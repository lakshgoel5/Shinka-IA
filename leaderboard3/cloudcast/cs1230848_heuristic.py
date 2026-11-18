# EVOLVE-BLOCK-START
import json
import os
from typing import Dict, List

import networkx as nx
import pandas as pd
import heapq
from collections import defaultdict
import math


def search_algorithm(src, dsts, G, num_partitions):
    # Create a copy of the graph for manipulation
    h = G.copy()

    # Remove incoming edges to source and self-loops
    h.remove_edges_from(list(h.in_edges(src)) + list(nx.selfloop_edges(h)))

    # Create broadcast topology
    bc_topology = BroadCastTopology(src, dsts, num_partitions)

    # Detect if this is a mixed-cloud scenario
    src_provider = src.split(':')[0] if ':' in src else src
    is_mixed_cloud = False
    for dst in dsts:
        dst_provider = dst.split(':')[0] if ':' in dst else dst
        if dst_provider != src_provider:
            is_mixed_cloud = True
            break

    try:
        if is_mixed_cloud:
            # Use optimized multicast approach for mixed-cloud scenarios
            _build_multicast_tree(h, bc_topology, src, dsts, num_partitions, G)
        else:
            # Use optimized multicast approach for intra-cloud scenarios
            _build_multicast_tree(h, bc_topology, src, dsts, num_partitions, G)

    except Exception as e:
        # Fallback to simple shortest path approach if anything fails
        for dst in dsts:
            try:
                path = nx.dijkstra_path(h, src, dst, weight="cost")
            except nx.NetworkXNoPath:
                continue

            for j in range(num_partitions):
                for i in range(len(path) - 1):
                    u, v = path[i], path[i + 1]
                    bc_topology.append_dst_partition_path(dst, j, [u, v, G[u][v]])

    return bc_topology


def _build_multicast_tree(h, bc_topology, src, dsts, num_partitions, G):
    """Build multicast tree using Steiner-like approach for shared path optimization"""

    # Step 1: Identify candidate relay nodes (high-degree or central nodes)
    relay_candidates = _find_relay_candidates(h, src, dsts)

    # Step 2: Find optimal relay based on cost and connectivity
    optimal_relay = _select_best_relay(h, src, dsts, relay_candidates)

    # Step 3: Construct multicast paths through selected relay
    if optimal_relay and optimal_relay != src:
        # Build tree: src -> relay -> destinations
        _build_tree_via_relay(h, bc_topology, src, dsts, optimal_relay, num_partitions, G)
    else:
        # Fallback to simpler approach when no good relay found
        _build_simple_tree(h, bc_topology, src, dsts, num_partitions, G)

    # Validate topology
    valid = _validate_topology(bc_topology, dsts, num_partitions)
    if not valid:
        _fallback_to_simple_paths(h, bc_topology, src, dsts, G, num_partitions)


def _find_relay_candidates(h, src, dsts):
    """Find candidate relay nodes based on connectivity and centrality"""
    candidates = []

    # Include source and destinations as potential relays
    candidates.extend([src] + dsts)

    # Add high-degree nodes that might be good relays
    degrees = dict(h.degree())
    for node, degree in sorted(degrees.items(), key=lambda x: x[1], reverse=True):
        if degree > 1 and node not in candidates:
            candidates.append(node)

    return candidates[:10] if len(candidates) > 10 else candidates


def _select_best_relay(h, src, dsts, relay_candidates):
    """Select the best relay node that minimizes total transmission cost"""
    if not relay_candidates:
        return None

    best_relay = src
    min_total_cost = float('inf')

    for relay in relay_candidates:
        # Calculate total cost for paths from source to relay and then to all destinations
        total_cost = 0
        reachable = True

        try:
            # Cost from src to relay
            if relay != src:
                cost_to_relay = nx.dijkstra_path_length(h, src, relay, weight="cost")
                total_cost += cost_to_relay
            else:
                total_cost = 0

            # Cost from relay to each destination
            for dst in dsts:
                if relay != dst:
                    cost_to_dst = nx.dijkstra_path_length(h, relay, dst, weight="cost")
                    total_cost += cost_to_dst
                else:
                    # Same node, no additional cost
                    pass
        except (nx.NetworkXNoPath, nx.NetworkXError):
            reachable = False
            continue

        if reachable and total_cost < min_total_cost:
            min_total_cost = total_cost
            best_relay = relay

    return best_relay if best_relay != src else None


def _assign_partitions_to_supernodes(h, src, dsts, super_nodes, num_partitions, is_mixed_cloud):
    """Assign partitions to super-nodes for optimal sharing"""
    assignments = {}

    # Special case: if we have very few super-nodes or destinations
    if len(super_nodes) <= 1 or len(dsts) <= 1:
        for j in range(num_partitions):
            assignments[j] = dsts[j % len(dsts)] if dsts else src
        return assignments

    # More sophisticated assignment for better sharing
    # Create a cost matrix for each partition to each super-node
    costs = {}
    for j in range(num_partitions):
        for super_node in super_nodes:
            if super_node == src:
                # Direct assignment to super-node is 0 cost if src
                costs[(j, super_node)] = 0
            else:
                try:
                    cost = nx.dijkstra_path_length(h, src, super_node, weight="cost")
                    costs[(j, super_node)] = cost
                except (nx.NetworkXNoPath, nx.NetworkXError):
                    costs[(j, super_node)] = float('inf')

    # Greedy assignment that tries to balance load and cost
    super_node_loads = defaultdict(int)
    for j in range(num_partitions):
        # Find best super-node for this partition
        best_super_node = src
        min_cost = float('inf')

        # Consider different strategies based on cloud type
        if is_mixed_cloud:
            # For mixed-cloud, favor super-nodes closer to source or with more diversity
            for super_node in super_nodes:
                if super_node == src:
                    cost = 0
                else:
                    try:
                        cost = nx.dijkstra_path_length(h, src, super_node, weight="cost")
                    except (nx.NetworkXNoPath, nx.NetworkXError):
                        continue

                if cost < min_cost:
                    min_cost = cost
                    best_super_node = super_node

        else:
            # For intra-cloud, consider proximity to destination clusters
            # Choose best based on distance to the closest destination
            min_distance = float('inf')
            for super_node in super_nodes:
                try:
                    # Compute average distance to all destinations
                    avg_dist = sum(nx.dijkstra_path_length(h, super_node, dst, weight="cost")
                                 for dst in dsts if dst != super_node) / len(dsts) if dsts else 0
                    if avg_dist < min_distance:
                        min_distance = avg_dist
                        best_super_node = super_node
                except (nx.NetworkXNoPath, nx.NetworkXError):
                    continue

        # Add a bit of randomness to avoid deterministic bias for small datasets
        if best_super_node == src:
            # Prefer destinations for more balanced load
            best_super_node = dsts[j % len(dsts)] if dsts else src
        elif not best_super_node or best_super_node not in super_nodes:
            best_super_node = src

        assignments[j] = best_super_node
        super_node_loads[best_super_node] += 1

    # Adjust assignments to spread load
    if len(super_nodes) > 0 and len(dsts) > 0:
        # If some super-nodes are underutilized, reassign partitions
        for j in range(num_partitions):
            super_node = assignments[j]
            if super_node_loads[super_node] < num_partitions // len(super_nodes):
                # Reassign to a more loaded super-node if available
                if len(super_nodes) > 1:
                    for sn in super_nodes:
                        if super_node_loads[sn] > super_node_loads[super_node] and sn != super_node:
                            assignments[j] = sn
                            super_node_loads[super_node] -= 1
                            super_node_loads[sn] += 1
                            break

    return assignments


def _build_tree_via_relay(h, bc_topology, src, dsts, relay, num_partitions, G):
    """Build multicast tree via selected relay node"""

    # For each partition, assign to relay first, then to each destination
    # This allows sharing of the src->relay path among multiple partitions
    for j in range(num_partitions):
        # All partitions take the same path to the relay from source
        try:
            path_to_relay = nx.dijkstra_path(h, src, relay, weight="cost")
            for i in range(len(path_to_relay) - 1):
                u, v = path_to_relay[i], path_to_relay[i + 1]
                # Apply to all destinations for this partition
                for dst in dsts:
                    bc_topology.append_dst_partition_path(dst, j, [u, v, G[u][v]])
        except (nx.NetworkXNoPath, nx.NetworkXError):
            # Fallback to direct connection to relay if no path to relay
            for dst in dsts:
                bc_topology.append_dst_partition_path(dst, j, [src, relay, G[src][relay]])

        # Then, add paths from relay to each destination
        for dst in dsts:
            try:
                path_to_dst = nx.dijkstra_path(h, relay, dst, weight="cost")
                # Skip the first node since it's already covered by the src->relay path
                for i in range(len(path_to_dst) - 1):
                    u, v = path_to_dst[i], path_to_dst[i + 1]
                    bc_topology.append_dst_partition_path(dst, j, [u, v, G[u][v]])
            except (nx.NetworkXNoPath, nx.NetworkXError):
                # Fallback to direct connection from relay to dst
                bc_topology.append_dst_partition_path(dst, j, [relay, dst, G[relay][dst]])


def _build_simple_tree(h, bc_topology, src, dsts, num_partitions, G):
    """Fallback simple tree construction without relay"""
    # Create simple broadcast to all destinations
    for j in range(num_partitions):
        for dst in dsts:
            try:
                path = nx.dijkstra_path(h, src, dst, weight="cost")
                for i in range(len(path) - 1):
                    u, v = path[i], path[i + 1]
                    bc_topology.append_dst_partition_path(dst, j, [u, v, G[u][v]])
            except (nx.NetworkXNoPath, nx.NetworkXError):
                # Last resort: direct path
                bc_topology.append_dst_partition_path(dst, j, [src, dst, G[src][dst]])


def _add_path_to_topology(topology, dst, partition, path, G):
    """Add path segments to topology"""
    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        topology.append_dst_partition_path(dst, partition, [u, v, G[u][v]])


def _validate_topology(topology, dsts, num_partitions):
    """Check if all required paths exist in the topology"""
    for dst in dsts:
        for j in range(num_partitions):
            if topology.paths[dst][str(j)] is None:
                return False
    return True


def _fallback_to_simple_paths(h, bc_topology, src, dsts, G, num_partitions):
    """Fallback to basic shortest path routing if anything went wrong"""
    for dst in dsts:
        try:
            path = nx.dijkstra_path(h, src, dst, weight="cost")
            for i in range(len(path) - 1):
                s, t = path[i], path[i + 1]
                for j in range(num_partitions):
                    bc_topology.append_dst_partition_path(dst, j, [s, t, G[s][t]])
        except nx.NetworkXNoPath:
            for j in range(num_partitions):
                bc_topology.append_dst_partition_path(dst, j, [src, dst, G[src][dst]])


def _build_intracloud_topology_current(h, bc_topology, src, dsts, num_partitions, G):
    """Build optimized topology for intra-cloud scenarios using current program's logic"""

    # Find a good "hub" region that minimizes total cost to all destinations
    hub_candidates = [src] + dsts
    best_hub = src
    min_total_cost = float('inf')

    # Try different hubs and pick the best one
    for candidate_hub in hub_candidates:
        total_cost = 0
        for dst in dsts:
            try:
                cost = nx.dijkstra_path_length(h, candidate_hub, dst, weight="cost")
                total_cost += cost
            except nx.NetworkXNoPath:
                total_cost += float('inf')  # Penalize unreachable destinations

        if total_cost < min_total_cost:
            min_total_cost = total_cost
            best_hub = candidate_hub

    # Assign partitions to share prefixes effectively
    # Create a path from each partition to each destination through the best hub
    for j in range(num_partitions):
        for dst in dsts:
            try:
                # Path: src -> hub -> dst (shared prefix optimization)
                if best_hub == src:
                    # Direct path to destination
                    path = nx.dijkstra_path(h, src, dst, weight="cost")
                elif best_hub == dst:
                    # Direct path from source to hub is enough for this partition
                    path = nx.dijkstra_path(h, src, dst, weight="cost")
                else:
                    # Path from src to hub, then hub to dst
                    path_to_hub = nx.dijkstra_path(h, src, best_hub, weight="cost")
                    path_to_dst = nx.dijkstra_path(h, best_hub, dst, weight="cost")
                    # Merge paths: exclude duplicate hub node
                    path = path_to_hub[:-1] + path_to_dst

                # Add path segments to topology
                for i in range(len(path) - 1):
                    u, v = path[i], path[i + 1]
                    bc_topology.append_dst_partition_path(dst, j, [u, v, G[u][v]])

            except nx.NetworkXNoPath:
                # Fallback path if no connection exists
                try:
                    path = nx.dijkstra_path(h, src, dst, weight="cost")
                    for i in range(len(path) - 1):
                        u, v = path[i], path[i + 1]
                        bc_topology.append_dst_partition_path(dst, j, [u, v, G[u][v]])
                except nx.NetworkXNoPath:
                    # Last resort: direct connection
                    bc_topology.append_dst_partition_path(dst, j, [src, dst, G[src][dst]])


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