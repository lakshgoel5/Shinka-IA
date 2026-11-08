"""Topology validation, copied unchanged from SkyDiscover's cloudcast evaluator (Apache-2.0)."""


def validate_broadcast_topology(bc_t, source_node, terminal_nodes, num_partitions, G):
    """
    Validate that the broadcast topology is complete and correct.

    Returns:
        (is_valid, error_message) tuple
    """
    # Check 1: Verify all destinations are present
    if set(bc_t.dsts) != set(terminal_nodes):
        missing_dsts = set(terminal_nodes) - set(bc_t.dsts)
        extra_dsts = set(bc_t.dsts) - set(terminal_nodes)
        return False, f"Destination mismatch: missing={missing_dsts}, extra={extra_dsts}"

    # Check 2: Verify source matches
    if bc_t.src != source_node:
        return False, f"Source mismatch: expected={source_node}, got={bc_t.src}"

    # Check 3: Verify all partitions exist for all destinations
    missing_partitions = []
    empty_partitions = []
    invalid_paths = []

    for dst in terminal_nodes:
        if dst not in bc_t.paths:
            return False, f"Missing destination '{dst}' in paths"

        for partition_id in range(num_partitions):
            partition_key = str(partition_id)

            # Check if partition exists
            if partition_key not in bc_t.paths[dst]:
                missing_partitions.append((dst, partition_id))
                continue

            partition_paths = bc_t.paths[dst][partition_key]

            # Check if partition paths are None or empty
            if partition_paths is None or len(partition_paths) == 0:
                empty_partitions.append((dst, partition_id))
                continue

            # Check 4: Verify paths form valid routes from source to destination
            # Build a path from edges
            path_nodes = [source_node]
            path_valid = True

            for edge in partition_paths:
                if len(edge) < 3:
                    invalid_paths.append((dst, partition_id, "edge format invalid"))
                    path_valid = False
                    break

                edge_src, edge_dst, edge_data = edge[0], edge[1], edge[2]

                # Verify edge exists in graph
                if not G.has_edge(edge_src, edge_dst):
                    invalid_paths.append(
                        (dst, partition_id, f"edge {edge_src}->{edge_dst} not in graph")
                    )
                    path_valid = False
                    break

                # Verify the edge's cost/throughput match the real graph.
                # The simulator computes cost and transfer time from edge_data, so
                # without this a program could keep a real edge but claim a cheaper
                # or faster one to inflate its score.
                mismatch = None
                for attr in ("cost", "throughput"):
                    claimed = edge_data.get(attr) if isinstance(edge_data, dict) else None
                    actual = G[edge_src][edge_dst].get(attr)
                    if (
                        claimed is None
                        or actual is None
                        or abs(float(claimed) - float(actual)) > 1e-9 * max(1.0, abs(float(actual)))
                    ):
                        mismatch = (attr, claimed, actual)
                        break
                if mismatch is not None:
                    attr, claimed, actual = mismatch
                    invalid_paths.append(
                        (
                            dst,
                            partition_id,
                            f"edge {edge_src}->{edge_dst} {attr} mismatch: "
                            f"claimed {claimed}, actual {actual}",
                        )
                    )
                    path_valid = False
                    break

                # Verify path continuity
                if path_nodes[-1] != edge_src:
                    invalid_paths.append(
                        (
                            dst,
                            partition_id,
                            f"path discontinuity: expected {path_nodes[-1]}, got {edge_src}",
                        )
                    )
                    path_valid = False
                    break

                path_nodes.append(edge_dst)

            # Check if path reaches destination (only if path was valid so far)
            if path_valid and path_nodes[-1] != dst:
                invalid_paths.append(
                    (
                        dst,
                        partition_id,
                        f"path does not reach destination: ends at {path_nodes[-1]}, expected {dst}",
                    )
                )

    # Compile validation errors
    errors = []
    if missing_partitions:
        errors.append(f"Missing partitions: {missing_partitions}")
    if empty_partitions:
        errors.append(f"Empty partitions: {empty_partitions}")
    if invalid_paths:
        errors.append(f"Invalid paths: {invalid_paths}")

    if errors:
        return False, "Validation failed: " + "; ".join(errors)

    # Check 5: Verify all data volumes are accounted for
    # Count total partitions that should be transferred
    expected_total_partitions = len(terminal_nodes) * num_partitions

    # Count partitions actually present
    actual_partitions = 0
    for dst in terminal_nodes:
        for partition_id in range(num_partitions):
            partition_key = str(partition_id)
            if (
                partition_key in bc_t.paths[dst]
                and bc_t.paths[dst][partition_key] is not None
                and len(bc_t.paths[dst][partition_key]) > 0
            ):
                actual_partitions += 1

    if actual_partitions != expected_total_partitions:
        return (
            False,
            f"Data loss detected: expected {expected_total_partitions} partitions, got {actual_partitions}",
        )

    return True, None
