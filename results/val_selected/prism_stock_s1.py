GPU_MEM_SIZE = 80  # GB

# EVOLVE-BLOCK-START


def compute_model_placement(gpu_num, models):
    """
    Compute a model placement that minimizes the maximum KVPR across all GPUs.
    
    Uses a multi-phase approach:
    1. Multiple sorting strategies to create different initial placements
    2. Local search to improve placements via swaps
    3. Robust fallback to greedy when needed
    
    Args:
        gpu_num: Number of GPUs
        models: List of models to place
        
    Returns:
        A placement of models to GPUs
    """
    if not models:
        return {i: [] for i in range(gpu_num)}
        
    # Try different sorting heuristics
    strategies = [
        # Sort by req_rate/slo ratio (descending)
        lambda m: (m.req_rate / m.slo, m.model_size),
        # Sort by model size (descending) - prioritize larger models first
        lambda m: (-m.model_size, m.req_rate / m.slo),
        # Sort by req_rate/slo * model_size (descending) - balance both factors  
        lambda m: ((m.req_rate / m.slo) * m.model_size, -m.model_size),
        # Sort by model size / slo (descending) - balance size vs latency requirements
        lambda m: (m.model_size / m.slo, m.req_rate / m.slo),
    ]
    
    best_placement = None
    best_score = float('inf')
    
    # Try different starting strategies
    for strategy in strategies:
        try:
            placement = _greedy_place_with_strategy(gpu_num, models, strategy)
            score = _calculate_max_kvpr(placement)
            
            if score < best_score:
                best_score = score
                best_placement = placement
                
            # Also try local search on this placement
            improved_placement = _local_search(gpu_num, models, placement)
            score_improved = _calculate_max_kvpr(improved_placement)
            
            if score_improved < best_score:
                best_score = score_improved
                best_placement = improved_placement
                
        except Exception:
            continue
    
    # If no good strategy worked, fall back to simple greedy
    if best_placement is None:
        try:
            best_placement = _simple_greedy_placement(gpu_num, models)
        except Exception:
            # Last resort: return empty placement if really stuck
            best_placement = {i: [] for i in range(gpu_num)}
    
    return best_placement


def _greedy_place_with_strategy(gpu_num, models, sort_key):
    """Place models using a specific sorting strategy."""
    sorted_models = sorted(models, key=sort_key, reverse=True)
    
    placement = {gpu_id: [] for gpu_id in range(gpu_num)}
    shared_kv = [GPU_MEM_SIZE for _ in range(gpu_num)]
    weighted_req_rate = [0.0 for _ in range(gpu_num)]
    
    for model in sorted_models:
        best_idx = None
        best_ratio = float("inf")
        
        # Look for the best GPU that can fit this model
        for gpu_id in range(gpu_num):
            if model.model_size <= shared_kv[gpu_id]:
                # Calculate what the KVPR would be if we place this model
                # Handle case where remaining memory is 0 to avoid division by zero
                remaining_mem = shared_kv[gpu_id]
                if remaining_mem == 0:
                    continue
                    
                current_total_req = weighted_req_rate[gpu_id] + model.req_rate / model.slo
                current_kvpr = current_total_req / remaining_mem
                
                if current_kvpr < best_ratio:
                    best_ratio = current_kvpr
                    best_idx = gpu_id
        
        # If no GPU can fit, we'll try to place anyway by choosing a GPU with largest remaining space
        # But first make sure we have a valid assignment
        if best_idx is None:
            # Find any GPU with enough space (or try to place anyway if very close)
            best_idx = None
            max_space = -1
            for gpu_id in range(gpu_num):
                if model.model_size <= shared_kv[gpu_id]:
                    if shared_kv[gpu_id] > max_space:
                        max_space = shared_kv[gpu_id]
                        best_idx = gpu_id
        
        if best_idx is None:
            # If still can't place, try to make space by moving models (fallback behavior)
            # Just skip this model since it's too large (shouldn't happen with proper constraints)
            continue
            
        placement[best_idx].append(model)
        weighted_req_rate[best_idx] += model.req_rate / model.slo
        shared_kv[best_idx] -= model.model_size
    
    return placement


def _simple_greedy_placement(gpu_num, models):
    """Simple greedy placement by req_rate/slo ratio."""
    sorted_models = sorted(models, key=lambda m: (m.req_rate / m.slo), reverse=True)
    
    placement = {gpu_id: [] for gpu_id in range(gpu_num)}
    shared_kv = [GPU_MEM_SIZE for _ in range(gpu_num)]
    weighted_req_rate = [0.0 for _ in range(gpu_num)]
    
    for model in sorted_models:
        best_idx = None
        best_ratio = float("inf")
        
        for gpu_id in range(gpu_num):
            if model.model_size <= shared_kv[gpu_id] and shared_kv[gpu_id] > 0:
                # Calculate KVPR without adding the model to avoid recomputation
                remaining_mem = shared_kv[gpu_id]
                current_total_req = weighted_req_rate[gpu_id] + model.req_rate / model.slo
                current_kvpr = current_total_req / remaining_mem
                
                if current_kvpr < best_ratio:
                    best_ratio = current_kvpr
                    best_idx = gpu_id
        
        # Ensure we can place it (fall back if needed)
        if best_idx is None:
            # Find any GPU that has enough space
            for gpu_id in range(gpu_num):
                if model.model_size <= shared_kv[gpu_id]:
                    best_idx = gpu_id
                    break
        
        if best_idx is None:
            # If still no placement possible, just skip (very rare)
            continue
            
        placement[best_idx].append(model)
        weighted_req_rate[best_idx] += model.req_rate / model.slo
        shared_kv[best_idx] -= model.model_size
    
    return placement


def _calculate_max_kvpr(placement):
    """Calculate the maximum KVPR across all GPUs in the placement."""
    max_kvpr = 0.0
    
    for gpu_id, models in placement.items():
        if not models:
            continue
            
        total_req_rate = sum(m.req_rate / m.slo for m in models)
        total_model_size = sum(m.model_size for m in models)
        remaining_mem = GPU_MEM_SIZE - total_model_size
        
        # Avoid division by zero - treat as very high KVPR if no memory left
        if remaining_mem <= 0:
            kvpr = 1e6
        else:
            kvpr = total_req_rate / remaining_mem
            
        max_kvpr = max(max_kvpr, kvpr)
    
    # Score is 1 / max KVPR (higher score is better)
    return max_kvpr if max_kvpr > 0 else 1e6


def _local_search(gpu_num, models, initial_placement):
    """Perform local search to improve the placement by swapping models."""
    # Make a copy to work with
    placement = {}
    for gpu_id, model_list in initial_placement.items():
        placement[gpu_id] = list(model_list)  # Copy the lists
    
    # Try a few iterations of swapping
    improvement_count = 0
    max_iterations = 100
    
    for iteration in range(max_iterations):
        improved = False
        for gpu_id_a in range(gpu_num):
            for gpu_id_b in range(gpu_num):
                if gpu_id_a == gpu_id_b:
                    continue
                    
                # Try swapping models between two GPUs
                models_a = placement[gpu_id_a]
                models_b = placement[gpu_id_b]
                
                if not models_a or not models_b:
                    continue
                    
                # Try swapping each model in A with each model in B
                for i, model_a in enumerate(models_a):
                    for j, model_b in enumerate(models_b):
                        # Check if swap would be valid
                        new_a_size = sum(m.model_size for k, m in enumerate(models_a) if k != i) + model_b.model_size
                        new_b_size = sum(m.model_size for k, m in enumerate(models_b) if k != j) + model_a.model_size
                        
                        if new_a_size > GPU_MEM_SIZE or new_b_size > GPU_MEM_SIZE:
                            continue  # Would violate memory constraint
                        
                        # Perform the swap temporarily
                        temp_a = models_a[:]
                        temp_b = models_b[:]
                        temp_a[i], temp_b[j] = temp_b[j], temp_a[i]
                        
                        # Calculate new KVPRs
                        old_kvpr_a = _calculate_gpu_kvpr(gpu_id_a, placement)
                        old_kvpr_b = _calculate_gpu_kvpr(gpu_id_b, placement)
                        old_max_kvpr = max(old_kvpr_a, old_kvpr_b) if old_kvpr_a > 0 and old_kvpr_b > 0 else float('inf')
                        
                        new_kvpr_a = _calculate_gpu_kvpr(gpu_id_a, {gpu_id_a: temp_a, gpu_id_b: temp_b})
                        new_kvpr_b = _calculate_gpu_kvpr(gpu_id_b, {gpu_id_a: temp_a, gpu_id_b: temp_b})
                        new_max_kvpr = max(new_kvpr_a, new_kvpr_b) if new_kvpr_a > 0 and new_kvpr_b > 0 else float('inf')
                        
                        if new_max_kvpr < old_max_kvpr:
                            # Accept this swap
                            placement[gpu_id_a] = temp_a
                            placement[gpu_id_b] = temp_b
                            improved = True
                            improvement_count += 1
        
        if not improved:
            break
    
    return placement


def _calculate_gpu_kvpr(gpu_id, placement):
    """Calculate KVPR for a specific GPU."""
    models = placement.get(gpu_id, [])
    if not models:
        return 0.0
        
    total_req_rate = sum(m.req_rate / m.slo for m in models)
    total_model_size = sum(m.model_size for m in models)
    remaining_mem = GPU_MEM_SIZE - total_model_size
    
    if remaining_mem <= 0:
        return 1e6
    return total_req_rate / remaining_mem


# EVOLVE-BLOCK-END


if __name__ == "__main__":
    # Test the algorithm

    import numpy as np
    from evaluator import calculate_kvcache_pressure, generate_test_gpu_models, safe_float

    test_cases = generate_test_gpu_models()
    all_kvpr = []
    for i, (gpu_num, gpu_models) in enumerate(test_cases):

        results = compute_model_placement(gpu_num, gpu_models)
        max_kvpr = calculate_kvcache_pressure(results)
        all_kvpr.append(safe_float(max_kvpr))

    avg_kvpr = np.mean(all_kvpr)
    if avg_kvpr != 0:
        avg_kvpr = 1.0 / avg_kvpr

    print(f"Max KVPR: {avg_kvpr:.3f}")
