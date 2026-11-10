GPU_MEM_SIZE = 80  # GB

# EVOLVE-BLOCK-START


def compute_model_placement(gpu_num, models):
    """
    Compute a model placement that minimizes the maximum KVPR across all GPUs.
    
    Approach:
    1. Sort models by request rate divided by SLO (high priority first) to handle workload intensity
    2. Use greedy assignment with look-ahead that computes exact impact on max KVPR
    3. Apply simple local search focusing on the most beneficial swaps
    """
    
    # Sort models by request rate/SLO ratio (higher priority first)
    sorted_models = sorted(models, key=lambda m: m.req_rate / m.slo, reverse=True)
    
    # Initialize GPU state tracking
    placement = {gpu_id: [] for gpu_id in range(gpu_num)}
    gpu_memory_remaining = [GPU_MEM_SIZE for _ in range(gpu_num)]
    gpu_total_req_rate_slo = [0.0 for _ in range(gpu_num)]
    
    for model in sorted_models:
        # Find the best GPU for this model using look-ahead calculation
        best_gpu = None
        min_new_max_kvpr = float('inf')
        
        # Check each GPU for placement eligibility
        for gpu_id in range(gpu_num):
            # Skip if model doesn't fit
            if model.model_size > gpu_memory_remaining[gpu_id]:
                continue
                
            # Calculate what the new KVPR would be for this GPU if we add this model
            new_total_req_rate_slo = gpu_total_req_rate_slo[gpu_id] + model.req_rate / model.slo
            new_memory_remaining = gpu_memory_remaining[gpu_id] - model.model_size
            
            # Avoid division by zero for invalid placements
            if new_memory_remaining <= 0:
                continue
                
            new_gpu_kvpr = new_total_req_rate_slo / new_memory_remaining
            
            # Compute the impact on overall max KVPR 
            # Start with existing max KVPR, then update with the new GPU's KVPR
            candidate_max_kvpr = 0.0
            
            # Check all GPUs to determine the new maximum KVPR
            for check_gpu in range(gpu_num):
                if not placement[check_gpu]:  # empty GPU
                    continue
                # For non-target GPU, KVPR remains the same
                if check_gpu != gpu_id:
                    memory_remaining = gpu_memory_remaining[check_gpu]
                    if memory_remaining > 0:
                        check_kvpr = gpu_total_req_rate_slo[check_gpu] / memory_remaining
                        candidate_max_kvpr = max(candidate_max_kvpr, check_kvpr)
                else:
                    # For target GPU, use the new calculated KVPR
                    candidate_max_kvpr = max(candidate_max_kvpr, new_gpu_kvpr)
            
            # If no existing GPU had any models, the new GPU's KVPR is our max
            if candidate_max_kvpr == 0.0:
                candidate_max_kvpr = new_gpu_kvpr
                
            # Select GPU that minimizes the potential new maximum KVPR
            if candidate_max_kvpr < min_new_max_kvpr:
                min_new_max_kvpr = candidate_max_kvpr
                best_gpu = gpu_id
        
        # If no good GPU was found, put it anywhere that can fit it
        if best_gpu is None:
            best_gpu = next(i for i in range(gpu_num) if gpu_memory_remaining[i] >= model.model_size)
        
        # Assign model to selected GPU
        placement[best_gpu].append(model)
        gpu_total_req_rate_slo[best_gpu] += model.req_rate / model.slo
        gpu_memory_remaining[best_gpu] -= model.model_size
    
    # Apply simple local search - try swapping high-value pairs
    # Only do a few iterations and focus on most impactful swaps
    improved = True
    max_iterations = 10  # Reduce local search iterations to save time
    iteration = 0
    
    while improved and iteration < max_iterations:
        improved = False
        iteration += 1
        
        # Try swapping pairs of models to reduce max KVPR
        best_swap = None
        best_improvement = 0
        
        # Check all pairs of models from different GPUs
        for gpu_a in range(gpu_num):
            if not placement[gpu_a]:
                continue
            for gpu_b in range(gpu_num):
                if gpu_a == gpu_b or not placement[gpu_b]:
                    continue
                    
                # Look at models from both GPUs (try to move one from each)
                for i, model_a in enumerate(placement[gpu_a][:]):
                    for j, model_b in enumerate(placement[gpu_b][:]):
                        # Check if swapping would be feasible
                        if (model_a.model_size <= gpu_memory_remaining[gpu_b] and
                            model_b.model_size <= gpu_memory_remaining[gpu_a]):
                            
                            # Calculate current max KVPR
                            current_max = 0.0
                            for check_gpu in range(gpu_num):
                                if not placement[check_gpu]:
                                    continue
                                memory_remaining = gpu_memory_remaining[check_gpu]
                                if memory_remaining > 0:
                                    kvpr = gpu_total_req_rate_slo[check_gpu] / memory_remaining
                                    current_max = max(current_max, kvpr)
                            
                            # Simulate the swap
                            temp_placement = {k: list(placement[k]) for k in range(gpu_num)}
                            temp_placement[gpu_a].remove(model_a)
                            temp_placement[gpu_b].remove(model_b)
                            temp_placement[gpu_a].append(model_b)
                            temp_placement[gpu_b].append(model_a)
                            
                            # Recalculate stats after swap
                            temp_memory_remaining = [GPU_MEM_SIZE for _ in range(gpu_num)]
                            temp_total_req_rate_slo = [0.0 for _ in range(gpu_num)]
                            
                            for gpu_id in range(gpu_num):
                                for model in temp_placement[gpu_id]:
                                    temp_total_req_rate_slo[gpu_id] += model.req_rate / model.slo
                                    temp_memory_remaining[gpu_id] -= model.model_size
                            
                            # Calculate new max KVPR
                            new_max = 0.0
                            for gpu_id in range(gpu_num):
                                if not temp_placement[gpu_id]:
                                    continue
                                memory_remaining = temp_memory_remaining[gpu_id]
                                if memory_remaining > 0:
                                    kvpr = temp_total_req_rate_slo[gpu_id] / memory_remaining
                                    new_max = max(new_max, kvpr)
                            
                            # If this swap reduces the max KVPR significantly, record it
                            improvement = current_max - new_max
                            if improvement > best_improvement and improvement > 1e-9:
                                best_improvement = improvement
                                best_swap = (gpu_a, gpu_b, model_a, model_b)
        
        # Apply the best swap if there's a meaningful improvement
        if best_swap and best_improvement > 1e-9:
            gpu_a, gpu_b, model_a, model_b = best_swap
            # Update placement
            placement[gpu_a].remove(model_a)
            placement[gpu_b].remove(model_b)
            placement[gpu_a].append(model_b)
            placement[gpu_b].append(model_a)
            
            # Update GPU stats
            gpu_memory_remaining[gpu_a] += model_a.model_size - model_b.model_size
            gpu_memory_remaining[gpu_b] += model_b.model_size - model_a.model_size
            
            # Recalculate stats more efficiently
            gpu_total_req_rate_slo[gpu_a] = sum(m.req_rate / m.slo for m in placement[gpu_a])
            gpu_total_req_rate_slo[gpu_b] = sum(m.req_rate / m.slo for m in placement[gpu_b])
            
            improved = True
    
    return placement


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
