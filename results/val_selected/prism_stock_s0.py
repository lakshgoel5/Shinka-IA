GPU_MEM_SIZE = 80  # GB

# EVOLVE-BLOCK-START


def compute_model_placement(gpu_num, models):
    """
    Compute a model placement that minimizes the maximum KVPR across all GPUs.
    
    Uses a multi-strategy greedy approach with look-ahead optimization and 
    local search improvement to achieve better load balancing and reduced KVPR.
    
    Strategy:
    1. Try multiple sorting strategies to find better initial placement
    2. For each strategy, use greedy assignment with proper KVPR look-ahead
    3. Apply local search optimization to improve the result
    4. Validate all models are placed correctly
    
    Args:
        gpu_num: Number of GPUs
        models: List of models to place
        
    Returns:
        A placement of models to GPUs
    """
    
    def calculate_kvpr(gpu_models):
        """Calculate KVPR for a single GPU."""
        if not gpu_models:
            return 0
        total_req_rate_over_slo = sum(m.req_rate / m.slo for m in gpu_models)
        total_size = sum(m.model_size for m in gpu_models)
        remaining_mem = GPU_MEM_SIZE - total_size
        if remaining_mem <= 0:
            return 1e6
        return total_req_rate_over_slo / remaining_mem
    
    def compute_gpu_state(gpu_models):
        """Compute size and request rate for a group of models."""
        total_size = sum(m.model_size for m in gpu_models)
        total_req_rate = sum(m.req_rate / m.slo for m in gpu_models)
        return (total_size, total_req_rate)
    
    def calculate_max_kvpr(placement):
        """Calculate the maximum KVPR across all GPUs."""
        max_kvpr = 0
        for gpu_models in placement.values():
            if gpu_models:  # Only consider non-empty GPUs
                kvpr = calculate_kvpr(gpu_models)
                max_kvpr = max(max_kvpr, kvpr)
        return max_kvpr
    
    def calculate_max_kvpr_fast(placement, gpu_states):
        """Fast calculation of max KVPR using precomputed GPU states."""
        max_kvpr = 0
        for gpu_id, (size, req_rate) in gpu_states.items():
            remaining_mem = GPU_MEM_SIZE - size
            if remaining_mem > 0:
                kvpr = req_rate / remaining_mem
                max_kvpr = max(max_kvpr, kvpr)
            else:
                return 1e6
        return max_kvpr
    
    def greedy_placement_with_lookahead(models, gpu_num, sort_key):
        """Greedy placement using specified sort key with efficient look-ahead KVPR calculation."""
        sorted_models = sorted(models, key=sort_key, reverse=True)
        
        placement = {gpu_id: [] for gpu_id in range(gpu_num)}
        gpu_sizes = [0] * gpu_num
        gpu_req_rates = [0.0] * gpu_num
        
        for model in sorted_models:
            # Find the best GPU for this model
            best_gpu = None
            min_new_max_kvpr = float('inf')
            
            # Check a limited number of candidate GPUs for better efficiency
            candidate_gpus = sorted(range(gpu_num), 
                                  key=lambda i: (gpu_sizes[i], -gpu_req_rates[i]))
            candidate_gpus = candidate_gpus[:min(5, len(candidate_gpus))]
            
            for gpu_id in candidate_gpus:
                if gpu_sizes[gpu_id] + model.model_size <= GPU_MEM_SIZE:
                    # Calculate what this GPU's KVPR would be with this model added
                    old_req_rate = gpu_req_rates[gpu_id]
                    old_size = gpu_sizes[gpu_id]
                    new_req_rate = old_req_rate + model.req_rate / model.slo
                    new_size = old_size + model.model_size
                    new_remaining = GPU_MEM_SIZE - new_size
                    
                    if new_remaining > 0:
                        new_kvpr = new_req_rate / new_remaining
                        
                        # For better efficiency, compute approximate max KVPR by checking just the affected GPUs
                        # The actual impact is on the affected GPU and potentially others if they're at max KVPR level
                        test_placement = placement.copy()
                        test_placement[gpu_id] = placement[gpu_id] + [model]
                        
                        # Calculate actual max KVPR for this assignment
                        max_kvpr = 0
                        for test_gpu_id, test_gpu_models in test_placement.items():
                            if test_gpu_models:
                                test_total_req = sum(m.req_rate / m.slo for m in test_gpu_models)
                                test_total_size = sum(m.model_size for m in test_gpu_models)
                                test_remaining = GPU_MEM_SIZE - test_total_size
                                if test_remaining > 0:
                                    test_kvpr = test_total_req / test_remaining
                                    max_kvpr = max(max_kvpr, test_kvpr)
                                else:
                                    max_kvpr = 1e6
                                    break
                        
                        if max_kvpr < min_new_max_kvpr:
                            min_new_max_kvpr = max_kvpr
                            best_gpu = gpu_id
            
            # If no good GPU found, place on least busy one
            if best_gpu is None:
                best_gpu = min(range(gpu_num), 
                             key=lambda i: (gpu_sizes[i], -gpu_req_rates[i]))
            
            placement[best_gpu].append(model)
            gpu_sizes[best_gpu] += model.model_size
            gpu_req_rates[best_gpu] += model.req_rate / model.slo
        
        return placement
    
    def local_search_improvement(placement, gpu_num):
        """Improve placement using comprehensive local search including moves and swaps."""
        max_iter = 25  # More iterations for better optimization
        
        iteration = 0
        improved = True
        
        while improved and iteration < max_iter:
            improved = False
            original_score = calculate_max_kvpr(placement)
            
            # Try various improvement strategies in order of importance
            
            # Strategy 1: Single model moves (most effective)
            for gpu_id, gpu_models in list(placement.items()):
                if not gpu_models:
                    continue
                    
                # Process models from largest to smallest to maximize impact
                for model in sorted(gpu_models, key=lambda m: m.model_size, reverse=True):
                    best_target_gpu = None
                    best_new_score = original_score
                    
                    # Try moving to all GPUs (but prioritize better candidates)
                    candidate_gpus = sorted(range(gpu_num), 
                                          key=lambda i: (sum(m.model_size for m in placement[i]), 
                                                       -sum(m.req_rate / m.slo for m in placement[i])))
                    
                    for target_gpu_id in candidate_gpus:
                        if target_gpu_id == gpu_id:
                            continue
                        
                        # Check if model fits in target GPU
                        if model.model_size <= GPU_MEM_SIZE - sum(m.model_size for m in placement[target_gpu_id]):
                            # Create temporary placement to test move
                            temp_placement = {}
                            for k, v in placement.items():
                                temp_placement[k] = v[:]  # Make shallow copy
                            
                            temp_placement[gpu_id].remove(model)
                            temp_placement[target_gpu_id].append(model)
                            
                            # Calculate new score
                            new_score = calculate_max_kvpr(temp_placement)
                            if new_score < best_new_score:
                                best_new_score = new_score
                                best_target_gpu = target_gpu_id
                    
                    if best_target_gpu is not None:
                        # Apply the move
                        placement[best_target_gpu].append(model)
                        placement[gpu_id].remove(model)
                        
                        improved = True
                        break  # Restart search after change
            
            if improved:
                iteration += 1
                continue
                
            # Strategy 2: Model swaps between GPUs (secondary)
            for gpu1_id in range(gpu_num):
                if not placement[gpu1_id]:
                    continue
                for gpu2_id in range(gpu1_id + 1, gpu_num):
                    if not placement[gpu2_id]:
                        continue
                    
                    # Try swapping models between these GPUs
                    for model1 in list(placement[gpu1_id]):
                        for model2 in list(placement[gpu2_id]):
                            # Check if swap is valid
                            size1_in_gpu2 = sum(m.model_size for m in placement[gpu2_id]) - model2.model_size + model1.model_size
                            size2_in_gpu1 = sum(m.model_size for m in placement[gpu1_id]) - model1.model_size + model2.model_size
                            
                            if size1_in_gpu2 <= GPU_MEM_SIZE and size2_in_gpu1 <= GPU_MEM_SIZE:
                                # Create temporary placement for swap
                                temp_placement = {}
                                for k, v in placement.items():
                                    temp_placement[k] = v[:]
                                
                                temp_placement[gpu1_id].remove(model1)
                                temp_placement[gpu1_id].append(model2)
                                temp_placement[gpu2_id].remove(model2)
                                temp_placement[gpu2_id].append(model1)
                                
                                new_score = calculate_max_kvpr(temp_placement)
                                if new_score < original_score:
                                    placement = temp_placement
                                    improved = True
                                    break  # Found beneficial swap
                        if improved:
                            break
                    if improved:
                        break
            
            if not improved:
                break
                
        return placement
    
    # Handle edge case
    if not models:
        return {gpu_id: [] for gpu_id in range(gpu_num)}
    
    # Try multiple sorting strategies to find the best initial placement
    strategies = [
        # Strategy 1: Sort by req_rate / slo ratio (descending) - most efficient models first
        lambda m: m.req_rate / m.slo,
        # Strategy 2: Sort by model_size (descending) - pack larger models first
        lambda m: m.model_size,
        # Strategy 3: Sort by req_rate (descending) - high demand models first
        lambda m: m.req_rate,
        # Strategy 4: Sort by model_size * req_rate / slo (mixed factor)
        lambda m: m.model_size * (m.req_rate / m.slo),
        # Strategy 5: Sort by req_rate / slo ratio with model size inverse
        lambda m: (m.req_rate / m.slo) / (1.0 + 0.05 * m.model_size / 20.0)
    ]
    
    best_placement = None
    best_score = float('inf')
    
    for i, strategy in enumerate(strategies):
        try:
            placement = greedy_placement_with_lookahead(models, gpu_num, strategy)
            score = calculate_max_kvpr(placement)
            if score < best_score:
                best_score = score
                best_placement = placement
        except Exception:
            # Continue if this strategy fails
            continue
    
    # If no good strategy worked, use fallback
    if best_placement is None:
        # Use simple greedy as fallback
        placement = {gpu_id: [] for gpu_id in range(gpu_num)}
        sorted_models = sorted(models, key=lambda m: m.req_rate / m.slo, reverse=True)
        gpu_sizes = [0] * gpu_num
        gpu_req_rates = [0.0] * gpu_num
        for model in sorted_models:
            best_gpu = min(range(gpu_num), 
                         key=lambda i: (gpu_sizes[i], -gpu_req_rates[i]))
            if gpu_sizes[best_gpu] + model.model_size <= GPU_MEM_SIZE:
                placement[best_gpu].append(model)
                gpu_sizes[best_gpu] += model.model_size
                gpu_req_rates[best_gpu] += model.req_rate / model.slo
        
        best_placement = placement
    
    # Apply local search improvement to the best placement
    try:
        final_placement = local_search_improvement(best_placement, gpu_num)
    except Exception:
        final_placement = best_placement
    
    # Final validation - ensure all models are placed exactly once
    placed_ids = set()
    for gpu_id, gpu_models in final_placement.items():
        for model in gpu_models:
            placed_ids.add(id(model))
    
    all_original_ids = set(id(model) for model in models)
    
    # Fix any missing models by placing them on least loaded GPU
    missing_ids = all_original_ids - placed_ids
    for model in models:
        if id(model) in missing_ids:
            best_gpu = min(range(gpu_num), 
                         key=lambda g: sum(m.model_size for m in final_placement[g]))
            final_placement[best_gpu].append(model)
    
    return final_placement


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
