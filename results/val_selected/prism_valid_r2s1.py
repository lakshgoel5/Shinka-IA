GPU_MEM_SIZE = 80  # GB

# EVOLVE-BLOCK-START


def compute_model_placement(gpu_num, models):
    """
    Compute a model placement that minimizes the maximum KVPR across all GPUs.
    
    Approach:
    1. Try multiple initialization heuristics with different sorting criteria
    2. Use a more sophisticated local search with neighborhood exploration
    3. Prioritize spreading high-demand models across GPUs while respecting memory constraints
    """
    
    def calculate_gpu_kvpr(gpu_size, gpu_req_slo_sum):
        """Calculate KVPR for a GPU given its current load."""
        if gpu_size >= GPU_MEM_SIZE:
            return 1e6
        leftover = GPU_MEM_SIZE - gpu_size
        if leftover <= 0:
            return 1e6
        return gpu_req_slo_sum / leftover
    
    def calculate_max_kvpr(placement):
        """Calculate the maximum KVPR across all GPUs."""
        max_kvpr = 0
        for gpu_id, gpu_models in placement.items():
            if gpu_models:
                total_req_rate = sum(m.req_rate for m in gpu_models)
                total_slo = sum(m.slo for m in gpu_models)
                total_size = sum(m.model_size for m in gpu_models)
                kvpr = calculate_gpu_kvpr(total_size, total_req_rate / total_slo if total_slo > 0 else 0)
                max_kvpr = max(max_kvpr, kvpr)
        return max_kvpr
    
    def calculate_max_kvpr_from_state(gpu_sizes, gpu_req_slo_sums):
        """Calculate maximum KVPR efficiently from precomputed states."""
        max_kvpr = 0
        for i in range(len(gpu_sizes)):
            if gpu_sizes[i] > 0:
                kvpr = calculate_gpu_kvpr(gpu_sizes[i], gpu_req_slo_sums[i])
                max_kvpr = max(max_kvpr, kvpr)
        return max_kvpr
    
    def create_initial_placement(sort_key_func, models, gpu_num):
        """Create initial placement using specified sorting heuristic."""
        sorted_models = sorted(models, key=sort_key_func, reverse=True)
        
        # Initialize arrays for efficient calculations
        gpu_sizes = [0] * gpu_num
        gpu_req_slo_sums = [0.0] * gpu_num
        placement = {gpu_id: [] for gpu_id in range(gpu_num)}
        
        for model in sorted_models:
            best_gpu = -1
            min_potential_max_kvpr = float('inf')
            
            # Try each GPU for placement
            for gpu_id in range(gpu_num):
                if gpu_sizes[gpu_id] + model.model_size <= GPU_MEM_SIZE:
                    # Calculate what the new maximum KVPR would be if we place here
                    new_req_slo_sum = gpu_req_slo_sums[gpu_id] + (model.req_rate / max(model.slo, 1e-6))
                    new_gpu_size = gpu_sizes[gpu_id] + model.model_size
                    
                    # Estimate new max KVPR by computing what it would be with this placement
                    temp_sizes = gpu_sizes[:]
                    temp_req_slo_sums = gpu_req_slo_sums[:]
                    temp_sizes[gpu_id] = new_gpu_size
                    temp_req_slo_sums[gpu_id] = new_req_slo_sum
                    
                    potential_max_kvpr = calculate_max_kvpr_from_state(temp_sizes, temp_req_slo_sums)
                    
                    if potential_max_kvpr < min_potential_max_kvpr:
                        min_potential_max_kvpr = potential_max_kvpr
                        best_gpu = gpu_id
            
            # If no feasible GPU found, try first fit
            if best_gpu == -1:
                for gpu_id in range(gpu_num):
                    if gpu_sizes[gpu_id] + model.model_size <= GPU_MEM_SIZE:
                        best_gpu = gpu_id
                        break
            
            # Final fallback to GPU 0
            if best_gpu == -1:
                best_gpu = 0
                
            # Place the model
            placement[best_gpu].append(model)
            gpu_sizes[best_gpu] += model.model_size
            gpu_req_slo_sums[best_gpu] += model.req_rate / max(model.slo, 1e-6)
        
        return placement, gpu_sizes, gpu_req_slo_sums
    
    def local_search_improvement(placement, gpu_sizes, gpu_req_slo_sums, models, gpu_num):
        """Improved local search with better neighborhood exploration."""
        # Convert to lists for tracking while preserving original model references
        best_placement = {gpu_id: list(models_list) for gpu_id, models_list in placement.items()}
        best_sizes = gpu_sizes[:]
        best_req_slo_sums = gpu_req_slo_sums[:]
        best_max_kvpr = calculate_max_kvpr_from_state(best_sizes, best_req_slo_sums)
        
        # Limit iterations for performance
        max_iterations = 20
        improved = True
        iterations = 0
        
        while improved and iterations < max_iterations:
            improved = False
            iterations += 1
            
            # Try various optimization operations - first focus on swaps
            for gpu1 in range(gpu_num):
                if not best_placement[gpu1]:
                    continue
                for i, model1 in enumerate(list(best_placement[gpu1])):  # Make a copy to avoid mutation issues
                    # Look for beneficial swaps with other models
                    for gpu2 in range(gpu_num):
                        if gpu1 == gpu2:
                            continue
                        if not best_placement[gpu2]:
                            continue
                        for j, model2 in enumerate(list(best_placement[gpu2])):
                            # Check if swapping is valid
                            size1 = model1.model_size
                            size2 = model2.model_size
                            
                            if (best_sizes[gpu1] - size1 + size2 <= GPU_MEM_SIZE and 
                                best_sizes[gpu2] - size2 + size1 <= GPU_MEM_SIZE):
                                
                                # Calculate new state if we perform this swap
                                new_sizes = best_sizes[:]
                                new_req_slo_sums = best_req_slo_sums[:]
                                
                                new_sizes[gpu1] = best_sizes[gpu1] - size1 + size2
                                new_sizes[gpu2] = best_sizes[gpu2] - size2 + size1
                                
                                new_req_slo_sums[gpu1] = best_req_slo_sums[gpu1] - (model1.req_rate / max(model1.slo, 1e-6)) + (model2.req_rate / max(model2.slo, 1e-6))
                                new_req_slo_sums[gpu2] = best_req_slo_sums[gpu2] - (model2.req_rate / max(model2.slo, 1e-6)) + (model1.req_rate / max(model1.slo, 1e-6))
                                
                                # Calculate resulting max KVPR
                                new_max_kvpr = calculate_max_kvpr_from_state(new_sizes, new_req_slo_sums)
                                
                                if new_max_kvpr < best_max_kvpr:
                                    # Execute the swap
                                    best_placement[gpu1][i] = model2
                                    best_placement[gpu2][j] = model1
                                    best_sizes = new_sizes
                                    best_req_slo_sums = new_req_slo_sums
                                    best_max_kvpr = new_max_kvpr
                                    improved = True
                                    break
                        if improved:
                            break
                    if improved:
                        break
                if improved:
                    break
            
            # Try moving individual models if swaps didn't help
            if not improved:
                for gpu_id in range(gpu_num):
                    if not best_placement[gpu_id]:
                        continue
                    for i, model in enumerate(list(best_placement[gpu_id])):
                        # Try moving to other GPUs
                        for target_gpu in range(gpu_num):
                            if target_gpu == gpu_id:
                                continue
                            if best_sizes[target_gpu] + model.model_size <= GPU_MEM_SIZE:
                                # Calculate new state if we move this model
                                new_sizes = best_sizes[:]
                                new_req_slo_sums = best_req_slo_sums[:]
                                
                                new_sizes[gpu_id] -= model.model_size
                                new_req_slo_sums[gpu_id] -= model.req_rate / max(model.slo, 1e-6)
                                new_sizes[target_gpu] += model.model_size
                                new_req_slo_sums[target_gpu] += model.req_rate / max(model.slo, 1e-6)
                                
                                new_max_kvpr = calculate_max_kvpr_from_state(new_sizes, new_req_slo_sums)
                                
                                if new_max_kvpr < best_max_kvpr:
                                    # Execute the move
                                    best_placement[gpu_id].pop(i)
                                    best_placement[target_gpu].append(model)
                                    best_sizes = new_sizes
                                    best_req_slo_sums = new_req_slo_sums
                                    best_max_kvpr = new_max_kvpr
                                    improved = True
                                    break
                        if improved:
                            break
                    if improved:
                        break
        
        return best_placement, best_sizes, best_req_slo_sums
    
    # Try multiple initialization strategies
    strategies = [
        # High demand per size first (good for spreading load)
        lambda m: ((m.req_rate / max(m.slo, 1e-6)) / max(m.model_size, 1), -m.model_size),
        # High request rate first (prioritizes throughput)
        lambda m: (m.req_rate / max(m.slo, 1e-6), -m.model_size),
        # Size-based ordering (places larger models first)
        lambda m: (-m.model_size, m.req_rate / max(m.slo, 1e-6)),
        # Demand per size
        lambda m: (m.req_rate / max(m.slo, 1e-6), -m.model_size),
        # Small models first (more flexible placement)
        lambda m: (m.model_size, -(m.req_rate / max(m.slo, 1e-6))),
    ]
    
    best_placement = None
    best_max_kvpr = float('inf')
    
    # Try each initialization strategy
    for strategy in strategies:
        try:
            placement, sizes, req_slo_sums = create_initial_placement(strategy, models, gpu_num)
            optimized_placement, optimized_sizes, optimized_req_slo_sums = local_search_improvement(
                placement, sizes, req_slo_sums, models, gpu_num
            )
            max_kvpr = calculate_max_kvpr_from_state(optimized_sizes, optimized_req_slo_sums)
            
            if max_kvpr < best_max_kvpr:
                best_max_kvpr = max_kvpr
                best_placement = optimized_placement
        except Exception:
            continue
    
    # Fallback to basic greedy if no strategy worked
    if best_placement is None:
        try:
            placement, sizes, req_slo_sums = create_initial_placement(
                lambda m: (m.req_rate / max(m.slo, 1e-6), -m.model_size), models, gpu_num
            )
            best_placement, _, _ = local_search_improvement(
                placement, sizes, req_slo_sums, models, gpu_num
            )
        except Exception:
            # Final fallback: simple assignment
            try:
                placement = {gpu_id: [] for gpu_id in range(gpu_num)}
                for i, model in enumerate(models):
                    gpu_id = i % gpu_num
                    placement[gpu_id].append(model)
                best_placement = placement
            except Exception:
                # Worst case: single GPU
                best_placement = {0: models}
    
    # Clean up and return final result
    result = {}
    for gpu_id, gpu_models in best_placement.items():
        if gpu_models:
            result[gpu_id] = gpu_models
    
    return result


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
