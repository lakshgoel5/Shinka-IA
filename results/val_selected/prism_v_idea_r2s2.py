GPU_MEM_SIZE = 80  # GB

# EVOLVE-BLOCK-START


def compute_model_placement(gpu_num, models):
    """
    Multi-start local search with diverse model orderings to minimize maximum KVPR.
    Uses multiple construction heuristics followed by aggressive local search optimization.
    """
    # Helper function to compute KVPR for a single GPU
    def compute_gpu_kvpr(models_on_gpu, memory_left):
        if memory_left <= 0:
            return float('inf')
        total_req_rate_slo = sum(m.req_rate / m.slo for m in models_on_gpu)
        return total_req_rate_slo / memory_left
    
    # Helper function to compute current max KVPR across all GPUs
    def get_current_max_kvpr(placement):
        max_kvpr = 0.0
        for gpu_id, gpu_models in placement.items():
            memory_left = GPU_MEM_SIZE - sum(m.model_size for m in gpu_models)
            kvpr = compute_gpu_kvpr(gpu_models, memory_left)
            max_kvpr = max(max_kvpr, kvpr)
        return max_kvpr
    
    # Helper function to perform a single greedy assignment with given model ordering
    def greedy_assign(sorted_models, gpu_num):
        placement = {gpu_id: [] for gpu_id in range(gpu_num)}
        memory_left = [GPU_MEM_SIZE for _ in range(gpu_num)]
        
        for model in sorted_models:
            best_gpu = None
            best_max_kvpr = float('inf')
            
            # Try each GPU that could fit this model
            for gpu_id in range(gpu_num):
                if model.model_size <= memory_left[gpu_id]:
                    # Calculate what the new max KVPR would be if we place this model here
                    temp_models = placement[gpu_id] + [model]
                    temp_memory_left = memory_left[gpu_id] - model.model_size
                    
                    # Calculate the overall max KVPR if we placed this model here
                    temp_placement = placement.copy()
                    temp_placement[gpu_id] = temp_models
                    temp_max_kvpr = get_current_max_kvpr(temp_placement)
                    
                    if temp_max_kvpr < best_max_kvpr:
                        best_max_kvpr = temp_max_kvpr
                        best_gpu = gpu_id
            
            # If no valid GPU was found, place on the one with most space (fallback)
            if best_gpu is None:
                best_gpu = max(range(gpu_num), key=lambda i: memory_left[i])
            
            # Actually place the model
            placement[best_gpu].append(model)
            memory_left[best_gpu] -= model.model_size
        
        return placement
    
    # Helper function to run local search optimization
    def local_search(placement, gpu_num, max_iterations=200):
        improved = True
        current_max_kvpr = get_current_max_kvpr(placement)
        
        for iteration in range(max_iterations):
            if not improved:
                break
            improved = False
            
            # Try all possible pairs of GPUs for swapping
            for gpu1 in range(gpu_num):
                if not placement[gpu1]:  # Skip empty GPUs
                    continue
                for gpu2 in range(gpu_num):
                    if gpu1 >= gpu2 or not placement[gpu2]:  # Only consider pairs once, skip empty
                        continue
                    
                    # Try swapping each model from gpu1 with each model from gpu2
                    for model1 in list(placement[gpu1]):  # Copy to avoid mutation issues
                        for model2 in list(placement[gpu2]):
                            # Check if swap is valid (both models would fit)
                            if (model1.model_size <= GPU_MEM_SIZE - sum(m.model_size for m in placement[gpu2]) + model2.model_size and
                                model2.model_size <= GPU_MEM_SIZE - sum(m.model_size for m in placement[gpu1]) + model1.model_size):
                                
                                # Perform the swap temporarily
                                temp_placement = {g: placement[g][:] for g in range(gpu_num)}  # Deep copy
                                temp_placement[gpu1] = [m for m in temp_placement[gpu1] if m is not model1] + [model2]
                                temp_placement[gpu2] = [m for m in temp_placement[gpu2] if m is not model2] + [model1]
                                
                                # Calculate new max KVPR
                                new_max_kvpr = get_current_max_kvpr(temp_placement)
                                
                                # If this improves the solution, apply it
                                if new_max_kvpr < current_max_kvpr - 1e-6:  # Allow for numerical precision
                                    placement = temp_placement
                                    current_max_kvpr = new_max_kvpr
                                    improved = True
                                    break
                        if improved:
                            break
                    if improved:
                        break
        return placement
    
    # Try multiple model orderings
    heuristics = [
        # High demand first
        lambda m: m.req_rate / m.slo,
        # Low size first  
        lambda m: -m.model_size,
        # High demand/size ratio first
        lambda m: (m.req_rate / (m.slo + 1e-9)) / m.model_size,
        # Reverse demand/size ratio
        lambda m: -((m.req_rate / (m.slo + 1e-9)) / m.model_size),
        # Mixed: demand*size 
        lambda m: m.req_rate * m.model_size,
        # Size-based only
        lambda m: m.model_size,
        # Inverse size (smaller models first)
        lambda m: -m.model_size,
    ]
    
    best_placement = None
    best_score = float('inf')
    
    # Run construction with each heuristic
    for i, heuristic in enumerate(heuristics):
        try:
            sorted_models = sorted(models, key=heuristic, reverse=True)
            initial_placement = greedy_assign(sorted_models, gpu_num)
            
            # Run local search optimization
            optimized_placement = local_search(initial_placement, gpu_num)
            
            # Evaluate score
            current_score = get_current_max_kvpr(optimized_placement)
            
            if current_score < best_score:
                best_score = current_score
                best_placement = optimized_placement
                
        except Exception:
            # Fallback to greedy construction if something goes wrong
            continue
    
    # If no good solution was found, use basic greedy
    if best_placement is None:
        try:
            sorted_models = sorted(models, key=lambda m: m.req_rate / m.slo, reverse=True)
            initial_placement = greedy_assign(sorted_models, gpu_num)
            best_placement = initial_placement
        except:
            # Last resort: basic greedy with no optimization
            placement = {gpu_id: [] for gpu_id in range(gpu_num)}
            memory_left = [GPU_MEM_SIZE for _ in range(gpu_num)]
            
            for model in models:
                best_gpu = max(range(gpu_num), key=lambda i: memory_left[i])
                placement[best_gpu].append(model)
                memory_left[best_gpu] -= model.model_size
            
            best_placement = placement
    
    # Cleanup: remove empty GPUs
    final_placement = {gpu_id: models_list for gpu_id, models_list in best_placement.items() if models_list}
    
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
