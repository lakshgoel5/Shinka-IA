GPU_MEM_SIZE = 80  # GB

# EVOLVE-BLOCK-START


def compute_model_placement(gpu_num, models):
    """
    Compute a model placement that minimizes the maximum KVPR across all GPUs.
    Uses enhanced greedy placement with multi-start strategies and aggressive local search.
    
    Approach:
    1. Multiple sorting heuristics to create diverse starting points
    2. Improved greedy assignment with better look-ahead estimation
    3. Comprehensive local search including model swapping and moves
    4. Aggressive optimization to maximize score quality
    
    This version emphasizes high-quality solutions through extensive optimization.
    """
    
    def calculate_kvpr(gpu_models):
        """Calculate KVPR for a single GPU."""
        if not gpu_models:
            return 0.0
        total_req_rate = sum(m.req_rate / m.slo if m.slo > 0 else 0 for m in gpu_models)
        total_size = sum(m.model_size for m in gpu_models)
        available_mem = GPU_MEM_SIZE - total_size
        if available_mem <= 0.01:
            return 1e6
        return total_req_rate / available_mem
    
    def calculate_max_kvpr(placement):
        """Calculate maximum KVPR across all GPUs in placement."""
        max_kvpr = 0
        for gpu_models in placement.values():
            if gpu_models:
                kvpr = calculate_kvpr(gpu_models)
                max_kvpr = max(max_kvpr, kvpr)
        return max_kvpr if max_kvpr > 0 else 1e6
    
    def fast_greedy_placement(sorted_models):
        """Fast greedy placement with enhanced look-ahead heuristic."""
        placement = {gpu_id: [] for gpu_id in range(gpu_num)}
        gpu_sizes = [0] * gpu_num
        gpu_req_rates = [0.0] * gpu_num
        
        for model in sorted_models:
            best_gpu = -1
            min_potential_max_kvpr = float('inf')
            
            # Find best GPU using improved look-ahead
            for gpu_id in range(gpu_num):
                if model.model_size + gpu_sizes[gpu_id] <= GPU_MEM_SIZE - 0.1:
                    # Estimate impact on this GPU
                    new_req_rate = gpu_req_rates[gpu_id] + (model.req_rate / model.slo if model.slo > 0 else 0)
                    new_size = gpu_sizes[gpu_id] + model.model_size
                    new_available_mem = GPU_MEM_SIZE - new_size
                    
                    if new_available_mem <= 0.01:
                        new_kvpr = 1e6
                    else:
                        new_kvpr = new_req_rate / new_available_mem
                    
                    # Better estimate: compute exact max KVPR after this placement
                    current_max_kvpr = 0
                    for gid in range(gpu_num):
                        if gid == gpu_id:
                            current_max_kvpr = max(current_max_kvpr, new_kvpr)
                        elif placement[gid]:
                            current_max_kvpr = max(current_max_kvpr, calculate_kvpr(placement[gid]))
                    
                    if current_max_kvpr < min_potential_max_kvpr:
                        min_potential_max_kvpr = current_max_kvpr
                        best_gpu = gpu_id
            
            # Fallback if no good GPU found
            if best_gpu == -1:
                # Instead of naive selection, choose GPU with lowest current KVPR
                best_gpu = min(range(gpu_num), key=lambda i: calculate_kvpr(placement[i]) if placement[i] else 0)
            
            placement[best_gpu].append(model)
            gpu_sizes[best_gpu] += model.model_size
            gpu_req_rates[best_gpu] += model.req_rate / model.slo if model.slo > 0 else 0
        
        return placement
    
    def local_improvement(placement):
        """Perform comprehensive local search improvements."""
        improved = True
        iterations = 0
        max_iterations = 10  # More iterations for better optimization
        
        while improved and iterations < max_iterations:
            improved = False
            iterations += 1
            
            # Strategy 1: Try moving each model to better GPU
            for src_gpu in range(gpu_num):
                if not placement[src_gpu]:
                    continue
                for model in list(placement[src_gpu]):
                    current_score = calculate_max_kvpr(placement)
                    best_target = -1
                    best_new_score = current_score
                    
                    # Try moving to each other GPU
                    for tgt_gpu in range(gpu_num):
                        if tgt_gpu == src_gpu:
                            continue
                        
                        # Check if move is feasible (including 0.1 safety margin)
                        existing_size = sum(m.model_size for m in placement[tgt_gpu])
                        if model.model_size + existing_size <= GPU_MEM_SIZE - 0.1:
                            # Temporarily move and evaluate
                            temp_placement = {g_id: list(placement[g_id]) for g_id in range(gpu_num)}
                            temp_placement[src_gpu].remove(model)
                            temp_placement[tgt_gpu].append(model)
                            
                            new_score = calculate_max_kvpr(temp_placement)
                            
                            if new_score < best_new_score:
                                best_new_score = new_score
                                best_target = tgt_gpu
                    
                    # Execute the best move if it helps
                    if best_target != -1 and best_new_score < current_score:
                        placement[src_gpu].remove(model)
                        placement[best_target].append(model)
                        improved = True
                        break
                if improved:
                    break
            
            # Strategy 2: Try swapping pairs of models between GPUs
            if not improved and iterations < max_iterations:
                for src_gpu in range(gpu_num):
                    if not placement[src_gpu]:
                        continue
                    for i, model1 in enumerate(placement[src_gpu]):
                        for tgt_gpu in range(src_gpu + 1, gpu_num):
                            if not placement[tgt_gpu]:
                                continue
                            for j, model2 in enumerate(placement[tgt_gpu]):
                                # Check if both models can be swapped
                                src_size = sum(m.model_size for m in placement[src_gpu])
                                tgt_size = sum(m.model_size for m in placement[tgt_gpu])
                                
                                if (model1.model_size + tgt_size - model2.model_size <= GPU_MEM_SIZE - 0.1 and
                                    model2.model_size + src_size - model1.model_size <= GPU_MEM_SIZE - 0.1):
                                    
                                    # Temporarily swap and evaluate
                                    temp_placement = {g_id: list(placement[g_id]) for g_id in range(gpu_num)}
                                    temp_placement[src_gpu].remove(model1)
                                    temp_placement[tgt_gpu].remove(model2)
                                    temp_placement[src_gpu].append(model2)
                                    temp_placement[tgt_gpu].append(model1)
                                    
                                    current_score = calculate_max_kvpr(placement)
                                    new_score = calculate_max_kvpr(temp_placement)
                                    
                                    if new_score < current_score:
                                        placement = temp_placement
                                        improved = True
                                        break
                            if improved:
                                break
                        if improved:
                            break
                if improved:
                    continue  # Restart optimization loop if significant improvement made
        
        return placement
    
    # Enhanced sorting strategies for better initial placements
    strategies = [
        # Demand/Size ratio - prioritize efficient use (demand density)
        lambda m: (m.req_rate / m.slo if m.slo > 0 else 0) / (m.model_size + 1e-9),
        # Size descending - pack large models first
        lambda m: -m.model_size,
        # Request rate descending - handle high-demand models first  
        lambda m: -(m.req_rate / m.slo if m.slo > 0 else 0),
        # High demand first, then size ratio
        lambda m: -(m.req_rate / m.slo if m.slo > 0 else 0) * (m.model_size + 1e-9),
    ]
    
    best_placement = None
    best_score = float('inf')
    
    # Try each strategy with a quick greedy placement followed by local search
    for strategy in strategies:
        try:
            sorted_models = sorted(models, key=strategy, reverse=True)
            placement = fast_greedy_placement(sorted_models)
            placement = local_improvement(placement)
            
            score = calculate_max_kvpr(placement)
            if score < best_score:
                best_score = score
                best_placement = placement
                
        except Exception:
            continue
    
    # If all attempts failed, use a robust fallback
    if best_placement is None:
        try:
            # Use a more careful greedy approach
            placement = {gpu_id: [] for gpu_id in range(gpu_num)}
            gpu_sizes = [0] * gpu_num
            gpu_req_rates = [0.0] * gpu_num
            
            # Sort by demand/size ratio, but in descending order
            sorted_models = sorted(models, 
                                 key=lambda m: (m.req_rate / m.slo if m.slo > 0 else 0) / 
                                             (m.model_size + 1e-9), 
                                 reverse=True)
            
            for model in sorted_models:
                # Find the best GPU considering future placement
                best_gpu = min(range(gpu_num), 
                             key=lambda i: (calculate_kvpr(placement[i] + [model]) 
                                          if model.model_size + sum(m.model_size for m in placement[i]) <= GPU_MEM_SIZE - 0.1
                                          else 1e6))
                
                if best_gpu >= 0 and model.model_size + sum(m.model_size for m in placement[best_gpu]) <= GPU_MEM_SIZE - 0.1:
                    placement[best_gpu].append(model)
                    gpu_sizes[best_gpu] += model.model_size
                    gpu_req_rates[best_gpu] += model.req_rate / model.slo if model.slo > 0 else 0
                else:
                    # Place on least utilized GPU
                    best_gpu = min(range(gpu_num), key=lambda i: gpu_sizes[i])
                    placement[best_gpu].append(model)
                    gpu_sizes[best_gpu] += model.model_size
                    gpu_req_rates[best_gpu] += model.req_rate / model.slo if model.slo > 0 else 0
            
            # Final local improvement
            best_placement = local_improvement(placement)
        except Exception:
            # Last resort: simple greedy
            placement = {gpu_id: [] for gpu_id in range(gpu_num)}
            gpu_sizes = [0] * gpu_num
            sorted_models = sorted(models, key=lambda m: m.model_size, reverse=True)
            for model in sorted_models:
                best_gpu = max(range(gpu_num), key=lambda i: GPU_MEM_SIZE - gpu_sizes[i])
                placement[best_gpu].append(model)
                gpu_sizes[best_gpu] += model.model_size
            best_placement = placement
    
    # Clean up empty GPUs and return
    result = {gpu_id: models for gpu_id, models in best_placement.items() if models}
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
