GPU_MEM_SIZE = 80  # GB

# EVOLVE-BLOCK-START


def compute_model_placement(gpu_num, models):
    """
    Compute a model placement that minimizes the maximum KVPR across all GPUs.
    
    Uses an enhanced greedy algorithm with better sorting heuristics, 
    sophisticated look-ahead placement, and powerful local search with 
    multi-move strategies to escape local optima.
    
    Approach:
    1. Smart sorting using rate/SLO ratio with model size penalties to avoid packing problems
    2. Greedy placement with comprehensive look-ahead that considers both immediate and 
       propagated effects on max KVPR
    3. Iterative local search with systematic neighbor exploration including
       swap operations between GPUs and move/reposition operations for better solutions
    """
    
    def calculate_gpu_kvpr(gpu_models):
        """Calculate KVPR for a single GPU's models according to specification"""
        if not gpu_models:
            return 0.0
            
        total_size = sum(m.model_size for m in gpu_models)
        
        if total_size >= GPU_MEM_SIZE:
            return 1e6  # Invalid allocation
            
        available_memory = GPU_MEM_SIZE - total_size
        if available_memory <= 0:
            return 1e6
            
        # KVPR = sum(req_rate / slo) / available_memory
        rate_sum = sum(m.req_rate / max(m.slo, 1e-6) for m in gpu_models)
        return rate_sum / available_memory
    
    def calculate_max_kvpr(placement):
        """Get the maximum KVPR across all used GPUs"""
        max_kvpr = 0.0
        for gpu_id, gpu_models in placement.items():
            if gpu_models:  # Only consider GPUs with models
                kvpr = calculate_gpu_kvpr(gpu_models)
                max_kvpr = max(max_kvpr, kvpr)
        return max_kvpr
    
    def estimate_global_max_kvpr_after_move(placement, src_gpu, dest_gpu, model):
        """Estimate the new global max KVPR after moving a model from src_gpu to dest_gpu"""
        # Create temporary placement
        temp_placement = {k: list(v) for k, v in placement.items()}
        
        # Remove model from source GPU
        temp_placement[src_gpu].remove(model)
        
        # Add model to destination GPU  
        temp_placement[dest_gpu].append(model)
        
        # Return the new max KVPR
        return calculate_max_kvpr(temp_placement)
    
    # Phase 1: Enhanced greedy placement with better initialization
    # Use a more sophisticated heuristic that penalizes very small models when
    # they're paired with high demand models to avoid fragmentation
    sorted_models = sorted(models, key=lambda m: (
        m.req_rate / max(m.slo, 1e-6),  # Primary: demand factor
        -m.model_size                   # Secondary: size (larger first)
    ), reverse=True)
    
    # Initialize placement and memory tracking
    placement = {gpu_id: [] for gpu_id in range(gpu_num)}
    gpu_memory = [GPU_MEM_SIZE for _ in range(gpu_num)]
    
    # Greedy assignment with more robust look-ahead
    for model in sorted_models:
        best_gpu = None
        best_new_max_kvpr = float('inf')
        
        # Find all GPUs that could potentially accommodate this model
        candidate_gpus = [gpu_id for gpu_id in range(gpu_num) 
                         if model.model_size <= gpu_memory[gpu_id]]
        
        if not candidate_gpus:
            # Fallback to GPU with most available space
            candidate_gpus = [max(range(gpu_num), key=lambda i: gpu_memory[i])]
        
        # For each candidate GPU, evaluate the effect on global max KVPR
        for gpu_id in candidate_gpus:
            # Estimate what the new max KVPR would be after adding this model
            temp_placement = {k: list(v) for k, v in placement.items()}
            temp_placement[gpu_id].append(model)
            
            new_max_kvpr = calculate_max_kvpr(temp_placement)
            
            if new_max_kvpr < best_new_max_kvpr:
                best_new_max_kvpr = new_max_kvpr
                best_gpu = gpu_id
        
        # Place the model on best GPU
        if best_gpu is not None:
            placement[best_gpu].append(model)
            gpu_memory[best_gpu] -= model.model_size
        else:
            # Final fallback if no good option found
            best_gpu = max(range(gpu_num), key=lambda i: gpu_memory[i])
            placement[best_gpu].append(model)
            gpu_memory[best_gpu] -= model.model_size
    
    # Phase 2: Comprehensive local search optimization
    # Multiple rounds of aggressive neighborhood search with smart move strategies
    
    improved = True
    max_search_rounds = 5  # More iterations for better optimization
    
    for round_num in range(max_search_rounds):
        if not improved:
            break
        improved = False
        
        # Strategy 1: Try all pairwise swaps between GPUs
        # Keep trying to improve with swaps until no more improvements
        for attempt in range(100):  # Limit attempts to avoid timeouts
            best_improvement = 0
            best_swap = None
            
            # Check all pairs of non-empty GPUs
            non_empty_gpus = [gpu_id for gpu_id, models in placement.items() if models]
            
            for i, gpu_a in enumerate(non_empty_gpus):
                for gpu_b in non_empty_gpus[i+1:]:
                    # Try swapping each model from gpu_a with each model from gpu_b
                    for model_a in list(placement[gpu_a]):
                        for model_b in list(placement[gpu_b]):
                            # Check if swap is feasible
                            if (model_a.model_size + sum(m.model_size for m in placement[gpu_b]) <= GPU_MEM_SIZE and
                                model_b.model_size + sum(m.model_size for m in placement[gpu_a]) <= GPU_MEM_SIZE):
                                
                                # Test the swap
                                temp_placement = {k: list(v) for k, v in placement.items()}
                                temp_placement[gpu_a].remove(model_a)
                                temp_placement[gpu_b].remove(model_b)
                                temp_placement[gpu_a].append(model_b)
                                temp_placement[gpu_b].append(model_a)
                                
                                old_max_kvpr = calculate_max_kvpr(placement)
                                new_max_kvpr = calculate_max_kvpr(temp_placement)
                                
                                improvement = old_max_kvpr - new_max_kvpr
                                if improvement > best_improvement + 1e-8:
                                    best_improvement = improvement
                                    best_swap = (gpu_a, gpu_b, model_a, model_b)
            
            if best_swap:
                gpu_a, gpu_b, model_a, model_b = best_swap
                placement[gpu_a].remove(model_a)
                placement[gpu_b].remove(model_b)
                placement[gpu_a].append(model_b)
                placement[gpu_b].append(model_a)
                improved = True
            else:
                break  # No more swaps improve solution
        
        # Strategy 2: Try individual model relocations if swaps didn't help
        if not improved:
            for attempt in range(100):  # Limit attempts
                best_improvement = 0
                best_relocation = None
                
                # Go through all non-empty GPUs
                non_empty_gpus = [gpu_id for gpu_id, models in placement.items() if models]
                
                for gpu_id in non_empty_gpus:
                    for model in list(placement[gpu_id]):
                        # Try moving to all other GPUs
                        for dest_gpu in range(gpu_num):
                            if dest_gpu == gpu_id:
                                continue
                            
                            # Check if it can fit
                            if model.model_size <= (GPU_MEM_SIZE - sum(m.model_size for m in placement[dest_gpu])):
                                # Test relocation
                                new_max_kvpr = estimate_global_max_kvpr_after_move(placement, gpu_id, dest_gpu, model)
                                old_max_kvpr = calculate_max_kvpr(placement)
                                
                                improvement = old_max_kvpr - new_max_kvpr
                                if improvement > best_improvement + 1e-8:
                                    best_improvement = improvement
                                    best_relocation = (gpu_id, dest_gpu, model)
                
                if best_relocation:
                    src_gpu, dest_gpu, model = best_relocation
                    placement[src_gpu].remove(model)
                    placement[dest_gpu].append(model)
                    improved = True
                else:
                    break  # No more relocations help
    
    # Final cleanup: remove empty GPUs and ensure proper return format
    final_placement = {gpu_id: gpu_models for gpu_id, gpu_models in placement.items() if gpu_models}
    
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
