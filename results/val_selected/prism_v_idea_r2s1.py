GPU_MEM_SIZE = 80  # GB

# EVOLVE-BLOCK-START


def compute_model_placement(gpu_num, models):
    """
    Multi-start local search with randomized model ordering to minimize maximum KVPR.
    
    Uses multiple random starts with different model orderings, applies greedy assignment,
    then performs targeted swapping operations between GPUs to reduce maximum KVPR.
    """
    
    import random
    
    def compute_kvpr(gpu_models):
        """Compute KVPR for a single GPU's models."""
        if not gpu_models:
            return 0
        total_req_rate = sum(m.req_rate / m.slo for m in gpu_models)
        total_size = sum(m.model_size for m in gpu_models)
        remaining_mem = GPU_MEM_SIZE - total_size
        if remaining_mem <= 0:
            return float('inf')
        return total_req_rate / remaining_mem
    
    def compute_max_kvpr(placement):
        """Compute maximum KVPR across all GPUs in placement."""
        max_kvpr = 0
        for gpu_id, gpu_models in placement.items():
            if gpu_models:
                current_kvpr = compute_kvpr(gpu_models)
                max_kvpr = max(max_kvpr, current_kvpr)
        return max_kvpr
    
    def greedy_assign(models, gpu_num, random_order=False):
        """Create initial placement using greedy method."""
        placement = {gpu_id: [] for gpu_id in range(gpu_num)}
        gpu_memory = [GPU_MEM_SIZE for _ in range(gpu_num)]
        
        # Optionally shuffle models for variety in assignments
        if random_order:
            shuffled_models = list(models)
            random.shuffle(shuffled_models)
            assigned_models = shuffled_models
        else:
            # Sort by model size (largest first) for initial placement
            assigned_models = sorted(models, key=lambda m: m.model_size, reverse=True)
        
        # Greedily assign each model to the GPU that minimizes KVPR when adding it
        for model in assigned_models:
            best_gpu = None
            min_new_kvpr = float('inf')
            
            # Try placing on each GPU
            for gpu_id in range(gpu_num):
                # Skip if not enough memory
                if model.model_size > gpu_memory[gpu_id]:
                    continue
                
                # Calculate new KVPR for this GPU if we add this model
                temp_models = placement[gpu_id] + [model]
                temp_kvpr = compute_kvpr(temp_models)
                
                if temp_kvpr < min_new_kvpr:
                    min_new_kvpr = temp_kvpr
                    best_gpu = gpu_id
            
            # Place on best GPU
            if best_gpu is not None:
                placement[best_gpu].append(model)
                gpu_memory[best_gpu] -= model.model_size
            else:
                # Fallback: place on least loaded GPU that can fit it
                best_gpu = min(range(gpu_num), key=lambda g: gpu_memory[g])
                if model.model_size <= gpu_memory[best_gpu]:
                    placement[best_gpu].append(model)
                    gpu_memory[best_gpu] -= model.model_size
        
        return placement
    
    def optimize_placement(placement, gpu_num):
        """Apply local optimization to reduce maximum KVPR through swapping."""
        improved = True
        max_iterations = 50
        iterations = 0
        
        while improved and iterations < max_iterations:
            improved = False
            iterations += 1
            
            # Get GPUs with KVPR values
            gpu_kvprs = [(gpu_id, compute_kvpr(placement[gpu_id])) for gpu_id in range(gpu_num) if placement[gpu_id]]
            # Sort by KVPR descending to process high-KVPR GPUs first
            gpu_kvprs.sort(key=lambda x: x[1], reverse=True)
            
            # Focus on GPUs with highest KVPR for swapping operations
            for gpu_id, kvpr in gpu_kvprs[:min(3, len(gpu_kvprs))]:
                if not placement[gpu_id]:
                    continue
                
                # Try swapping models within this GPU with models from other GPUs
                # But only if it leads to a reduction in MAX KVPR
                for i, model1 in enumerate(placement[gpu_id][:]):  # Copy to avoid modification issues
                    # Try swapping with each model in other GPUs
                    for target_gpu in range(gpu_num):
                        if target_gpu == gpu_id or not placement[target_gpu]:
                            continue
                        
                        for j, model2 in enumerate(placement[target_gpu][:]):  # Copy to avoid modification issues
                            # Check if swap is valid (both models should fit)
                            if (model1.model_size <= (GPU_MEM_SIZE - sum(m.model_size for m in placement[target_gpu]) + model2.model_size) and
                                model2.model_size <= (GPU_MEM_SIZE - sum(m.model_size for m in placement[gpu_id]) + model1.model_size)):
                                
                                # Create candidate placement
                                new_placement = {}
                                for g_id, gpus in placement.items():
                                    new_placement[g_id] = list(gpus)
                                
                                # Perform swap
                                new_placement[gpu_id][i], new_placement[target_gpu][j] = new_placement[target_gpu][j], new_placement[gpu_id][i]
                                
                                # Check if this reduces the maximum KVPR
                                old_max = compute_max_kvpr(placement)
                                new_max = compute_max_kvpr(new_placement)
                                
                                # Only accept moves that definitely reduce max KVPR
                                if new_max < old_max:
                                    placement = new_placement
                                    improved = True
                                    break
                        if improved:
                            break
                    if improved:
                        break
                if improved:
                    break
        
        return placement
    
    def validate_and_fix_placement(placement, models):
        """Ensure all models are placed and fix any issues."""
        placed_ids = set()
        for gpu_id, gpu_models in placement.items():
            for m in gpu_models:
                placed_ids.add(id(m))
        
        all_ids = set(id(m) for m in models)
        if placed_ids != all_ids:
            # Reassign missing models to least loaded GPUs
            unplaced = [m for m in models if id(m) not in placed_ids]
            for model in unplaced:
                best_gpu = min(range(gpu_num), key=lambda g: sum(m.model_size for m in placement[g]))
                if model.model_size <= (GPU_MEM_SIZE - sum(m.model_size for m in placement[best_gpu])):
                    placement[best_gpu].append(model)
        
        return placement
    
    # Multi-start approach with different randomizations
    best_placement = None
    best_max_kvpr = float('inf')
    
    # Run multiple starts with different shuffles
    num_starts = 10
    for start in range(num_starts):
        # Initialize with different random orderings
        random.seed(start * 42)  # Ensure deterministic behavior
        placement = greedy_assign(models, gpu_num, random_order=True)
        
        # Apply local optimization
        placement = optimize_placement(placement, gpu_num)
        
        # Evaluate this placement
        current_max_kvpr = compute_max_kvpr(placement)
        
        # Keep the best placement found so far
        if current_max_kvpr < best_max_kvpr:
            best_max_kvpr = current_max_kvpr
            best_placement = placement
    
    # If we failed to create any valid placement, fall back to a simple greedy
    if best_placement is None:
        placement = greedy_assign(models, gpu_num, random_order=False)
        placement = optimize_placement(placement, gpu_num)
        best_placement = placement
    
    # Final validation
    best_placement = validate_and_fix_placement(best_placement, models)
    
    return best_placement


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
