GPU_MEM_SIZE = 80  # GB

# EVOLVE-BLOCK-START


def compute_model_placement(gpu_num, models):
    """
    Compute a model placement that minimizes the maximum KVPR across all GPUs.
    Uses a greedy constructive approach with multi-start local search.
    
    Approach:
    1. Multi-start greedy with multiple sorting heuristics to get diverse starting points
    2. Fast local search focusing on beneficial moves to minimize max KVPR
    3. Robust error handling and early termination for timeout safety
    
    Args:
        gpu_num: Number of GPUs
        models: List of models to place

    Returns:
        A placement of models to GPUs that minimizes max KVPR
    """
    import random
    random.seed(42)
    
    def calculate_gpu_kvpr(gpu_models):
        """Calculate KVPR for a single GPU's models"""
        if not gpu_models:
            return 0
        total_mem = sum(m.model_size for m in gpu_models)
        total_req_rate = sum(m.req_rate / m.slo for m in gpu_models)
        if total_mem >= GPU_MEM_SIZE:
            return 1e6
        if total_mem < GPU_MEM_SIZE and total_req_rate > 0:
            return total_req_rate / (GPU_MEM_SIZE - total_mem)
        return 1e6
    
    def calculate_max_kvpr(placement):
        """Calculate the maximum KVPR across all GPUs in the placement"""
        max_kvpr = 0
        for gpu_id, gpu_models in placement.items():
            kvpr = calculate_gpu_kvpr(gpu_models)
            max_kvpr = max(max_kvpr, kvpr)
        return max_kvpr
    
    # Multi-start greedy with different heuristics
    best_placement = None
    best_score = float('inf')
    
    # Heuristic 1: High demand models first (req_rate/slo ratio)
    sorted_models_h1 = sorted(models, key=lambda m: m.req_rate / m.slo, reverse=True)
    
    # Heuristic 2: Large models first  
    sorted_models_h2 = sorted(models, key=lambda m: m.model_size, reverse=True)
    
    # Heuristic 3: Size * req_rate/slo 
    sorted_models_h3 = sorted(models, key=lambda m: m.model_size * (m.req_rate / m.slo), reverse=True)
    
    # Heuristic 4: Low size, high demand
    sorted_models_h4 = sorted(models, key=lambda m: (m.req_rate / m.slo) / (m.model_size + 1), reverse=True)
    
    heuristics = [
        sorted_models_h1,
        sorted_models_h2,
        sorted_models_h3,
        sorted_models_h4
    ]
    
    # Try each heuristic and pick the best result
    for i, sorted_models in enumerate(heuristics):
        try:
            placement = {gpu_id: [] for gpu_id in range(gpu_num)}
            gpu_memory = [0] * gpu_num
            gpu_req_rates = [0.0] * gpu_num
            
            # Greedy assignment
            for model in sorted_models:
                best_gpu = None
                best_new_max_kvpr = float('inf')
                
                for gpu_id in range(gpu_num):
                    if gpu_memory[gpu_id] + model.model_size <= GPU_MEM_SIZE:
                        # Calculate new KVPR for this GPU
                        new_req_rate = gpu_req_rates[gpu_id] + model.req_rate / model.slo
                        new_mem = gpu_memory[gpu_id] + model.model_size
                        
                        if new_mem < GPU_MEM_SIZE:
                            new_gpu_kvpr = new_req_rate / (GPU_MEM_SIZE - new_mem)
                            
                            # Simulate adding model to calculate new max KVPR
                            temp_placement = {}
                            for g_id in range(gpu_num):
                                temp_placement[g_id] = list(placement[g_id])
                            temp_placement[gpu_id].append(model)
                            
                            new_max_kvpr = calculate_max_kvpr(temp_placement)
                            
                            if new_max_kvpr < best_new_max_kvpr:
                                best_new_max_kvpr = new_max_kvpr
                                best_gpu = gpu_id
                
                if best_gpu is not None:
                    placement[best_gpu].append(model)
                    gpu_memory[best_gpu] += model.model_size
                    gpu_req_rates[best_gpu] += model.req_rate / model.slo
                else:
                    # Fallback: place on first available
                    for gpu_id in range(gpu_num):
                        if gpu_memory[gpu_id] + model.model_size <= GPU_MEM_SIZE:
                            placement[gpu_id].append(model)
                            gpu_memory[gpu_id] += model.model_size
                            gpu_req_rates[gpu_id] += model.req_rate / model.slo
                            break
            
            # Local search optimization 
            current_placement = {gpu_id: list(models) for gpu_id, models in placement.items()}
            current_score = calculate_max_kvpr(current_placement)
            
            # Limited local search - try 30 swaps max to prevent timeout
            for _ in range(30):
                improved = False
                
                # Collect models with their current GPU
                model_info = []
                for gpu_id, gpu_models in current_placement.items():
                    for model in gpu_models:
                        model_info.append((gpu_id, model))
                
                random.shuffle(model_info)
                
                # Try swapping pairs
                for i in range(min(len(model_info), 10)):  # Limit to 10 checks
                    gpu1, model1 = model_info[i]
                    for j in range(i+1, len(model_info)):
                        gpu2, model2 = model_info[j]
                        if gpu1 == gpu2:
                            continue
                        
                        # Check if swap would be valid
                        mem1 = sum(m.model_size for m in current_placement[gpu1] if m != model1) + model2.model_size
                        mem2 = sum(m.model_size for m in current_placement[gpu2] if m != model2) + model1.model_size
                        
                        if mem1 <= GPU_MEM_SIZE and mem2 <= GPU_MEM_SIZE:
                            # Perform swap
                            temp_placement = {gpu_id: list(models) for gpu_id, models in current_placement.items()}
                            temp_placement[gpu1].remove(model1)
                            temp_placement[gpu2].remove(model2)
                            temp_placement[gpu1].append(model2)
                            temp_placement[gpu2].append(model1)
                            
                            # Validate new placement
                            valid = True
                            for g_id, g_models in temp_placement.items():
                                if sum(m.model_size for m in g_models) > GPU_MEM_SIZE:
                                    valid = False
                                    break
                            
                            if valid:
                                new_score = calculate_max_kvpr(temp_placement)
                                if new_score < current_score:
                                    current_placement = temp_placement
                                    current_score = new_score
                                    improved = True
                                    break  # Take first improvement
                    
                    if improved:
                        break  # Move to next round after improvement
                
                if not improved:
                    break  # No improvement found
            
            # Update best solution
            if current_score < best_score:
                best_score = current_score
                best_placement = current_placement
                
        except Exception:
            # Continue with next heuristic if this fails
            continue
    
    # Return best placement found or fallback to basic greedy
    if best_placement is None:
        # Basic greedy as fallback
        placement = {gpu_id: [] for gpu_id in range(gpu_num)}
        gpu_memory = [0] * gpu_num
        gpu_req_rates = [0.0] * gpu_num
        
        sorted_models = sorted(models, key=lambda m: m.req_rate / m.slo, reverse=True)
        for model in sorted_models:
            best_gpu = None
            for gpu_id in range(gpu_num):
                if gpu_memory[gpu_id] + model.model_size <= GPU_MEM_SIZE:
                    best_gpu = gpu_id
                    break
            if best_gpu is not None:
                placement[best_gpu].append(model)
                gpu_memory[best_gpu] += model.model_size
                gpu_req_rates[best_gpu] += model.req_rate / model.slo
        
        return placement
    
    # Clean up empty GPUs
    final_placement = {gpu_id: models for gpu_id, models in best_placement.items() if models}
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
