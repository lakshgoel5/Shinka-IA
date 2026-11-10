GPU_MEM_SIZE = 80  # GB

# EVOLVE-BLOCK-START


def compute_model_placement(gpu_num, models):
    """
    Compute a model placement that minimizes the maximum KVPR across all GPUs.
    
    Uses a simulated annealing approach:
    1. Start with greedy initialization sorted by size ratio
    2. Apply simulated annealing with multiple neighborhood operators
    3. Uses adaptive cooling to escape local optima
    4. Neighborhood includes swap and move operations
    """
    if not models:
        return {i: [] for i in range(gpu_num)}
    
    import random
    import math
    random.seed(42)
    
    def compute_max_kvpr(placement):
        """Compute maximum KVPR across all occupied GPUs"""
        max_kvpr = 0
        for gpu_id in range(gpu_num):
            if placement[gpu_id]:
                total_size = sum(m.model_size for m in placement[gpu_id])
                total_req_rate = sum(m.req_rate / m.slo for m in placement[gpu_id])
                memory_left = GPU_MEM_SIZE - total_size
                if memory_left > 0:
                    kvpr = total_req_rate / memory_left
                    max_kvpr = max(max_kvpr, kvpr)
                else:
                    return 1e6  # Penalty for overfull GPUs
        return max_kvpr if max_kvpr > 0 else 1e6
    
    def compute_gpu_kvpr(models):
        """Compute KVPR for a list of models"""
        if not models:
            return 0
        total_size = sum(m.model_size for m in models)
        total_req_rate = sum(m.req_rate / m.slo for m in models)
        memory_left = GPU_MEM_SIZE - total_size
        return total_req_rate / memory_left if memory_left > 0 else 1e6
    
    def greedy_initialization(models):
        """Create initial placement using size-based sorting"""
        # Sort models by size (larger first for better packing)
        sorted_models = sorted(models, key=lambda m: m.model_size, reverse=True)
        
        placement = {gpu_id: [] for gpu_id in range(gpu_num)}
        gpu_memory = [GPU_MEM_SIZE for _ in range(gpu_num)]
        gpu_req_rates = [0.0 for _ in range(gpu_num)]
        
        for model in sorted_models:
            # Find best GPU to place this model
            best_gpu = None
            min_potential_max_kvpr = float('inf')
            
            # Try all GPUs that can accommodate this model
            for gpu_id in range(gpu_num):
                if model.model_size <= gpu_memory[gpu_id]:
                    # Simulate adding model to GPU
                    temp_memory = gpu_memory[:]
                    temp_req_rates = gpu_req_rates[:]
                    temp_memory[gpu_id] -= model.model_size
                    temp_req_rates[gpu_id] += model.req_rate / model.slo
                    
                    # Compute what max KVPR would be with this addition
                    potential_max_kvpr = 0
                    for i in range(gpu_num):
                        if temp_memory[i] < GPU_MEM_SIZE and temp_memory[i] > 0:
                            kvpr = temp_req_rates[i] / temp_memory[i]
                            potential_max_kvpr = max(potential_max_kvpr, kvpr)
                    
                    if potential_max_kvpr < min_potential_max_kvpr:
                        min_potential_max_kvpr = potential_max_kvpr
                        best_gpu = gpu_id
            
            # Fallback: assign to any available GPU
            if best_gpu is None:
                for gpu_id in range(gpu_num):
                    if model.model_size <= gpu_memory[gpu_id]:
                        best_gpu = gpu_id
                        break
            
            # Final fallback to first GPU
            if best_gpu is None:
                best_gpu = 0
            
            # Make actual assignment
            placement[best_gpu].append(model)
            gpu_memory[best_gpu] -= model.model_size
            gpu_req_rates[best_gpu] += model.req_rate / model.slo
        
        return placement
    
    # Initialize with greedy placement
    placement = greedy_initialization(models)
    current_max_kvpr = compute_max_kvpr(placement)
    
    # Simulated Annealing parameters
    max_iterations = 1000
    max_no_improvement = 100
    temperature = 1000.0
    cooling_rate = 0.95
    min_temperature = 1e-8
    no_improvement_count = 0
    
    def acceptance_probability(old_cost, new_cost, temp):
        """Calculate acceptance probability with temperature"""
        if new_cost < old_cost:
            return 1.0
        return math.exp((old_cost - new_cost) / temp)
    
    iteration = 0
    
    while no_improvement_count < max_no_improvement and iteration < max_iterations:
        iteration += 1
        
        moved = False
        # Try several neighborhood moves in each iteration
        for _ in range(50):  # Number of tries per iteration
            # Choose random operation type
            op_type = random.randint(1, 3)
            
            if op_type == 1:  # Swap operation
                # Pick two random GPUs with models
                used_gpus = [gpu_id for gpu_id in range(gpu_num) if placement[gpu_id]]
                if len(used_gpus) >= 2:
                    gpu_a, gpu_b = random.sample(used_gpus, 2)
                    if placement[gpu_a] and placement[gpu_b]:
                        model_a = random.choice(placement[gpu_a])
                        model_b = random.choice(placement[gpu_b])
                        
                        # Check if swap is valid
                        mem_a_after = sum(m.model_size for m in placement[gpu_a]) - model_a.model_size + model_b.model_size
                        mem_b_after = sum(m.model_size for m in placement[gpu_b]) - model_b.model_size + model_a.model_size
                        
                        if mem_a_after <= GPU_MEM_SIZE and mem_b_after <= GPU_MEM_SIZE:
                            # Perform swap
                            temp_placement = {k: list(v) for k, v in placement.items()}
                            temp_placement[gpu_a].remove(model_a)
                            temp_placement[gpu_a].append(model_b)
                            temp_placement[gpu_b].remove(model_b)
                            temp_placement[gpu_b].append(model_a)
                            
                            new_max_kvpr = compute_max_kvpr(temp_placement)
                            
                            if new_max_kvpr < current_max_kvpr or \
                               acceptance_probability(current_max_kvpr, new_max_kvpr, temperature) > random.random():
                                placement = temp_placement
                                current_max_kvpr = new_max_kvpr
                                moved = True
                                no_improvement_count = 0  # Reset counter
                                break
            
            elif op_type == 2:  # Move single model
                # Pick a GPU with models
                used_gpus = [gpu_id for gpu_id in range(gpu_num) if placement[gpu_id]]
                if used_gpus:
                    gpu_id = random.choice(used_gpus)
                    if len(placement[gpu_id]) > 1:
                        model = random.choice(placement[gpu_id])
                        
                        # Try moving to another GPU
                        dest_gpu = random.randint(0, gpu_num - 1)
                        if dest_gpu != gpu_id and \
                           model.model_size <= GPU_MEM_SIZE - sum(m.model_size for m in placement[dest_gpu]):
                            
                            temp_placement = {k: list(v) for k, v in placement.items()}
                            temp_placement[gpu_id].remove(model)
                            temp_placement[dest_gpu].append(model)
                            
                            new_max_kvpr = compute_max_kvpr(temp_placement)
                            
                            if new_max_kvpr < current_max_kvpr or \
                               acceptance_probability(current_max_kvpr, new_max_kvpr, temperature) > random.random():
                                placement = temp_placement
                                current_max_kvpr = new_max_kvpr
                                moved = True
                                no_improvement_count = 0  # Reset counter
                                break
            
            elif op_type == 3:  # Move single model to different GPU 
                # Pick a GPU with models (but only if it has more than 1 model)
                used_gpus = [gpu_id for gpu_id in range(gpu_num) if placement[gpu_id]]
                if used_gpus:
                    gpu_id = random.choice(used_gpus)
                    if len(placement[gpu_id]) >= 1:
                        model = random.choice(placement[gpu_id])
                        
                        # Try moving to a better GPU
                        best_dest_gpu = None
                        best_new_max_kvpr = current_max_kvpr
                        for dest_gpu in range(gpu_num):
                            if dest_gpu != gpu_id and \
                               model.model_size <= GPU_MEM_SIZE - sum(m.model_size for m in placement[dest_gpu]):
                                
                                # Test moving to this GPU
                                temp_placement = {k: list(v) for k, v in placement.items()}
                                temp_placement[gpu_id].remove(model)
                                temp_placement[dest_gpu].append(model)
                                
                                new_max_kvpr = compute_max_kvpr(temp_placement)
                                
                                if new_max_kvpr < best_new_max_kvpr:
                                    best_new_max_kvpr = new_max_kvpr
                                    best_dest_gpu = dest_gpu
                        
                        # Perform beneficial move
                        if best_dest_gpu is not None and best_new_max_kvpr < current_max_kvpr:
                            placement[gpu_id].remove(model)
                            placement[best_dest_gpu].append(model)
                            current_max_kvpr = best_new_max_kvpr
                            moved = True
                            no_improvement_count = 0  # Reset counter
                            break
        
        # Cooling schedule
        if not moved:
            no_improvement_count += 1
        temperature *= cooling_rate
        if temperature < min_temperature:
            temperature = min_temperature
    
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
