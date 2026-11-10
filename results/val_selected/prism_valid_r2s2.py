GPU_MEM_SIZE = 80  # GB

# EVOLVE-BLOCK-START
def compute_model_placement(gpu_num, models):
    """
    Compute a model placement that minimizes the maximum KVPR across all GPUs.
    Uses a constructive heuristic with simulated annealing-like local search.
    Approach:
    1. Initialize with a greedy algorithm using multiple sort strategies
    2. Apply a simulated annealing inspired local search with multiple move types
    3. Prioritize moves that significantly reduce max KVPR
    4. Use temperature-based acceptance for better escape from local optima
    
    Args:
        gpu_num: Number of GPUs
        models: List of models to place

    Returns:
        A placement of models to GPUs
    """
    import random
    import math
    
    def calculate_kvpr(placement):
        """Calculate maximum KVPR across all GPUs in placement."""
        max_kvpr = 0
        for gpu_id, gpu_models in placement.items():
            if not gpu_models:
                continue
            total_memory = sum(m.model_size for m in gpu_models)
            total_req_rate = sum(m.req_rate / m.slo for m in gpu_models)
            free_memory = GPU_MEM_SIZE - total_memory
            if free_memory <= 0:
                return 1e6  # Invalid state - no free memory
            kvpr = total_req_rate / free_memory
            max_kvpr = max(max_kvpr, kvpr)
        return max_kvpr
    
    def calculate_gpu_kvpr(gpu_models):
        """Calculate KVPR for a single GPU's models."""
        if not gpu_models:
            return 0
        total_memory = sum(m.model_size for m in gpu_models)
        total_req_rate = sum(m.req_rate / m.slo for m in gpu_models)
        free_memory = GPU_MEM_SIZE - total_memory
        if free_memory <= 0:
            return 1e6
        return total_req_rate / free_memory
    
    def get_best_initial_placement(models, gpu_num):
        """Generate multiple initial placements and pick the best."""
        strategies = [
            # Strategy 1: Sort by req_rate/slo ratio (efficiency)
            lambda x: sorted(x, key=lambda m: (m.req_rate / m.slo), reverse=True),
            # Strategy 2: Sort by model_size (largest first)
            lambda x: sorted(x, key=lambda m: m.model_size, reverse=True),
            # Strategy 3: Sort by size/req_rate/slo ratio (space efficiency)
            lambda x: sorted(x, key=lambda m: m.model_size / (m.req_rate / m.slo) if (m.req_rate / m.slo) > 0 else float('inf'), reverse=True),
            # Strategy 4: Random shuffle
            lambda x: random.sample(x, len(x)),
        ]
        
        best_placement = None
        best_score = float('inf')
        
        for strategy in strategies:
            try:
                sorted_models = strategy(models)
                placement = {gpu_id: [] for gpu_id in range(gpu_num)}
                memory_usage = [0] * gpu_num
                
                for model in sorted_models:
                    # Find best GPU that can fit the model
                    best_gpu = None
                    best_load = float('inf')
                    
                    for gpu_id in range(gpu_num):
                        if memory_usage[gpu_id] + model.model_size <= GPU_MEM_SIZE:
                            if memory_usage[gpu_id] < best_load:
                                best_load = memory_usage[gpu_id]
                                best_gpu = gpu_id
                    
                    if best_gpu is None:
                        best_gpu = min(range(gpu_num), key=lambda g: memory_usage[g])
                    
                    placement[best_gpu].append(model)
                    memory_usage[best_gpu] += model.model_size
                
                score = calculate_kvpr(placement)
                if score < best_score:
                    best_score = score
                    best_placement = {k: list(v) for k, v in placement.items()}
            except Exception:
                continue
        
        # Fallback to simple greedy if needed
        if best_placement is None:
            sorted_models = sorted(models, key=lambda m: (m.req_rate / m.slo), reverse=True)
            placement = {gpu_id: [] for gpu_id in range(gpu_num)}
            memory_usage = [0] * gpu_num
            for model in sorted_models:
                best_gpu = min(range(gpu_num), key=lambda g: memory_usage[g])
                placement[best_gpu].append(model)
                memory_usage[best_gpu] += model.model_size
            best_placement = placement
            
        return best_placement
    
    def get_valid_moves(placement, gpu_num):
        """Get all valid moves (swap or move operations)."""
        moves = []
        for from_gpu in range(gpu_num):
            if not placement[from_gpu]:
                continue
            for model in placement[from_gpu][:]:  # Copy to avoid modification during iteration
                # Try moving to other GPUs
                for to_gpu in range(gpu_num):
                    if to_gpu == from_gpu:
                        continue
                    # Check if move is valid
                    current_from_mem = sum(m.model_size for m in placement[from_gpu])
                    current_to_mem = sum(m.model_size for m in placement[to_gpu])
                    if (current_from_mem - model.model_size <= GPU_MEM_SIZE and
                        current_to_mem + model.model_size <= GPU_MEM_SIZE):
                        moves.append(('move', from_gpu, to_gpu, model))
                
                # Try swapping with models on other GPUs
                for to_gpu in range(gpu_num):
                    if to_gpu == from_gpu or not placement[to_gpu]:
                        continue
                    for to_model in placement[to_gpu][:]:
                        # Check if swap is valid
                        from_mem = sum(m.model_size for m in placement[from_gpu])
                        to_mem = sum(m.model_size for m in placement[to_gpu])
                        if (from_mem - model.model_size + to_model.model_size <= GPU_MEM_SIZE and
                            to_mem - to_model.model_size + model.model_size <= GPU_MEM_SIZE):
                            moves.append(('swap', from_gpu, to_gpu, model, to_model))
        return moves
    
    def get_improving_moves(placement, gpu_num):
        """Get moves that could potentially improve the solution."""
        moves = []
        current_kvpr = calculate_kvpr(placement)
        
        # For each valid move, evaluate if it reduces KVPR
        for move_type, from_gpu, to_gpu, model, *rest in get_valid_moves(placement, gpu_num):
            if move_type == 'move':
                # Create new placement
                new_placement = {k: list(v) for k, v in placement.items()}
                new_placement[from_gpu].remove(model)
                new_placement[to_gpu].append(model)
                new_kvpr = calculate_kvpr(new_placement)
                
                if new_kvpr < current_kvpr:
                    moves.append((move_type, from_gpu, to_gpu, model, new_kvpr))
                    
            elif move_type == 'swap':
                to_model = rest[0]
                # Create new placement  
                new_placement = {k: list(v) for k, v in placement.items()}
                new_placement[from_gpu].remove(model)
                new_placement[to_gpu].remove(to_model)
                new_placement[from_gpu].append(to_model)
                new_placement[to_gpu].append(model)
                new_kvpr = calculate_kvpr(new_placement)
                
                if new_kvpr < current_kvpr:
                    moves.append((move_type, from_gpu, to_gpu, model, to_model, new_kvpr))
        
        # Sort by improvement (best first)
        moves.sort(key=lambda x: x[-1] if len(x) > 5 else x[-1])
        return moves
    
    # Generate initial placement with multiple strategies
    placement = get_best_initial_placement(models, gpu_num)
    current_score = calculate_kvpr(placement)
    
    # Simulated annealing parameters
    max_iterations = 300
    initial_temp = 1000.0
    cooling_rate = 0.95
    min_temp = 1e-8
    
    iteration = 0
    temperature = initial_temp
    stagnation_count = 0
    max_stagnation = 50
    
    # Main optimization loop
    while iteration < max_iterations and temperature > min_temp:
        # Get improving moves (but also try some non-improving ones based on temperature)
        improving_moves = get_improving_moves(placement, gpu_num)
        
        # Accept any improvement or with probability based on temperature
        if improving_moves:
            # Try the best improving move
            move = improving_moves[0]
            if move[0] == 'move':
                _, from_gpu, to_gpu, model, _ = move
                new_placement = {k: list(v) for k, v in placement.items()}
                new_placement[from_gpu].remove(model)
                new_placement[to_gpu].append(model)
                placement = new_placement
                current_score = move[-1]
                stagnation_count = 0
            elif move[0] == 'swap':
                _, from_gpu, to_gpu, model, to_model, _ = move
                new_placement = {k: list(v) for k, v in placement.items()}
                new_placement[from_gpu].remove(model)
                new_placement[to_gpu].remove(to_model)
                new_placement[from_gpu].append(to_model)
                new_placement[to_gpu].append(model)
                placement = new_placement
                current_score = move[-1]
                stagnation_count = 0
        else:
            # No improving moves - randomly try some moves with probability based on temperature
            moves = get_valid_moves(placement, gpu_num)
            if moves:
                # Try some random moves based on temperature
                random.shuffle(moves)
                for move_type, from_gpu, to_gpu, model, *rest in moves[:5]:  # Try 5 random moves
                    try:
                        if move_type == 'move':
                            new_placement = {k: list(v) for k, v in placement.items()}
                            new_placement[from_gpu].remove(model)
                            new_placement[to_gpu].append(model)
                            new_score = calculate_kvpr(new_placement)
                            
                            # Accept with probability based on temperature
                            if new_score < current_score or random.random() < math.exp((current_score - new_score) / temperature):
                                placement = new_placement
                                current_score = new_score
                                stagnation_count = 0
                                break
                                
                        elif move_type == 'swap':
                            to_model = rest[0]
                            new_placement = {k: list(v) for k, v in placement.items()}
                            new_placement[from_gpu].remove(model)
                            new_placement[to_gpu].remove(to_model)
                            new_placement[from_gpu].append(to_model)
                            new_placement[to_gpu].append(model)
                            new_score = calculate_kvpr(new_placement)
                            
                            if new_score < current_score or random.random() < math.exp((current_score - new_score) / temperature):
                                placement = new_placement
                                current_score = new_score
                                stagnation_count = 0
                                break
                    except Exception:
                        continue
            stagnation_count += 1
            
        # Cooling schedule
        temperature *= cooling_rate
        iteration += 1
        
        # Early stopping if no improvement for a while
        if stagnation_count >= max_stagnation:
            break
    
    # Final cleanup - remove empty GPUs
    return {k: v for k, v in placement.items() if v}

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
