GPU_MEM_SIZE = 80  # GB

# EVOLVE-BLOCK-START

import random
import math
from collections import defaultdict

def compute_model_placement(gpu_num, models):
    """
    Compute a model placement that minimizes the maximum KVPR across all GPUs.
    Uses simulated annealing for optimization.
    """

    def calculate_kvpr(memory_used, req_rate_slo_sum):
        """Calculate KVPR for a GPU given memory used and total request rate/SLO"""
        free_memory = GPU_MEM_SIZE - memory_used
        if free_memory <= 0:
            return float('inf')
        return req_rate_slo_sum / free_memory if free_memory > 0 else float('inf')

    def get_max_kvpr(placement):
        """Calculate the maximum KVPR across all GPUs in the placement"""
        max_kvpr = 0
        for gpu_id in range(gpu_num):
            if gpu_id in placement and placement[gpu_id]:
                memory_used = sum(model.model_size for model in placement[gpu_id])
                req_rate_slo_sum = sum(model.req_rate / model.slo for model in placement[gpu_id])
                gpu_kvpr = calculate_kvpr(memory_used, req_rate_slo_sum)
                max_kvpr = max(max_kvpr, gpu_kvpr)
        return max_kvpr if max_kvpr > 0 else float('inf')

    def initial_placement(models, gpu_num):
        """Create initial placement using a more sophisticated greedy approach"""
        # Calculate a priority score for each model (higher is better for placement)
        # We want to place larger models or high-throughput models strategically
        def calculate_priority(model):
            # Priority based on req_rate/slo ratio normalized by model_size
            # This helps balance between throughput and memory usage
            if model.model_size > 0:
                return (model.req_rate / model.slo) / model.model_size
            return 0

        # Sort models by priority in descending order
        sorted_models = sorted(models, key=calculate_priority, reverse=True)

        # Initialize placement
        placement = defaultdict(list)
        gpu_memory = [0] * gpu_num
        gpu_req_rate_slo = [0.0] * gpu_num

        # Assign each model to a GPU based on capacity and load
        for model in sorted_models:
            # First try to find a GPU with enough space
            best_gpu = None
            best_score = float('inf')

            # Check all GPUs for the best fit
            for gpu_id in range(gpu_num):
                if gpu_memory[gpu_id] + model.model_size <= GPU_MEM_SIZE:
                    # Calculate what this would add to our maximum KVPR if placed here
                    old_memory = gpu_memory[gpu_id]
                    old_req_rate_slo = gpu_req_rate_slo[gpu_id]

                    new_memory = old_memory + model.model_size
                    new_req_rate_slo = old_req_rate_slo + (model.req_rate / model.slo)

                    # Estimate the resulting KVPR contribution
                    old_kvpr = calculate_kvpr(old_memory, old_req_rate_slo)
                    new_kvpr = calculate_kvpr(new_memory, new_req_rate_slo)

                    # Use a better heuristic:
                    # Try to minimize the increase in maximum KVPR,
                    # prefer placing on GPUs with potentially low KVPR,
                    # avoid pushing already loaded GPUs to even higher KVPR
                    if old_kvpr == float('inf'):
                        # This GPU was already at capacity
                        score = new_kvpr if new_kvpr < float('inf') else 1e10
                    else:
                        # Consider how much the KVPR increases from this addition
                        kvpr_increase = new_kvpr - old_kvpr if new_kvpr != float('inf') else float('inf')
                        score = kvpr_increase

                    if score < best_score:
                        best_score = score
                        best_gpu = gpu_id

            # If we found a suitable GPU, assign the model
            if best_gpu is not None:
                placement[best_gpu].append(model)
                gpu_memory[best_gpu] += model.model_size
                gpu_req_rate_slo[best_gpu] += model.req_rate / model.slo
            else:
                # Fallback: put on the GPU with the most available space
                # But ensure this GPU isn't going to overflow
                best_gpu = max(range(gpu_num), key=lambda x: GPU_MEM_SIZE - gpu_memory[x])
                if gpu_memory[best_gpu] + model.model_size <= GPU_MEM_SIZE:
                    placement[best_gpu].append(model)
                    gpu_memory[best_gpu] += model.model_size
                    gpu_req_rate_slo[best_gpu] += model.req_rate / model.slo
                else:
                    # Last resort: just put it anywhere if it doesn't matter
                    # This shouldn't happen in practice if our algorithm is working properly
                    best_gpu = random.randint(0, gpu_num - 1)
                    placement[best_gpu].append(model)
                    gpu_memory[best_gpu] += model.model_size
                    gpu_req_rate_slo[best_gpu] += model.req_rate / model.slo

        return dict(placement)

    def generate_neighbor(placement, gpu_num):
        """Generate a neighboring solution by either moving or swapping models"""
        # Randomly choose between move and swap operations
        operation = random.choice(['move', 'swap'])

        # Copy the current placement to work with
        neighbor = defaultdict(list)
        for gpu_id, models_list in placement.items():
            neighbor[gpu_id] = models_list.copy()

        if operation == 'move':
            # Try to move a random model from one GPU to another
            source_gpus = [gpu_id for gpu_id in range(gpu_num) if gpu_id in neighbor and neighbor[gpu_id]]
            if len(source_gpus) < 1:
                return dict(neighbor)  # No move possible

            source_gpu = random.choice(source_gpus)
            target_gpu = random.choice(range(gpu_num))

            # Don't move to the same GPU
            if source_gpu == target_gpu:
                return dict(neighbor)

            if not neighbor[source_gpu]:
                return dict(neighbor)

            # Pick a random model from the source GPU
            model = random.choice(neighbor[source_gpu])

            # Check if the move is feasible
            if (GPU_MEM_SIZE - sum(m.model_size for m in neighbor[target_gpu]) >= model.model_size and
                sum(m.model_size for m in neighbor[source_gpu]) - model.model_size >= 0):

                # Perform the move
                neighbor[source_gpu].remove(model)
                neighbor[target_gpu].append(model)

        else:  # swap operation
            # Try to swap two random models from different GPUs
            source_gpus = [gpu_id for gpu_id in range(gpu_num) if gpu_id in neighbor and neighbor[gpu_id]]
            if len(source_gpus) < 1:
                return dict(neighbor)

            # Select source GPU and model
            source_gpu = random.choice(source_gpus)
            if not neighbor[source_gpu]:
                return dict(neighbor)

            model_a = random.choice(neighbor[source_gpu])

            # Select target GPU and model
            target_gpus = [gpu_id for gpu_id in range(gpu_num) if gpu_id in neighbor and neighbor[gpu_id] and gpu_id != source_gpu]
            if not target_gpus:
                return dict(neighbor)

            target_gpu = random.choice(target_gpus)
            model_b = random.choice(neighbor[target_gpu])

            # Check if both moves are feasible
            if (sum(m.model_size for m in neighbor[source_gpu]) - model_a.model_size + model_b.model_size <= GPU_MEM_SIZE and
                sum(m.model_size for m in neighbor[target_gpu]) - model_b.model_size + model_a.model_size <= GPU_MEM_SIZE):

                # Perform the swap
                neighbor[source_gpu].remove(model_a)
                neighbor[target_gpu].remove(model_b)
                neighbor[source_gpu].append(model_b)
                neighbor[target_gpu].append(model_a)

        return dict(neighbor)

    def simulated_annealing(models, gpu_num, initial_temp=1000.0, cooling_rate=0.95, min_temp=1e-8, max_iter=10000):
        """Run simulated annealing to find optimal placement"""
        # Initial random placement
        current_placement = initial_placement(models, gpu_num)
        current_cost = get_max_kvpr(current_placement)

        best_placement = current_placement
        best_cost = current_cost

        temperature = initial_temp

        iter_since_improvement = 0
        max_no_improvement = 1000

        for iteration in range(max_iter):
            # Generate a neighbor solution
            neighbor_placement = generate_neighbor(current_placement, gpu_num)
            neighbor_cost = get_max_kvpr(neighbor_placement)

            # Calculate cost difference
            delta_cost = neighbor_cost - current_cost

            # Accept or reject the neighbor
            if delta_cost <= 0 or random.random() < math.exp(-delta_cost / temperature):
                current_placement = neighbor_placement
                current_cost = neighbor_cost
                iter_since_improvement = 0

                # Update best solution if improved
                if current_cost < best_cost:
                    best_placement = current_placement
                    best_cost = current_cost
            else:
                iter_since_improvement += 1

            # Cool down the temperature
            temperature *= cooling_rate

            # Early stopping if no improvement for a while
            if iter_since_improvement > max_no_improvement:
                break

        return best_placement

    # Run simulated annealing
    try:
        final_placement = simulated_annealing(models, gpu_num)
    except Exception as e:
        # Fallback to a basic greedy approach if SA fails
        final_placement = {}
        placement = defaultdict(list)
        gpu_memory = [0] * gpu_num
        gpu_req_rate_slo = [0.0] * gpu_num

        # Sort models by a reasonable heuristic (requests per size ratio)
        sorted_models = sorted(models, key=lambda m: -(m.req_rate / m.slo) / max(m.model_size, 1), reverse=True)

        for model in sorted_models:
            best_gpu = None
            min_free_memory = float('inf')

            for gpu_id in range(gpu_num):
                if gpu_memory[gpu_id] + model.model_size <= GPU_MEM_SIZE:
                    free_memory = GPU_MEM_SIZE - gpu_memory[gpu_id] - model.model_size
                    if free_memory < min_free_memory:
                        min_free_memory = free_memory
                        best_gpu = gpu_id

            if best_gpu is not None:
                placement[best_gpu].append(model)
                gpu_memory[best_gpu] += model.model_size
                gpu_req_rate_slo[best_gpu] += model.req_rate / model.slo
            else:
                # Try to place anyway with the least constrained GPU
                best_gpu = min(range(gpu_num), key=lambda x: gpu_memory[x])
                if gpu_memory[best_gpu] + model.model_size <= GPU_MEM_SIZE:
                    placement[best_gpu].append(model)
                    gpu_memory[best_gpu] += model.model_size
                    gpu_req_rate_slo[best_gpu] += model.req_rate / model.slo

        final_placement = dict(placement)

    # Clean up empty GPUs
    clean_placement = {}
    for gpu_id in range(gpu_num):
        if gpu_id in final_placement and final_placement[gpu_id]:
            clean_placement[gpu_id] = final_placement[gpu_id]

    return clean_placement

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