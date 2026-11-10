import numpy as np


def heilbronn_triangle11() -> np.ndarray:
    """
    Multi-start optimization with advanced local search for the Heilbronn triangle problem.
    Uses multiple initial configurations, simulated annealing with adaptive cooling,
    and comprehensive validation/reprojection steps to maximize minimum triangle area.
    
    Returns:
        points: np.ndarray of shape (11,2) with the x,y coordinates of the points.
    """
    # Set seed for reproducibility
    np.random.seed(42)
    
    # Define triangle vertices
    v0 = np.array([0.0, 0.0])
    v1 = np.array([1.0, 0.0])
    v2 = np.array([0.5, np.sqrt(3)/2])
    
    # Function to project point onto triangle boundary if outside
    def project_to_triangle(p):
        x, y = p
        # Ensure y >= 0
        y = max(y, 0)
        
        # Clip x to [y/sqrt(3), 1-y/sqrt(3)]
        x_min = y / np.sqrt(3)
        x_max = 1 - y / np.sqrt(3)
        x = np.clip(x, x_min, x_max)
        
        # Ensure y <= sqrt(3) * min(x, 1-x)
        y_max = np.sqrt(3) * min(x, 1 - x)
        y = min(y, y_max)
        
        return np.array([x, y])
    
    # Calculate triangle area using cross product formula
    def triangle_area(p1, p2, p3):
        return 0.5 * abs((p2[0]-p1[0])*(p3[1]-p1[1]) - (p3[0]-p1[0])*(p2[1]-p1[1]))
    
    # Find minimum triangle area among all triplets
    def min_triangle_area(points_array):
        n = len(points_array)
        if n < 3:
            return 0
            
        min_area = float('inf')
        # Compute all combinations carefully to avoid numerical errors
        for i in range(n):
            for j in range(i+1, n):
                for k in range(j+1, n):
                    area = triangle_area(points_array[i], points_array[j], points_array[k])
                    min_area = min(min_area, area)
        return min_area
    
    # Enhanced simulated annealing with adaptive parameters
    def adaptive_simulated_annealing(points, max_iter=15000):
        current_points = points.copy()
        current_area = min_triangle_area(current_points)
        
        # Adaptive cooling schedule
        temp = 0.1
        min_temp = 1e-10
        alpha = 0.9995
        
        best_points = current_points.copy()
        best_area = current_area
        
        last_improvement = 0
        patience = 5000
        
        for iteration in range(max_iter):
            # Early stopping if no improvement
            if iteration - last_improvement > patience:
                break
                
            # Try perturbing multiple points for better exploration
            num_changes = min(3, len(current_points) // 4 + 1)
            indices = np.random.choice(len(current_points), num_changes, replace=False)
            
            # Track the best improvement made
            best_test_points = current_points.copy()
            best_new_area = current_area
            
            # Try all permutations of changes for this iteration
            for idx in indices:
                old_point = current_points[idx].copy()
                
                # Use adaptive perturbation size based on iteration
                perturbation_size = max(0.001, temp * 2 * (1 - iteration/max_iter))
                perturbation = np.random.normal(0, perturbation_size, 2)
                new_point = old_point + perturbation
                
                # Project to triangle immediately
                new_point = project_to_triangle(new_point)
                
                # Test this change
                temp_points = current_points.copy()
                temp_points[idx] = new_point
                
                new_area = min_triangle_area(temp_points)
                
                if new_area > best_new_area:
                    best_new_area = new_area
                    best_test_points = temp_points.copy()
                    last_improvement = iteration
            
            # Apply the best change found
            if best_new_area > current_area:
                current_points = best_test_points
                current_area = best_new_area
                
                if current_area > best_area:
                    best_area = current_area
                    best_points = current_points.copy()
            else:
                # Accept worse solution probabilistically
                delta_e = best_new_area - current_area
                if delta_e < 0 and np.random.rand() < np.exp(delta_e / temp):
                    current_points = best_test_points
                    current_area = best_new_area
            
            # Cool down temperature
            temp = max(min_temp, temp * alpha)
            
        return best_points, best_area
    
    # Generate multiple diverse initial configurations
    def generate_multiple_initial_configs():
        configs = []
        
        # Config 1: Known good starting configuration
        config1 = [
            v0, v1, v2,  # corners
            np.array([0.5, 0.02 * np.sqrt(3)]),
            np.array([0.25, 0.15 * np.sqrt(3)]),
            np.array([0.75, 0.15 * np.sqrt(3)]),
            np.array([0.3, 0.3 * np.sqrt(3)]),
            np.array([0.7, 0.3 * np.sqrt(3)]),
            np.array([0.2, 0.45 * np.sqrt(3)]),
            np.array([0.8, 0.45 * np.sqrt(3)]),
            np.array([0.5, 0.25 * np.sqrt(3)]),
        ]
        
        # Config 2: Spiral arrangement for even distribution  
        config2 = [
            v0, v1, v2,  # corners
            np.array([0.5, 0.03 * np.sqrt(3)]),
            np.array([0.1, 0.15 * np.sqrt(3)]),
            np.array([0.9, 0.15 * np.sqrt(3)]),
            np.array([0.2, 0.25 * np.sqrt(3)]),
            np.array([0.8, 0.25 * np.sqrt(3)]),
            np.array([0.25, 0.35 * np.sqrt(3)]),
            np.array([0.75, 0.35 * np.sqrt(3)]),
            np.array([0.5, 0.4 * np.sqrt(3)]),
        ]
        
        # Config 3: Grid-like spacing with corner adjustments
        config3 = [
            v0, v1, v2,  # corners
            np.array([0.5, 0.01 * np.sqrt(3)]),
            np.array([0.2, 0.1 * np.sqrt(3)]),
            np.array([0.8, 0.1 * np.sqrt(3)]),
            np.array([0.15, 0.2 * np.sqrt(3)]),
            np.array([0.85, 0.2 * np.sqrt(3)]),
            np.array([0.3, 0.3 * np.sqrt(3)]),
            np.array([0.7, 0.3 * np.sqrt(3)]),
            np.array([0.5, 0.45 * np.sqrt(3)]),
        ]
        
        # Config 4: Randomized but constrained version
        config4 = [
            v0, v1, v2,
            np.array([0.5, 0.05 * np.sqrt(3)]),
            np.array([0.3, 0.15 * np.sqrt(3)]),
            np.array([0.7, 0.15 * np.sqrt(3)]),
            np.array([0.2, 0.25 * np.sqrt(3)]),
            np.array([0.8, 0.25 * np.sqrt(3)]),
            np.array([0.15, 0.35 * np.sqrt(3)]),
            np.array([0.85, 0.35 * np.sqrt(3)]),
            np.array([0.5, 0.4 * np.sqrt(3)]),
        ]
        
        for config in [config1, config2, config3, config4]:
            points = [project_to_triangle(p) for p in config[:11]]
            configs.append(np.array(points))
        
        return configs
    
    # Multi-start optimization with comprehensive validation
    best_final_points = None
    best_final_area = 0
    
    # Get multiple initial configurations
    initial_configs = generate_multiple_initial_configs()
    
    # Add some randomized starting points for diversity
    for i in range(5):
        np.random.seed(1000 + i)
        random_points = []
        for j in range(11):
            # Generate random point in triangle using uniform sampling
            u = np.random.random()
            v = np.random.random()
            if u + v > 1:
                u = 1 - u
                v = 1 - v
            x = u * v0[0] + (1 - u - v) * v1[0] + v * v2[0]
            y = u * v0[1] + (1 - u - v) * v1[1] + v * v2[1]
            random_points.append(project_to_triangle([x, y]))
        initial_configs.append(np.array(random_points))
    
    # Run optimization from each initial configuration
    for restart, initial_points in enumerate(initial_configs):
        # Add small random perturbation to break symmetry
        for i in range(len(initial_points)):
            noise = np.random.normal(0, 0.002, 2)
            initial_points[i] = initial_points[i] + noise
            initial_points[i] = project_to_triangle(initial_points[i])
        
        # Run adaptive simulated annealing
        optimized_points, area = adaptive_simulated_annealing(initial_points, max_iter=10000)
        
        if area > best_final_area:
            best_final_area = area
            best_final_points = optimized_points.copy()
    
    # Final repair step - ensure absolute validity
    final_points = best_final_points if best_final_points is not None else generate_multiple_initial_configs()[0]
    for i in range(len(final_points)):
        final_points[i] = project_to_triangle(final_points[i])
        
    return final_points


# EVOLVE-BLOCK-END
