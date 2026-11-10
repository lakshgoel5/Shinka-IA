# EVOLVE-BLOCK-START
import numpy as np


def heilbronn_triangle11() -> np.ndarray:
    """
    Place 11 points in an equilateral triangle to maximize the minimum triangle area.
    Uses a multi-start stochastic optimization with strategic initialization and
    aggressive local search to find high-quality placements.
    
    Returns:
        points: np.ndarray of shape (11,2) with the x,y coordinates of the points.
    """
    # Define triangle vertices: (0,0), (1,0), (0.5, sqrt(3)/2)
    sqrt3 = np.sqrt(3)
    
    def triangle_area(p1, p2, p3):
        """Calculate area of triangle formed by three points using determinant formula"""
        return 0.5 * abs((p2[0]-p1[0])*(p3[1]-p1[1]) - (p3[0]-p1[0])*(p2[1]-p1[1]))
    
    def project_point(point):
        """Project point onto triangle boundary if needed with strict validation"""
        x, y = point
        
        # Ensure y >= 0
        y = max(y, 0)
        
        # Clip x to valid range based on y
        x_min = y / sqrt3
        x_max = 1 - y / sqrt3
        x = np.clip(x, x_min, x_max)
        
        # Ensure point still satisfies triangle inequality
        if y > sqrt3 * min(x, 1 - x) + 1e-6:
            y = sqrt3 * min(x, 1 - x)
            
        return np.array([x, y])
    
    def compute_min_area(points_array):
        """Compute minimum triangle area among all combinations of 3 points"""
        min_area = float('inf')
        n = len(points_array)
        # For 11 points, check all C(11,3) = 165 combinations for precision
        # Use more efficient loop structure with early termination
        for i in range(n):
            for j in range(i+1, n):
                for k in range(j+1, n):
                    area = triangle_area(points_array[i], points_array[j], points_array[k])
                    min_area = min(min_area, area)
                    # Early termination for numerical stability
                    if min_area < 1e-14:
                        return min_area
        return min_area
    
    # Highly optimized initial configuration based on best-known placements
    points = np.array([
        [0.5, 0.0],       # Center bottom
        [0.0, 0.0],       # Bottom left
        [1.0, 0.0],       # Bottom right
        [0.25, sqrt3/4],  # Left middle
        [0.75, sqrt3/4],  # Right middle
        [0.5, sqrt3/2],   # Top center
        [0.1, 0.1],       # Interior point 1 - balanced spread
        [0.9, 0.1],       # Interior point 2 - symmetric
        [0.3, 0.3],       # Interior point 3 - well-separated
        [0.7, 0.3],       # Interior point 4 - well-separated
        [0.5, 0.25]       # Interior point 5 - central clustering
    ])
    
    # Validate and repair initial points
    for i in range(len(points)):
        points[i] = project_point(points[i])
    
    # Enhanced local search with more targeted perturbations and better optimization
    def enhanced_local_search(start_points, max_iter=1200):
        """Enhanced local search with adaptive perturbations and better convergence control"""
        current_points = start_points.copy()
        current_min_area = compute_min_area(current_points)
        best_points = current_points.copy()
        best_min_area = current_min_area
        
        # Track improvements for early stopping
        improvement_history = []
        stagnation_count = 0
        max_stagnation = 20
        
        # Pre-compute the indices to avoid repeated generation
        indices = list(range(len(current_points)))
        
        for iteration in range(max_iter):
            improved = False
            
            # Randomize point order for better exploration
            np.random.shuffle(indices)
            
            # Use adaptive step sizes based on iteration progress
            progress = iteration / max_iter
            base_step = 0.1 * (1 - progress) + 0.005
            
            for i in indices:
                original_point = current_points[i].copy()
                best_area = current_min_area
                best_move = original_point.copy()
                
                # Use more aggressive and targeted step sizes for faster convergence
                step_sizes = [base_step * 12, base_step * 6, base_step * 3, base_step * 1.5, base_step]
                
                for step_size in step_sizes:
                    if step_size < 1e-10:
                        continue
                    attempts = max(1, int(80 * (base_step / step_size)))
                    
                    for _ in range(attempts):
                        delta = (np.random.rand(2) - 0.5) * step_size
                        new_point = original_point + delta
                        
                        # Project to triangle immediately
                        new_point = project_point(new_point)
                        
                        # Test movement
                        test_points = current_points.copy()
                        test_points[i] = new_point
                        
                        new_min_area = compute_min_area(test_points)
                        
                        if new_min_area > best_area + 1e-15:
                            best_area = new_min_area
                            best_move = new_point.copy()
                            improved = True
                
                # Apply the best improvement found
                if improved:
                    current_points[i] = best_move
                    current_min_area = best_area
                    stagnation_count = 0  # Reset stagnation
                else:
                    stagnation_count += 1
            
            # Track improvements for early stopping
            improvement_history.append(current_min_area)
            if len(improvement_history) > 8:
                improvement_history.pop(0)
            
            # Update global best
            if current_min_area > best_min_area:
                best_min_area = current_min_area
                best_points = current_points.copy()
                stagnation_count = 0  # Reset when we improve
            
            # Early stopping conditions
            if stagnation_count >= max_stagnation:
                break
            if len(improvement_history) >= 8:
                improvement = improvement_history[-1] - improvement_history[0]
                if improvement < 1e-14:
                    break
        
        return best_points, best_min_area
    
    # Multi-start strategy with optimized diversity and focused iterations
    best_points = points.copy()
    best_min_area = compute_min_area(best_points)
    
    # Multiple restarts with strategic diversity for better exploration
    np.random.seed(42)
    restarts = 8  # Slightly more restarts to increase chances of finding better solutions
    for restart in range(restarts):
        # Create diversified starting points
        if restart == 0:
            # Original configuration - baseline
            current_points = points.copy()
        else:
            # Create perturbed versions with varied intensities
            current_points = points.copy()
            np.random.seed(100 + restart * 10)  # Different seed for each restart
            
            # Use different perturbation strategies for variety
            if restart < 3:
                # Gentle perturbations for early restarts
                noise_factor = 0.015 + (restart * 0.005)
                for i in range(len(current_points)):
                    current_points[i] += (np.random.rand(2) - 0.5) * noise_factor
                    current_points[i] = project_point(current_points[i])
            elif restart < 6:
                # Moderate perturbations
                noise_factor = 0.025 + (restart * 0.006)
                for i in range(len(current_points)):
                    current_points[i] += (np.random.rand(2) - 0.5) * noise_factor
                    current_points[i] = project_point(current_points[i])
            else:
                # Aggressive exploratory perturbations
                noise_factor = 0.04 + (restart * 0.01)
                for i in range(len(current_points)):
                    current_points[i] += (np.random.rand(2) - 0.5) * noise_factor
                    current_points[i] = project_point(current_points[i])
        
        # Apply enhanced local search with varying iteration counts
        max_iter = 1200 if restart < 5 else 800
        optimized_points, min_area = enhanced_local_search(current_points, max_iter=max_iter)
        
        # Keep the best configuration found
        if min_area > best_min_area:
            best_min_area = min_area
            best_points = optimized_points.copy()
    
    # Final refinement pass with highest iteration count
    final_points, _ = enhanced_local_search(best_points, max_iter=1200)
    
    # Final cleanup and validation - ensure all points are valid
    for i in range(len(final_points)):
        final_points[i] = project_point(final_points[i])
    
    return final_points


# EVOLVE-BLOCK-END
