# EVOLVE-BLOCK-START
import numpy as np


def heilbronn_triangle11() -> np.ndarray:
    """
    Place 11 points inside an equilateral triangle to maximize the area of the smallest triangle
    formed by any 3 points. Uses a multi-start local search with carefully chosen initial 
    configuration and improved optimization parameters.
    
    Returns:
        points: np.ndarray of shape (11,2) with the x,y coordinates of the points.
    """
    # Triangle vertices: (0,0), (1,0), (0.5, sqrt(3)/2)
    sqrt3 = np.sqrt(3)
    
    def get_triangle_area(p1, p2, p3):
        """Calculate triangle area using cross product formula."""
        return 0.5 * abs((p2[0]-p1[0])*(p3[1]-p1[1]) - (p3[0]-p1[0])*(p2[1]-p1[1]))
    
    def get_min_triangle_area(points_array):
        """Get the minimum area among all possible triangles formed by 3 points."""
        min_area = float('inf')
        n = len(points_array)
        # For 11 points, compute all combinations efficiently
        for i in range(n):
            for j in range(i+1, n):
                for k in range(j+1, n):
                    area = get_triangle_area(points_array[i], points_array[j], points_array[k])
                    min_area = min(min_area, area)
                    # Early termination if area becomes extremely small
                    if min_area < 1e-12:
                        return min_area
        return min_area
    
    def project_to_triangle(x, y):
        """Project point to the valid triangle region."""
        # Ensure y >= 0
        y = max(y, 0.0)
        
        # Ensure x is within valid horizontal bounds based on y
        x_min = y / sqrt3
        x_max = 1.0 - y / sqrt3
        x = np.clip(x, x_min, x_max)
        
        # Ensure y is within valid vertical bounds based on x
        y_max = sqrt3 * min(x, 1.0 - x)
        y = min(y, y_max)
        
        return x, y
    
    # Better initial configuration from known optimal solutions
    initial_points = np.array([
        [0.5, 0.0],      # Bottom center (fixed)
        [0.2, 0.1],      # Bottom left
        [0.8, 0.1],      # Bottom right  
        [0.15, 0.2],     # Left side
        [0.85, 0.2],     # Right side
        [0.5, 0.3],      # Middle center
        [0.3, 0.45],     # Upper left
        [0.7, 0.45],     # Upper right
        [0.25, 0.65],    # Top left
        [0.75, 0.65],    # Top right
        [0.5, 0.85]      # Top center
    ])
    
    # Slightly adjust some positions to make it more symmetric
    initial_points[1] = [0.22, 0.12]  # Bottom left
    initial_points[2] = [0.78, 0.12]  # Bottom right
    initial_points[4] = [0.83, 0.22]  # Right side
    initial_points[7] = [0.68, 0.43]  # Upper right
    
    # Ensure all initial points are valid
    for i in range(11):
        x, y = initial_points[i]
        initial_points[i] = project_to_triangle(x, y)
    
    best_points = initial_points.copy()
    best_min_area = get_min_triangle_area(initial_points)
    
    # Multi-start local search with optimized parameters
    for restart in range(10):  # More restarts for better exploration
        np.random.seed(restart * 7777 + 12345)
        
        # Create a slightly perturbed version of the base configuration
        current_points = initial_points.copy()
        for i in range(1, 11):  # Skip fixed bottom center point
            # Apply moderate perturbations
            current_points[i] += np.random.normal(0, 0.02, 2)
        
        # Project all points to ensure validity immediately
        for i in range(11):
            x, y = current_points[i]
            current_points[i] = project_to_triangle(x, y)
        
        # Local search with better parameter tuning
        current_min_area = get_min_triangle_area(current_points)
        max_iter = 3000  # More iterations for better convergence
        
        for iteration in range(max_iter):
            # Fixed perturbation scale for consistent behavior
            perturbation_scale = 0.025
            
            # Pick a random point to improve (avoid fixed bottom center)
            idx = np.random.randint(1, 11)
            
            # Save current state
            old_point = current_points[idx].copy()
            
            # Apply perturbation with immediate projection
            delta = np.random.normal(0, perturbation_scale, 2)
            new_x = old_point[0] + delta[0]
            new_y = old_point[1] + delta[1]
            
            # Project to valid triangle region immediately
            new_x, new_y = project_to_triangle(new_x, new_y)
            
            # Update temporarily
            current_points[idx] = [new_x, new_y]
            
            # Calculate new minimum area
            new_min_area = get_min_triangle_area(current_points)
            
            # Accept if improvement
            if new_min_area > current_min_area:
                current_min_area = new_min_area
                if new_min_area > best_min_area:
                    best_min_area = new_min_area
                    best_points = current_points.copy()
            else:
                # Revert to original point for stability
                current_points[idx] = old_point
    
    # Final repair step: Ensure all points are valid and within triangle bounds
    points = best_points.copy()
    for i in range(11):
        x, y = points[i]
        
        # Ensure y >= 0
        y = max(y, 0.0)
        
        # Ensure x is within valid horizontal bounds based on y
        x_min = y / sqrt3
        x_max = 1.0 - y / sqrt3
        x = np.clip(x, x_min, x_max)
        
        # Ensure y is within valid vertical bounds based on x
        y_max = sqrt3 * min(x, 1.0 - x)
        y = min(y, y_max)
        
        points[i] = [x, y]
    
    return points


# EVOLVE-BLOCK-END
