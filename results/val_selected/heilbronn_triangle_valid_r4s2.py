# EVOLVE-BLOCK-START
import numpy as np


def heilbronn_triangle11() -> np.ndarray:
    """
    Construct an arrangement of 11 points inside an equilateral triangle to maximize 
    the area of the smallest triangle formed by any 3 points.
    
    Uses a refined multi-start approach with improved initial configurations, 
    adaptive local search, and enhanced validation to achieve better convergence.
    
    Returns:
        points: np.ndarray of shape (11,2) with the x,y coordinates of the points.
    """
    # Set seed for reproducibility
    np.random.seed(42)
    
    def compute_min_triangle_area(pts):
        """Compute the minimum area of triangles formed by any three points."""
        min_area = float('inf')
        n = len(pts)
        
        # Optimized triple loop for triangle area computation
        for i in range(n):
            for j in range(i+1, n):
                for k in range(j+1, n):
                    # Area of triangle using cross product formula
                    area = abs((pts[j][0]-pts[i][0])*(pts[k][1]-pts[i][1]) - 
                              (pts[k][0]-pts[i][0])*(pts[j][1]-pts[i][1])) / 2.0
                    min_area = min(min_area, area)
        return min_area
    
    def project_point_to_triangle(x, y):
        """Project a point onto the valid triangle region with strict bounds."""
        sqrt3 = np.sqrt(3)
        # Ensure y >= 0 with strict positivity
        y = max(y, 1e-12)
        
        # Clip x to valid range based on y with safety margin
        x_min = y / sqrt3 + 1e-12
        x_max = 1 - y / sqrt3 - 1e-12
        x = max(x, x_min)
        x = min(x, x_max)
        
        # Ensure y <= sqrt(3) * min(x, 1-x) with safety margin
        y_max = sqrt3 * min(x, 1 - x) - 1e-12
        y = min(y, y_max)
        
        return x, y
    
    def get_better_initial_config():
        """Generate a superior initial configuration based on improved heuristics."""
        # Points arranged to avoid clustering and optimize spatial distribution
        return np.array([
            # Base points
            [0.5, 0.0],      # Bottom center
            [0.2, 0.05],     # Left base  
            [0.8, 0.05],     # Right base
            # Middle layer
            [0.1, 0.25],     # Left mid
            [0.9, 0.25],     # Right mid
            [0.3, 0.4],      # Left mid-center
            [0.7, 0.4],      # Right mid-center
            # Upper layer
            [0.15, 0.6],     # Upper left
            [0.85, 0.6],     # Upper right
            [0.5, 0.75],     # Top center
            [0.5, 0.25],     # Middle center
        ])
    
    def get_further_optimized_config():
        """Try even more refined configurations."""
        # Even more carefully positioned for better area distribution
        return np.array([
            [0.5, 0.0],      # Bottom center
            [0.25, 0.05],    # Left base
            [0.75, 0.05],    # Right base
            [0.15, 0.2],     # Left mid
            [0.85, 0.2],     # Right mid
            [0.3, 0.35],     # Left mid-center
            [0.7, 0.35],     # Right mid-center
            [0.25, 0.55],    # Upper left
            [0.75, 0.55],    # Upper right
            [0.5, 0.7],      # Top center
            [0.5, 0.2],      # Middle center
        ])
    
    # Multi-start approach with diversified restarts
    best_points = None
    best_area = 0
    
    # Try with 4 restarts for better exploration
    for restart in range(4):  
        # Select strategy based on restart number
        if restart == 0:
            points = get_better_initial_config()
        elif restart == 1:
            points = get_further_optimized_config()
        else:
            # Perturbed version of previous best or random
            if best_points is not None:
                points = best_points + np.random.normal(0, 0.01, (11, 2))
            else:
                points = get_better_initial_config() + np.random.normal(0, 0.01, (11, 2))
        
        # Apply immediate repair step
        for i in range(len(points)):
            x, y = points[i]
            x, y = project_point_to_triangle(x, y)
            points[i] = [x, y]
        
        # Local optimization with adaptive parameters
        current_points = points.copy()
        current_area = compute_min_triangle_area(current_points)
        
        # Adjusted iterations for better balance between speed and quality
        max_iterations = 2000 + restart * 400
        perturbation_scale = 0.03 - restart * 0.006
        perturbation_scale = max(perturbation_scale, 0.005)
        
        stagnation_count = 0
        prev_best = current_area
        
        for iteration in range(max_iterations):
            # Perturb a random point
            new_points = current_points.copy()
            point_idx = np.random.randint(0, len(new_points))
            
            # Use adaptive perturbation that decreases over time
            adaptive_scale = perturbation_scale * (1.0 - iteration/max_iterations)
            perturbation = np.random.normal(0, adaptive_scale, 2)
            new_points[point_idx] += perturbation
            
            # Immediate projection to maintain validity
            x, y = project_point_to_triangle(new_points[point_idx][0], new_points[point_idx][1])
            new_points[point_idx] = [x, y]
            
            # Compute new area
            new_area = compute_min_triangle_area(new_points)
            
            # Improved acceptance criteria - more robust for escaping local minima
            if new_area > current_area:
                current_points = new_points
                current_area = new_area
                stagnation_count = 0
            else:
                stagnation_count += 1
                # Accept worse solutions with probability based on temperature
                temperature = max(0.08, 1.0 - iteration/max_iterations)
                if np.random.random() < 0.1 * temperature:
                    current_points = new_points
                    current_area = new_area
            
            # Early stopping if stagnated significantly
            if stagnation_count > 300:
                break
                
            # Stagnation detection with stricter criteria
            if iteration > 100:
                if abs(new_area - prev_best) < 1e-13:
                    stagnation_count += 1
                else:
                    stagnation_count = 0
            prev_best = new_area
        
        # Keep track of best solution
        if current_area > best_area:
            best_area = current_area
            best_points = current_points.copy()
    
    # Final repair step - ensure all points are properly constrained with higher precision
    if best_points is not None:
        points = best_points
    else:
        points = get_better_initial_config()
    
    # More aggressive repair to eliminate any constraint violations
    for i in range(len(points)):
        x, y = points[i]
        # Ensure y >= 0 with strict bound
        y = max(y, 1e-12)
        
        # Clip x to valid range based on y with tighter bounds
        sqrt3 = np.sqrt(3)
        x_min = y / sqrt3 + 1e-12
        x_max = 1 - y / sqrt3 - 1e-12
        x = max(x, x_min)
        x = min(x, x_max)
        
        # Ensure y <= sqrt(3) * min(x, 1-x) with tighter bound
        y_max = sqrt3 * min(x, 1 - x) - 1e-12
        y = min(y, y_max)
        
        points[i] = [x, y]
    
    return points


# EVOLVE-BLOCK-END
