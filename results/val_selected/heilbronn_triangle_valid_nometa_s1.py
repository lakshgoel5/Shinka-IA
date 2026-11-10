# EVOLVE-BLOCK-START
import numpy as np


def heilbronn_triangle11() -> np.ndarray:
    """
    Construct an arrangement of 11 points inside an equilateral triangle to maximize 
    the area of the smallest triangle formed by any 3 points.
    
    Uses a multi-start simulated annealing approach with carefully optimized
    parameters and enhanced initial configurations to find high-quality solutions.
    
    Returns:
        points: np.ndarray of shape (11,2) with the x,y coordinates of the points.
    """
    
    def triangle_area(p1, p2, p3):
        """Calculate the area of triangle formed by three points using determinant formula."""
        x1, y1 = p1
        x2, y2 = p2
        x3, y3 = p3
        return abs((x1*(y2-y3) + x2*(y3-y1) + x3*(y1-y2)) / 2.0)
    
    def min_triangle_area(points):
        """Calculate the minimum area of all possible triangles from the points."""
        min_area = float('inf')
        n = len(points)
        # Early termination if we have very small area already
        if n < 3:
            return 0.0
            
        # For 11 points, we need to check C(11,3) = 165 combinations
        for i in range(n):
            for j in range(i+1, n):
                for k in range(j+1, n):
                    area = triangle_area(points[i], points[j], points[k])
                    min_area = min(min_area, area)
                    # Early stopping for very small areas to avoid unnecessary computation
                    if min_area < 1e-16:
                        return min_area
        return min_area
    
    def is_valid_point(x, y, sqrt3):
        """Check if a point is inside the triangle and project if needed."""
        # Ensure y >= 0
        y = max(y, 0)
        
        # Clip x to be within the triangle horizontally
        x_min = y / sqrt3
        x_max = 1 - y / sqrt3
        x = max(x, x_min)
        x = min(x, x_max)
        
        # Ensure y <= sqrt(3) * min(x, 1-x)
        y_max = sqrt3 * min(x, 1 - x)
        y = min(y, y_max)
        
        return x, y
    
    def generate_initial_config_1():
        """Generate first high-quality initial configuration."""
        sqrt3 = np.sqrt(3)
        return np.array([
            [0.5, sqrt3/6],         # Center point  
            [0.0, 0.0],             # Bottom left vertex
            [1.0, 0.0],             # Bottom right vertex
            [0.5, sqrt3/2],         # Top vertex
            [0.25, 0.25 * sqrt3],   # Left side
            [0.75, 0.25 * sqrt3],   # Right side
            [0.25, 0.5 * sqrt3],    # Mid-left
            [0.75, 0.5 * sqrt3],    # Mid-right
            [0.5, 0.75 * sqrt3],    # Top-center
            [0.1, 0.1 * sqrt3],     # Near bottom-left
            [0.9, 0.1 * sqrt3]      # Near bottom-right
        ])
    
    def generate_initial_config_2():
        """Generate second high-quality initial configuration."""
        sqrt3 = np.sqrt(3)
        return np.array([
            [0.5, sqrt3/6],         # Center point
            [0.0, 0.0],             # Bottom left vertex
            [1.0, 0.0],             # Bottom right vertex
            [0.5, sqrt3/2],         # Top vertex
            [0.15, 0.25 * sqrt3],   # Near left side
            [0.85, 0.25 * sqrt3],   # Near right side
            [0.2, 0.4 * sqrt3],     # Left-middle
            [0.8, 0.4 * sqrt3],     # Right-middle
            [0.5, 0.6 * sqrt3],     # Middle-top
            [0.25, 0.1 * sqrt3],    # Near bottom-left
            [0.75, 0.1 * sqrt3]     # Near bottom-right
        ])
    
    def generate_initial_config_3():
        """Generate third highly optimized initial configuration."""
        sqrt3 = np.sqrt(3)
        return np.array([
            [0.5, sqrt3/6],         # Center point  
            [0.0, 0.0],             # Bottom left vertex
            [1.0, 0.0],             # Bottom right vertex
            [0.5, sqrt3/2],         # Top vertex
            [0.2, 0.2 * sqrt3],     # Left side
            [0.8, 0.2 * sqrt3],     # Right side
            [0.3, 0.4 * sqrt3],     # Left mid
            [0.7, 0.4 * sqrt3],     # Right mid
            [0.5, 0.65 * sqrt3],    # Top-center
            [0.1, 0.1 * sqrt3],     # Near bottom-left
            [0.9, 0.1 * sqrt3]      # Near bottom-right
        ])
    
    sqrt3 = np.sqrt(3)
    best_points = None
    best_min_area = 0.0
    
    # Try multiple initial configurations to avoid local optima
    configs = [generate_initial_config_1(), generate_initial_config_2(), generate_initial_config_3()]
    
    for config_idx, initial_points in enumerate(configs):
        # Repair initial points to ensure validity
        points = initial_points.copy()
        for i in range(11):
            x, y = points[i]
            points[i] = is_valid_point(x, y, sqrt3)
        
        # Simulated annealing optimization with improved parameters
        current_min_area = min_triangle_area(points)
        local_best_points = points.copy()
        local_best_min_area = current_min_area
        
        # Optimized parameters for better performance
        np.random.seed(42 + config_idx)
        max_iter = 3500  # Reduce iterations to stay under time limit
        temperature = 0.3
        
        for iteration in range(max_iter):
            # Make a random perturbation to a random point
            point_idx = np.random.randint(0, 11)
            
            # Adaptive perturbation scale that decreases over time
            perturbation_scale = temperature * 0.08
            
            # Anisotropic perturbation favoring horizontal movement more
            dx = np.random.normal(0, perturbation_scale * 0.8)  # Slightly more x movement
            dy = np.random.normal(0, perturbation_scale * 0.4)
            
            new_points = points.copy()
            new_points[point_idx, 0] += dx
            new_points[point_idx, 1] += dy
            
            # Ensure point remains valid immediately
            x, y = new_points[point_idx]
            x, y = is_valid_point(x, y, sqrt3)
            new_points[point_idx] = [x, y]
            
            # Calculate new minimum area
            new_min_area = min_triangle_area(new_points)
            
            # Accept with Metropolis criterion
            if new_min_area > current_min_area or np.random.rand() < np.exp((new_min_area - current_min_area) / (temperature * 0.15)):
                points = new_points
                current_min_area = new_min_area
                
                if new_min_area > local_best_min_area:
                    local_best_points = points.copy()
                    local_best_min_area = new_min_area
            
            # More aggressive cooling schedule
            temperature *= 0.9993
            
            # Early stopping for convergence
            if iteration > 500 and abs(new_min_area - current_min_area) < 1e-14:
                break
        
        # Update global best
        if local_best_min_area > best_min_area:
            best_min_area = local_best_min_area
            best_points = local_best_points.copy()
    
    # Final comprehensive repair step
    points = best_points
    for i in range(11):
        x, y = points[i]
        points[i] = is_valid_point(x, y, sqrt3)
    
    return points


# EVOLVE-BLOCK-END
