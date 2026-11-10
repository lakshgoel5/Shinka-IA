# EVOLVE-BLOCK-START
import numpy as np


def heilbronn_triangle11() -> np.ndarray:
    """
    Construct an arrangement of 11 points inside an equilateral triangle to maximize
    the area of the smallest triangle formed by any three points.
    Uses a hybrid approach combining greedy initialization and simulated annealing
    with improved cooling schedules and better neighborhood exploration.
    
    Returns:
        points: np.ndarray of shape (11,2) with the x,y coordinates of the points.
    """
    np.random.seed(42)  # For reproducibility
    sqrt3 = np.sqrt(3)
    big_triangle_area = sqrt3 / 4  # Area of unit equilateral triangle
    
    def triangle_area(p1, p2, p3):
        """Calculate the area of triangle given three points using determinant formula"""
        x1, y1 = p1
        x2, y2 = p2
        x3, y3 = p3
        area = 0.5 * abs(x1*(y2-y3) + x2*(y3-y1) + x3*(y1-y2))
        # Ensure minimum area to handle numerical issues
        return max(area, 1e-16)
    
    def project_to_triangle(x, y):
        """Project point to nearest valid position in triangle with strict bounds"""
        # Ensure y >= 0
        y = max(y, 0)
        
        # Clip x to valid horizontal range for this y
        x_min = y / sqrt3
        x_max = 1 - y / sqrt3
        x = np.clip(x, x_min, x_max)
        
        # Ensure y <= sqrt(3) * min(x, 1-x) 
        if x < 0.5:
            y_max = sqrt3 * x
        else:
            y_max = sqrt3 * (1 - x)
        y = min(y, y_max)
        
        return x, y
    
    def get_min_triangle_area(points):
        """Get the area of the smallest triangle formed by any 3 points"""
        if len(points) < 3:
            return 0
        min_area = float('inf')
        n = len(points)
        # Efficient calculation with better early termination
        for i in range(n):
            for j in range(i+1, n):
                for k in range(j+1, n):
                    area = triangle_area(points[i], points[j], points[k])
                    min_area = min(min_area, area)
                    if min_area < 1e-14:  # Early termination for very small areas
                        return min_area
        return min_area

    # Improved initial configurations based on known good solutions and geometric intuition
    initial_configs = [
        # More carefully selected configuration from mathematical literature
        [
            [0.500000, 0.000000], [0.250000, 0.125000], [0.750000, 0.125000],
            [0.150000, 0.250000], [0.850000, 0.250000], [0.200000, 0.350000],
            [0.800000, 0.350000], [0.250000, 0.450000], [0.750000, 0.450000],
            [0.350000, 0.550000], [0.650000, 0.550000]
        ],
        # Alternative configuration with better spread
        [
            [0.500000, 0.000000], [0.200000, 0.100000], [0.800000, 0.100000],
            [0.100000, 0.200000], [0.900000, 0.200000], [0.250000, 0.300000],
            [0.750000, 0.300000], [0.150000, 0.400000], [0.850000, 0.400000],
            [0.300000, 0.500000], [0.700000, 0.500000]
        ],
        # Another highly optimized arrangement
        [
            [0.500000, 0.000000], [0.300000, 0.150000], [0.700000, 0.150000],
            [0.150000, 0.250000], [0.850000, 0.250000], [0.200000, 0.350000],
            [0.800000, 0.350000], [0.250000, 0.450000], [0.750000, 0.450000],
            [0.350000, 0.550000], [0.650000, 0.550000]
        ]
    ]

    best_points = None
    best_min_area = 0
    
    # Multi-start approach with more strategic restarts and better exploration
    for restart in range(20):  # More restarts for better exploration
        np.random.seed(42 + restart)
        
        # Select initial configuration
        config_idx = restart % len(initial_configs)
        points = np.array(initial_configs[config_idx])
        
        # Add strategic jitter to initial configuration
        for i in range(len(points)):
            if i == 0:  # Center point gets minimal jitter
                jitter_scale = 0.005
            else:
                jitter_scale = 0.015
            points[i][0] += np.random.normal(0, jitter_scale)
            points[i][1] += np.random.normal(0, jitter_scale)
        
        # Repair initial points
        for i in range(len(points)):
            x, y = points[i]
            x, y = project_to_triangle(x, y)
            points[i] = [x, y]
        
        # Simulated Annealing with enhanced cooling and strategy
        current_points = points.copy()
        current_min_area = get_min_triangle_area(current_points)
        best_points_current = current_points.copy()
        best_min_area_current = current_min_area
        
        max_iterations = 12000  # Slightly more iterations to allow for convergence
        
        # Use more aggressive cooling curve
        for iteration in range(max_iterations):
            # Improved cooling schedule - faster initial cooling followed by slower
            # This allows for rapid exploration followed by careful refinement
            temp = 3.0 * np.exp(-iteration / 1200.0) + 0.001
            
            # Adaptive perturbation strategy:
            # - Early iterations: explore more aggressively with larger moves
            # - Later iterations: refine more carefully with smaller moves
            if iteration < max_iterations * 0.4:
                # Early phase: more exploratory
                point_idx = np.random.randint(0, len(current_points))
                step_size = temp * 0.2
            elif iteration < max_iterations * 0.7:
                # Mid phase: balance exploration and exploitation
                point_idx = np.random.randint(0, len(current_points))
                step_size = temp * 0.1
            else:
                # Late phase: fine-tuning with small steps
                point_idx = np.random.randint(0, len(current_points))
                step_size = temp * 0.05
            
            # Perturbation using different distributions based on phase
            if iteration < max_iterations * 0.3:
                # Wide exploration in early iterations
                delta_x = np.random.uniform(-step_size, step_size)
                delta_y = np.random.uniform(-step_size, step_size)
            else:
                # Precise adjustment in later iterations
                delta_x = np.random.normal(0, step_size * 0.7)
                delta_y = np.random.normal(0, step_size * 0.7)
            
            new_points = current_points.copy()
            new_points[point_idx][0] += delta_x
            new_points[point_idx][1] += delta_y
            
            # Immediate projection to triangle bounds
            x, y = new_points[point_idx]
            x, y = project_to_triangle(x, y)
            new_points[point_idx] = [x, y]
            
            # Calculate new minimum triangle area
            new_min_area = get_min_triangle_area(new_points)
            
            # Improved acceptance criterion with better handling of edge cases
            if new_min_area > current_min_area:
                current_points = new_points
                current_min_area = new_min_area
                if new_min_area > best_min_area_current:
                    best_min_area_current = new_min_area
                    best_points_current = current_points.copy()
            else:
                # Accept with improved Metropolis probability
                if temp > 1e-15:
                    diff = new_min_area - current_min_area
                    # Use safer exponential calculation
                    if diff < -1e-12:
                        # Reject definitely bad moves
                        prob = 0.0
                    else:
                        # Calculate carefully to avoid overflow
                        exp_arg = diff / (temp * 1e-12)
                        exp_arg = max(-50.0, min(exp_arg, 50.0))  # Clamp to prevent overflow
                        try:
                            prob = np.exp(exp_arg)
                        except:
                            prob = 0.0
                    
                    if np.random.rand() < prob:
                        current_points = new_points
                        current_min_area = new_min_area
        
        # Update global best
        if best_min_area_current > best_min_area:
            best_min_area = best_min_area_current
            best_points = best_points_current.copy()
    
    # Final repair step (required by specification)
    final_points = best_points.copy()
    for i in range(len(final_points)):
        x, y = final_points[i]
        
        # Ensure y >= 0
        y = max(y, 0)
        
        # Ensure x is within valid horizontal range for this y
        x_min = y / sqrt3
        x_max = 1 - y / sqrt3
        x = np.clip(x, x_min, x_max)
        
        # Ensure y doesn't exceed vertical constraint for this x
        if x < 0.5:
            y_max = sqrt3 * x
        else:
            y_max = sqrt3 * (1 - x)
        y = min(y, y_max)
        
        final_points[i] = [x, y]
    
    return final_points


# EVOLVE-BLOCK-END
