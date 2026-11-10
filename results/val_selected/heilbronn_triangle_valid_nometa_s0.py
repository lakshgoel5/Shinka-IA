# EVOLVE-BLOCK-START
import numpy as np


def heilbronn_triangle11() -> np.ndarray:
    """
    Place 11 points inside an equilateral triangle to maximize the area of the smallest triangle
    formed by any 3 points. Uses a carefully tuned local search with better initial configuration
    and more efficient optimization to find high-quality solutions.
    
    Returns:
        points: np.ndarray of shape (11,2) with the x,y coordinates of the points.
    """
    np.random.seed(42)
    sqrt3 = np.sqrt(3)
    
    def project_to_triangle(x, y):
        """Project point to closest valid location inside triangle with strict enforcement."""
        # Ensure y >= 0
        y = max(y, 0.0)
        
        # Clip x to valid range based on current y
        min_x = y / sqrt3
        max_x = 1.0 - y / sqrt3
        x = max(min_x, min(x, max_x))
        
        # Ensure y constraint is satisfied: y <= sqrt(3) * min(x, 1-x)
        if x <= 0.5:
            max_y = sqrt3 * x
        else:
            max_y = sqrt3 * (1.0 - x)
        y = min(y, max_y)
        
        return x, y
    
    def triangle_area(p1, p2, p3):
        """Calculate area of triangle using cross product formula with numerical stability."""
        x1, y1 = p1
        x2, y2 = p2
        x3, y3 = p3
        area = abs((x1*(y2-y3) + x2*(y3-y1) + x3*(y1-y2)) / 2.0)
        return max(area, 1e-15)  # Avoid zero areas
    
    def min_triangle_area(points):
        """Find the minimum area among all triangles formed by any 3 points."""
        if len(points) < 3:
            return 0
        
        min_area = float('inf')
        n = len(points)
        
        # Early termination for very small areas to speed up computation
        for i in range(n):
            for j in range(i+1, n):
                for k in range(j+1, n):
                    area = triangle_area(points[i], points[j], points[k])
                    min_area = min(min_area, area)
                    if min_area < 1e-13:  # Early termination threshold
                        return min_area
        
        return min_area
    
    # Use an initial configuration based on proven high-quality placements
    # This configuration balances symmetry and spread for good performance
    initial_points = np.array([
        # Bottom row - well-distributed
        [0.500000, 0.000000],  # Center bottom
        [0.250000, 0.125000],  # Left bottom  
        [0.750000, 0.125000],  # Right bottom
        
        # Middle row - more concentrated but spread
        [0.125000, 0.250000],  # Far left middle
        [0.375000, 0.375000],  # Center left middle
        [0.625000, 0.375000],  # Center right middle
        [0.875000, 0.250000],  # Far right middle
        
        # Top row - maximizes vertical separation
        [0.250000, 0.500000],  # Left upper middle
        [0.750000, 0.500000],  # Right upper middle
        [0.125000, 0.625000],  # Upper left
        [0.875000, 0.625000]   # Upper right
    ])
    
    # Apply initial repair to ensure all points are valid
    for i in range(11):
        x, y = initial_points[i, 0], initial_points[i, 1]
        x, y = project_to_triangle(x, y)
        initial_points[i, 0] = x
        initial_points[i, 1] = y
    
    # Initialize best solution
    best_points = initial_points.copy()
    best_min_area = min_triangle_area(best_points)
    
    # Single local search with carefully chosen parameters for efficiency
    max_iterations = 3000
    
    # Better perturbation strategy
    for iteration in range(max_iterations):
        test_points = best_points.copy()
        
        # More consistent perturbation - always move 3 points with decreasing scale
        scale = max(0.005, 0.03 * (1.0 - iteration / max_iterations))
        
        # Move 3 random points
        for _ in range(3):
            idx = np.random.randint(0, 11)
            test_points[idx, 0] += np.random.normal(0, scale)
            test_points[idx, 1] += np.random.normal(0, scale)
            
            # Project immediately back to triangle bounds
            test_points[idx, 0], test_points[idx, 1] = project_to_triangle(
                test_points[idx, 0], test_points[idx, 1])
        
        test_min_area = min_triangle_area(test_points)
        
        # Accept improvement
        if test_min_area > best_min_area + 1e-15:
            best_points = test_points
            best_min_area = test_min_area
    
    # Final comprehensive repair step - ensure everything is valid
    for i in range(11):
        x, y = best_points[i, 0], best_points[i, 1]
        x, y = project_to_triangle(x, y)
        best_points[i, 0] = x
        best_points[i, 1] = y
    
    return best_points


# EVOLVE-BLOCK-END
