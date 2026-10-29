# EVOLVE-BLOCK-START
import numpy as np


def heilbronn_triangle11() -> np.ndarray:
    """
    Place 11 points in an equilateral triangle to maximize the area of the smallest triangle 
    formed by any 3 points. Uses a hybrid approach starting with a well-distributed initial 
    configuration and applies local optimization to improve the minimum triangle area.
    
    Returns:
        points: np.ndarray of shape (11,2) with the x,y coordinates of the points.
    """
    # Set seed for reproducibility
    np.random.seed(42)
    
    # Function to check if point is inside triangle
    def is_inside_triangle(point):
        x, y = point
        # Check all three constraints with tolerance
        if y < -1e-6 or y > np.sqrt(3)*x + 1e-6 or y > np.sqrt(3)*(1-x) + 1e-6:
            return False
        return True
    
    # Function to project point onto triangle boundary if needed
    def project_onto_triangle(point):
        x, y = point
        # Clip y to valid range
        y_max1 = np.sqrt(3) * x
        y_max2 = np.sqrt(3) * (1 - x)
        y_clipped = max(0, min(y, y_max1, y_max2))
        
        # If x is out of bounds, adjust it
        if abs(y_clipped - y_max1) < 1e-10 and y_clipped != 0:
            x = y_clipped / np.sqrt(3)
        elif abs(y_clipped - y_max2) < 1e-10 and y_clipped != 0:
            x = 1 - y_clipped / np.sqrt(3)
            
        x_clipped = max(0, min(x, 1))
        return np.array([x_clipped, y_clipped])
    
    # Function to calculate the area of a triangle given 3 points using cross product
    def triangle_area(p1, p2, p3):
        # Using the cross product formula: Area = 0.5 * |AB x AC|
        cross_product = (p2[0] - p1[0]) * (p3[1] - p1[1]) - (p2[1] - p1[1]) * (p3[0] - p1[0])
        return 0.5 * abs(cross_product)
    
    # Function to find the minimum triangle area among all combinations of 3 points
    def min_triangle_area(points):
        min_area = float('inf')
        n = len(points)
        if n < 3:
            return 0.0
        for i in range(n):
            for j in range(i+1, n):
                for k in range(j+1, n):
                    area = triangle_area(points[i], points[j], points[k])
                    min_area = min(min_area, area)
        return min_area if min_area != float('inf') else 0.0

    # Start with a better initial configuration that's more evenly distributed
    # Use a pattern that avoids degenerate triangles
    initial_points = np.array([
        # Vertices of the triangle
        [0.0, 0.0],
        [1.0, 0.0], 
        [0.5, np.sqrt(3)/2],
        
        # More systematically distributed interior points
        [0.1, 0.1],
        [0.9, 0.1],
        [0.5, 0.15],
        [0.2, 0.3],
        [0.8, 0.3],
        [0.5, 0.4],
        [0.3, 0.2],
        [0.7, 0.2]
    ], dtype=float)
    
    # Ensure all points are within the triangle and valid
    points = initial_points.copy()
    for i in range(len(points)):
        if not is_inside_triangle(points[i]):
            points[i] = project_onto_triangle(points[i])
        if np.isnan(points[i]).any() or np.isinf(points[i]).any():
            points[i] = np.array([0.5, 0.2])

    # Simpler but more efficient optimization using gradient descent-style approach
    best_points = points.copy()
    best_min_area = min_triangle_area(best_points)
    max_iterations = 3000
    
    # Run multiple independent optimizations to avoid local minima
    for run in range(5):
        current_points = points.copy()
        current_min_area = min_triangle_area(current_points)
        
        # Use a simpler but more robust optimization strategy
        for iteration in range(max_iterations):
            # Choose a random point to modify
            idx = np.random.randint(len(current_points))
            
            # Adaptive step size - smaller as we progress
            step_size = max(0.001, 0.01 * (1.0 - iteration/max_iterations))
            
            # Create a neighbor solution by perturbing one point
            neighbor_points = current_points.copy()
            delta = np.random.normal(0, step_size, 2)
            neighbor_points[idx] += delta
            
            # Project back to triangle if needed
            if not is_inside_triangle(neighbor_points[idx]):
                neighbor_points[idx] = project_onto_triangle(neighbor_points[idx])
            if np.isnan(neighbor_points[idx]).any() or np.isinf(neighbor_points[idx]).any():
                neighbor_points[idx] = current_points[idx]
                
            # Calculate areas
            neighbor_area = min_triangle_area(neighbor_points)
            
            # Accept the improvement with some randomness to escape local minima
            if neighbor_area > current_min_area * 1.0001 or (neighbor_area > best_min_area and np.random.random() < 0.1):
                current_points = neighbor_points.copy()
                current_min_area = neighbor_area
                
                if neighbor_area > best_min_area:
                    best_points = current_points.copy()
                    best_min_area = neighbor_area
        
        # Reset with new random initial point for next run
        points = best_points.copy()

    # Final validation and cleanup
    for i in range(len(best_points)):
        if not is_inside_triangle(best_points[i]):
            best_points[i] = project_onto_triangle(best_points[i])
        if np.isnan(best_points[i]).any() or np.isinf(best_points[i]).any():
            best_points[i] = np.array([0.5, 0.2])

    return best_points


# EVOLVE-BLOCK-END
