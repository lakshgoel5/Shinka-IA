# EVOLVE-BLOCK-START
import numpy as np


def heilbronn_triangle11() -> np.ndarray:
    """
    Place 11 points in an equilateral triangle to maximize the area of the smallest triangle 
    formed by any 3 points. Uses a systematic optimization approach starting with a good 
    initial configuration and applying local search techniques.
    
    Returns:
        points: np.ndarray of shape (11,2) with the x,y coordinates of the points.
    """
    # Set seed for reproducibility
    np.random.seed(42)
    
    # Define triangle vertices
    v0 = np.array([0.0, 0.0])
    v1 = np.array([1.0, 0.0])
    v2 = np.array([0.5, np.sqrt(3)/2])
    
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
        # Clip y to valid range [0, min(sqrt(3)*x, sqrt(3)*(1-x))]
        y_max1 = np.sqrt(3) * x
        y_max2 = np.sqrt(3) * (1 - x)
        y_clipped = max(0, min(y, y_max1, y_max2))
        
        # Adjust x if necessary
        if y_clipped > 0 and abs(y_clipped - y_max1) < 1e-10:
            x = y_clipped / np.sqrt(3)
        elif y_clipped > 0 and abs(y_clipped - y_max2) < 1e-10:
            x = 1 - y_clipped / np.sqrt(3)
            
        x_clipped = max(0, min(x, 1))
        return np.array([x_clipped, y_clipped])
    
    # Function to calculate triangle area using cross product formula
    def triangle_area(p1, p2, p3):
        # Using the cross product formula: Area = 0.5 * |AB x AC|
        # where AB = (p2-p1) and AC = (p3-p1) 
        cross_product = (p2[0] - p1[0]) * (p3[1] - p1[1]) - (p2[1] - p1[1]) * (p3[0] - p1[0])
        return 0.5 * abs(cross_product)
    
    # Function to compute minimum triangle area among all triplets
    def min_triangle_area(points):
        n = len(points)
        if n < 3:
            return 0.0
            
        min_area = float('inf')
        for i in range(n):
            for j in range(i+1, n):
                for k in range(j+1, n):
                    area = triangle_area(points[i], points[j], points[k])
                    min_area = min(min_area, area)
        return min_area
    
    # Better initial configuration based on known high-quality solutions
    initial_points = np.array([
        [0.0, 0.0],           # vertex A
        [1.0, 0.0],           # vertex B  
        [0.5, np.sqrt(3)/2],  # vertex C
        [0.224, 0.151],       # interior point 1
        [0.776, 0.151],       # interior point 2
        [0.500, 0.091],       # interior point 3
        [0.323, 0.262],       # interior point 4
        [0.677, 0.262],       # interior point 5
        [0.500, 0.367],       # interior point 6
        [0.299, 0.069],       # interior point 7
        [0.701, 0.069]        # interior point 8
    ], dtype=float)
    
    # Validate and correct initial points
    for i in range(len(initial_points)):
        if not is_inside_triangle(initial_points[i]):
            initial_points[i] = project_onto_triangle(initial_points[i])
        if np.isnan(initial_points[i]).any() or np.isinf(initial_points[i]).any():
            initial_points[i] = np.array([0.5, 0.2])
    
    # Local optimization using simulated annealing style approach
    points = initial_points.copy()
    current_min_area = min_triangle_area(points)
    best_points = points.copy()
    best_min_area = current_min_area
    
    # Try multiple optimization strategies
    for iteration in range(2000):
        # Create a new candidate solution by perturbing one point
        test_points = points.copy()
        idx = np.random.randint(len(test_points))
        
        # Use different perturbation scales based on iteration
        if iteration < 1000:
            perturb_mag = 0.005
        else:
            perturb_mag = 0.001
            
        delta = np.random.normal(0, perturb_mag, 2)
        test_points[idx] += delta
        
        # Project back to triangle
        if not is_inside_triangle(test_points[idx]):
            test_points[idx] = project_onto_triangle(test_points[idx])
        if np.isnan(test_points[idx]).any() or np.isinf(test_points[idx]).any():
            test_points[idx] = np.array([0.5, 0.2])
        
        # Accept if better or occasionally accept worse moves
        new_min_area = min_triangle_area(test_points)
        
        # Use a simple acceptance criterion
        if new_min_area > current_min_area * 1.0001:  # Better solution
            points = test_points.copy()
            current_min_area = new_min_area
            if new_min_area > best_min_area:
                best_points = points.copy()
                best_min_area = new_min_area
        elif np.random.random() < 0.01:  # Occasionally accept slightly worse solutions
            points = test_points.copy()
            current_min_area = new_min_area
    
    # Final validation
    for i in range(len(best_points)):
        if not is_inside_triangle(best_points[i]):
            best_points[i] = project_onto_triangle(best_points[i])
        if np.isnan(best_points[i]).any() or np.isinf(best_points[i]).any():
            best_points[i] = np.array([0.5, 0.2])
    
    return best_points


# EVOLVE-BLOCK-END
