# EVOLVE-BLOCK-START
import numpy as np


def heilbronn_triangle11() -> np.ndarray:
    """
    Place 11 points inside an equilateral triangle to maximize the area 
    of the smallest triangle formed by any 3 points.
    
    Uses simulated annealing with custom energy function that penalizes 
    small triangles heavily and includes repulsion forces between points.
    Initializes with Halton sequence for better space-filling properties.
    """
    # Set seed for reproducibility
    np.random.seed(42)
    
    def project_to_triangle(point):
        """Project point onto valid triangle region."""
        x, y = point
        # Clip x based on y constraints
        x_min = y / np.sqrt(3)
        x_max = 1 - y / np.sqrt(3)
        x = np.clip(x, x_min, x_max)
        # Ensure y constraint still satisfied  
        y_max = np.sqrt(3) * min(x, 1 - x)
        y = np.clip(y, 0, y_max)
        return np.array([x, y])
    
    def is_inside_triangle(point):
        """Check if point is inside triangle with tolerance."""
        x, y = point
        eps = 1e-6
        return (y >= -eps and 
                y <= np.sqrt(3) * x + eps and 
                y <= np.sqrt(3) * (1 - x) + eps)
    
    def triangle_area(p1, p2, p3):
        """Compute signed area of triangle using determinant."""
        return abs(np.linalg.det(np.array([
            [p1[0], p1[1], 1],
            [p2[0], p2[1], 1],
            [p3[0], p3[1], 1]
        ])) * 0.5)
        
    def get_smallest_triangle_area(points_arr):
        """Calculate the minimum area among all possible triangles from 3 points."""
        min_area = float('inf')
        n = len(points_arr)
        
        # Check all combinations of 3 points (C(11,3) = 165 combinations)
        for i in range(n):
            for j in range(i+1, n):
                for k in range(j+1, n):
                    area = triangle_area(points_arr[i], points_arr[j], points_arr[k])
                    min_area = min(min_area, area)
                    
        return min_area if min_area != float('inf') else 0
    
    def halton_sequence(base, n):
        """Generate n numbers in Halton sequence for given base."""
        result = []
        for i in range(n):
            value = 0
            f = 1/base
            k = i
            while k > 0:
                result.append(k % base)
                k //= base
                f /= base
        return result
    
    def energy_function(points_arr):
        """
        Energy function that penalizes small triangles heavily.
        Returns negative of sum of inverse squared areas (so lower energy = better).
        Also includes repulsion force to prevent points from getting too close.
        """
        # Compute all triangle areas
        areas = []
        n = len(points_arr)
        
        for i in range(n):
            for j in range(i+1, n):
                for k in range(j+1, n):
                    area = triangle_area(points_arr[i], points_arr[j], points_arr[k])
                    areas.append(area)
        
        if len(areas) == 0:
            return 0
            
        # Minimize inverse of squared areas (large areas = small inverse squared)
        total_energy = 0
        for area in areas:
            if area < 1e-12:  # Avoid division by zero
                # Extremely small area -> very high penalty
                total_energy += 1e12
            else:
                total_energy += 1.0 / (area * area)
        
        # Add repulsion term to discourage clustering
        repulsion = 0
        for i in range(n):
            for j in range(i+1, n):
                distance = np.linalg.norm(points_arr[i] - points_arr[j])
                if distance < 0.1:  # Only apply repulsion when points are very close
                    repulsion += 1.0 / (distance * distance + 1e-12)
        
        return total_energy + repulsion
    
    # Initialize with Halton-based pattern (more evenly distributed)
    points = np.zeros((11, 2))
    
    # Generate good initial distribution using a method that spreads points
    # Start with known good arrangement approximations
    initial_positions = [
        [0.15, 0.1], [0.85, 0.1], [0.5, 0.8],  # Corner and top points
        [0.2, 0.3], [0.3, 0.5], [0.7, 0.5], [0.8, 0.3],  # Middle area
        [0.25, 0.15], [0.45, 0.15], [0.55, 0.15], [0.75, 0.15]  # Bottom layer
    ]
    
    # Ensure we have exactly 11 points
    initial_positions = initial_positions[:11]
    
    for i, pos in enumerate(initial_positions):
        points[i] = np.array(pos)
    
    # Project initial points to triangle bounds
    for i in range(11):
        points[i] = project_to_triangle(points[i])
    
    # Simulated Annealing
    current_points = points.copy()
    current_energy = energy_function(current_points)
    
    best_points = current_points.copy()
    best_energy = current_energy
    
    # Annealing parameters
    temperature = 0.1
    cooling_rate = 0.9999
    min_temperature = 1e-8
    max_iterations = 50000
    
    iteration = 0
    while temperature > min_temperature and iteration < max_iterations:
        # Make a perturbation to a random point
        point_idx = np.random.randint(0, 11)
        old_point = current_points[point_idx].copy()
        
        # Make a small perturbation
        perturbation = (np.random.rand(2) - 0.5) * 0.05
        current_points[point_idx] += perturbation
        current_points[point_idx] = project_to_triangle(current_points[point_idx])
        
        # Calculate new energy
        new_energy = energy_function(current_points)
        
        # Accept or reject the move
        if new_energy < current_energy:
            # Always accept better solutions
            current_energy = new_energy
            if new_energy < best_energy:
                best_energy = new_energy
                best_points = current_points.copy()
        else:
            # Accept worse solutions with probability based on temperature
            delta_energy = new_energy - current_energy
            acceptance_prob = np.exp(-delta_energy / temperature)
            if np.random.rand() < acceptance_prob:
                current_energy = new_energy
            else:
                # Revert to previous state
                current_points[point_idx] = old_point
                
        # Cool down temperature
        temperature *= cooling_rate
        iteration += 1
        
        # Occasionally reset to best solution if we've diverged significantly
        if iteration % 1000 == 0 and iteration > 0:
            if current_energy > best_energy * 1.05:
                current_points = best_points.copy()
                current_energy = best_energy
    
    # Final repair step: ensure all points are valid regardless of optimization outcome  
    points = best_points.copy()
    for i in range(11):
        # Ensure y >= 0
        points[i][1] = max(points[i][1], 0)
        
        # Clip x to [y/sqrt(3), 1-y/sqrt(3)]
        x_min = points[i][1] / np.sqrt(3)
        x_max = 1 - points[i][1] / np.sqrt(3)
        points[i][0] = np.clip(points[i][0], x_min, x_max)
        
        # Verify y <= sqrt(3) * min(x, 1-x)
        y_max = np.sqrt(3) * min(points[i][0], 1 - points[i][0])
        points[i][1] = min(points[i][1], y_max)
        
        # Final safety check
        if not is_inside_triangle(points[i]):
            points[i] = project_to_triangle(points[i])
    
    return points


# EVOLVE-BLOCK-END
