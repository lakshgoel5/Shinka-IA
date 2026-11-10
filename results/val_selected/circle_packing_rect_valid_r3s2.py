import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist


def circle_packing21() -> np.ndarray:
    """
    Places 21 non-overlapping circles inside a rectangle of perimeter 4 to maximize sum of radii.
    Uses multiple initialization strategies with iterative optimization and robust repair.
    
    Returns:
        circles: np.array of shape (21,3), where the i-th row (x,y,r) stores the (x,y) coordinates 
                 of the i-th circle of radius r.
    """
    
    def create_hexagonal_layout():
        """Create a hexagonal lattice packing - efficient for dense arrangements."""
        circles = []
        # 5 rows: 4,5,4,5,4 circles respectively
        base_radius = 0.115
        spacing_x = base_radius * 2.02  
        spacing_y = base_radius * np.sqrt(3.0) * 1.01
        
        row_configs = [(0, 4), (1, 5), (2, 4), (3, 5), (4, 4)]
        
        for row_idx, num_cols in row_configs:
            y_offset = (row_idx - 2) * spacing_y
            x_offset = 0 if row_idx % 2 == 0 else spacing_x / 2
            
            for col in range(num_cols):
                x = (col - (num_cols - 1) / 2 + x_offset) * spacing_x
                y = y_offset
                
                # Add small perturbations to avoid perfect symmetry
                r = base_radius * (0.98 + np.random.random() * 0.04)
                circles.append([x, y, r])
        
        return np.array(circles[:21])
    
    def create_random_distributed():
        """Create a random layout with spatial distribution to avoid clustering issues."""
        circles = []
        # Create clusters to avoid too much randomness
        for cluster in range(5):
            # Cluster center
            cx = (cluster - 2) * 0.25
            cy = (cluster % 2 - 0.5) * 0.25
            
            # Within-cluster placement
            for i in range(4):
                # Use polar coordinates for clustering
                angle = np.random.random() * 2 * np.pi
                radius = np.random.random() * 0.15
                x = cx + radius * np.cos(angle)
                y = cy + radius * np.sin(angle)
                
                # Small random variation in radius
                r = 0.08 + np.random.random() * 0.07
                circles.append([x, y, r])
                
        # Fill remaining spots with scattered points
        while len(circles) < 21:
            x = np.random.uniform(-0.4, 0.4)
            y = np.random.uniform(-0.4, 0.4)
            r = 0.07 + np.random.random() * 0.08
            circles.append([x, y, r])
            
        return np.array(circles[:21])
    
    def create_concentric_layout():
        """Create a concentric circular arrangement focusing on central density."""
        circles = []
        base_radius = 0.1
        
        # Place points in concentric rings with increasing size
        rings = [0.1, 0.2, 0.3, 0.4]
        ring_counts = [3, 5, 7, 6]  # More points on outer rings
        
        for ring_idx, (radius, count) in enumerate(zip(rings, ring_counts)):
            if len(circles) >= 21:
                break
            for i in range(count):
                if len(circles) >= 21:
                    break
                angle = 2 * np.pi * i / count
                x = radius * np.cos(angle)
                y = radius * np.sin(angle)
                r = base_radius * (0.95 + np.random.random() * 0.1)
                circles.append([x, y, r])
        
        # Fill any remaining slots with scattered points
        while len(circles) < 21:
            x = np.random.uniform(-0.4, 0.4)
            y = np.random.uniform(-0.4, 0.4)
            r = base_radius * (0.8 + np.random.random() * 0.2)
            circles.append([x, y, r])
            
        return np.array(circles[:21])
    
    def create_elongated_layout():
        """Create an elongated horizontal arrangement to test boundary conditions."""
        circles = []
        base_radius = 0.09
        # Spread horizontally, vary vertical positions
        for i in range(21):
            x = (i - 10) * 0.18  # Wide horizontal spacing
            y = np.random.uniform(-0.3, 0.3)  # Vertical spread
            r = base_radius * (0.85 + np.random.random() * 0.2)
            circles.append([x, y, r])
        return np.array(circles)
    
    def objective_function(params):
        """Minimize negative sum of radii (i.e., maximize sum)."""
        return -np.sum(params.reshape((21, 3))[:, 2])
    
    def overlap_constraints(params):
        """Constraint: all pairs of circles must maintain minimum distance."""
        circles = params.reshape((21, 3))
        # Compute pairwise distances
        distances = cdist(circles[:, :2], circles[:, :2])
        # Compute minimum required distances (sum of radii)
        radii = circles[:, 2]
        min_distances = radii[:, np.newaxis] + radii[np.newaxis, :]
        # For each pair, we want distance >= min_distance
        # So we return positive values when constraint is violated
        violations = distances - min_distances
        # Only return upper triangle violations (avoid double counting)
        mask = np.triu(np.ones_like(violations, dtype=bool), k=1)
        return violations[mask]
    
    def perimeter_constraint(params):
        """Constraint: total width + height <= 2 (perimeter constraint)."""
        circles = params.reshape((21, 3))
        x_coords = circles[:, 0]
        y_coords = circles[:, 1]
        radii = circles[:, 2]
        
        min_x = np.min(x_coords - radii)
        max_x = np.max(x_coords + radii)
        min_y = np.min(y_coords - radii)
        max_y = np.max(y_coords + radii)
        
        width = max_x - min_x
        height = max_y - min_y
        # Return positive when constraint is violated (w+h > 2)
        return 2 - (width + height)
    
    def repair_solution(circles):
        """
        Robust repair to ensure all constraints are met:
        1. All radii >= 0
        2. No overlaps (minimum separation enforced)
        3. Perimeter constraint w + h <= 2
        """
        # Ensure all radii are non-negative
        circles[:, 2] = np.maximum(circles[:, 2], 1e-12)
        
        # Phase 1: Aggressive overlap resolution 
        for _ in range(50):
            changed = False
            for i in range(21):
                for j in range(i+1, 21):
                    dx = circles[i, 0] - circles[j, 0]
                    dy = circles[i, 1] - circles[j, 1]
                    distance = np.sqrt(dx*dx + dy*dy)
                    min_dist = circles[i, 2] + circles[j, 2]
                    
                    if distance < min_dist * 0.9999 and distance > 1e-12:
                        # Shrink both circles to eliminate overlap
                        factor = distance / (min_dist + 1e-12) * 0.99999
                        circles[i, 2] *= factor
                        circles[j, 2] *= factor
                        changed = True
            if not changed:
                break
        
        # Phase 2: Fine-tune overlaps
        for _ in range(10):
            changed = False
            for i in range(21):
                for j in range(i+1, 21):
                    dx = circles[i, 0] - circles[j, 0]
                    dy = circles[i, 1] - circles[j, 1]
                    distance = np.sqrt(dx*dx + dy*dy)
                    min_dist = circles[i, 2] + circles[j, 2]
                    
                    if distance < min_dist * 0.9999 and distance > 1e-12:
                        # Even smaller adjustment
                        factor = distance / (min_dist + 1e-12) * 0.999999
                        circles[i, 2] *= factor
                        circles[j, 2] *= factor
                        changed = True
            if not changed:
                break
        
        # Phase 3: Enforce perimeter constraint
        x_coords = circles[:, 0]
        y_coords = circles[:, 1]
        radii = circles[:, 2]
        
        min_x = np.min(x_coords - radii)
        max_x = np.max(x_coords + radii)
        min_y = np.min(y_coords - radii)
        max_y = np.max(y_coords + radii)
        
        width = max_x - min_x
        height = max_y - min_y
        
        if width + height > 2.0001:
            scale = 1.9999 / (width + height)
            circles[:, 0] *= scale
            circles[:, 1] *= scale
            circles[:, 2] *= scale
            
        return circles
    
    # Multi-start optimization approach
    best_sum = -np.inf
    best_circles = None
    
    # Define initial layout strategies
    strategies = [create_hexagonal_layout, create_random_distributed, 
                  create_concentric_layout, create_elongated_layout]
    
    # Set seeds for reproducibility and exploration
    seeds = [42, 123, 456, 789, 999]
    
    for seed in seeds:
        np.random.seed(seed)
        
        for strategy in strategies:
            try:
                # Generate initial solution
                circles = strategy()
                circles = repair_solution(circles.copy())
                
                # Convert to flattened parameters for optimization
                flat_params = circles.flatten()
                
                # Set up constraints properly for optimization
                cons = [
                    {'type': 'ineq', 'fun': lambda p: overlap_constraints(p) - 1e-6},
                    {'type': 'ineq', 'fun': lambda p: perimeter_constraint(p) - 1e-6}
                ]
                
                # Run optimization with bounds to prevent extreme values
                result = minimize(
                    objective_function,
                    flat_params,
                    method='SLSQP',
                    constraints=cons,
                    options={'maxiter': 200, 'ftol': 1e-6, 'gtol': 1e-6}
                )
                
                # Extract solution
                optimized_circles = result.x.reshape((21, 3))
                
                # Apply final repair
                optimized_circles = repair_solution(optimized_circles)
                
                # Evaluate solution
                current_sum = np.sum(optimized_circles[:, 2])
                
                if current_sum > best_sum:
                    best_sum = current_sum
                    best_circles = optimized_circles.copy()
                    
            except Exception as e:
                continue  # Skip failed optimization attempts
    
    # If no good solution was found via optimization, return the best repair
    if best_circles is None:
        # Fallback: try multiple repairs on standard initializations
        fallback_strategies = [create_hexagonal_layout, create_random_distributed]
        for strategy in fallback_strategies:
            circles = strategy()
            circles = repair_solution(circles)
            current_sum = np.sum(circles[:, 2])
            if current_sum > best_sum:
                best_sum = current_sum
                best_circles = circles.copy()
    
    # Final guarantee of validity
    final_result = repair_solution(best_circles.copy()) if best_circles is not None else create_hexagonal_layout()
    
    return final_result


# EVOLVE-BLOCK-END

if __name__ == "__main__":
    circles = circle_packing21()
    print(f"Radii sum: {np.sum(circles[:,-1])}")
