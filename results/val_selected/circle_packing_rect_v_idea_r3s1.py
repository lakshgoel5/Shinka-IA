# EVOLVE-BLOCK-START
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist


def circle_packing21() -> np.ndarray:
    """
    Optimizes placement of 21 non-overlapping circles in a rectangle with perimeter 4
    using sequential quadratic programming (SLSQP) with multiple restarts.
    
    Approach:
    - Uses scipy's SLSQP optimizer for constrained optimization
    - Implements multiple restart strategies with diverse initial configurations
    - Applies proper penalty methods for constraint violations
    - Includes robust repair mechanisms to ensure validity
    """
    
    def generate_initial_guesses():
        """Generate multiple high-quality initial guesses"""
        guesses = []
        
        # Strategy 1: Hexagonal packing with slight perturbation
        np.random.seed(42)
        vars = np.zeros(21 * 3)
        # Arrange in 3 rows of 7 circles (hexagonal pattern)
        for i in range(3):
            for j in range(7):
                idx = i * 7 + j
                if idx >= 21:
                    break
                # Hexagonal arrangement
                x = j * 0.3 - 1.0 + (0.15 if i % 2 == 1 else 0.0)
                y = i * 0.25 - 0.5
                r = 0.08 + np.random.uniform(-0.01, 0.01)
                vars[3*idx] = x
                vars[3*idx+1] = y
                vars[3*idx+2] = r
        guesses.append(vars)
        
        # Strategy 2: Rectangular grid with some randomness
        np.random.seed(123)
        vars = np.zeros(21 * 3)
        for i in range(7):
            for j in range(3):
                idx = i * 3 + j
                if idx >= 21:
                    break
                x = j * 0.4 - 0.6
                y = i * 0.3 - 0.9
                r = 0.07 + np.random.uniform(-0.01, 0.01)
                vars[3*idx] = x
                vars[3*idx+1] = y
                vars[3*idx+2] = r
        guesses.append(vars)
        
        # Strategy 3: Random but with some spatial distribution
        np.random.seed(456)
        vars = np.zeros(21 * 3)
        for i in range(21):
            # Use a more structured random approach
            x = np.random.uniform(-0.9, 0.9)
            y = np.random.uniform(-0.9, 0.9)
            r = np.random.uniform(0.04, 0.12)
            vars[3*i] = x
            vars[3*i+1] = y
            vars[3*i+2] = r
        guesses.append(vars)
        
        # Strategy 4: More refined initial configuration
        np.random.seed(789)
        vars = np.zeros(21 * 3)
        # Try to place circles in a way that maximizes space utilization
        centers = []
        radii = []
        
        # Place some larger circles in central regions, smaller ones at edges
        center_positions = [
            (-0.5, 0.0), (0.0, 0.0), (0.5, 0.0),
            (-0.5, 0.3), (0.0, 0.3), (0.5, 0.3),
            (-0.5, -0.3), (0.0, -0.3), (0.5, -0.3),
            (-0.2, 0.2), (0.2, 0.2), (-0.2, -0.2), (0.2, -0.2),
            (-0.4, 0.1), (0.4, 0.1), (-0.4, -0.1), (0.4, -0.1),
            (0.0, 0.5), (0.0, -0.5),
            (-0.3, 0.0), (0.3, 0.0)
        ]
        
        for i in range(21):
            if i < len(center_positions):
                x, y = center_positions[i]
                r = 0.07 + np.random.uniform(-0.01, 0.01)
            else:
                x = np.random.uniform(-0.8, 0.8)
                y = np.random.uniform(-0.8, 0.8)
                r = np.random.uniform(0.05, 0.1)
            vars[3*i] = x
            vars[3*i+1] = y
            vars[3*i+2] = r
        guesses.append(vars)
        
        return guesses
    
    def objective(vars):
        """Minimize negative sum of radii (maximize sum of radii)"""
        radii = vars[2::3]
        return -np.sum(radii)
    
    def constraint_overlap(vars):
        """Constraint: no overlapping circles"""
        # Extract coordinates and radii
        coords = vars[::3].reshape(-1, 1)  # x coordinates
        coords = np.column_stack([coords, vars[1::3].reshape(-1, 1)])  # y coordinates  
        radii = vars[2::3]  # radii
        
        # Compute pairwise distances
        distances = cdist(coords, coords)
        
        # Create matrix of sum of radii for each pair
        radii_matrix = np.outer(radii, np.ones_like(radii))
        radius_sums = radii_matrix + radii_matrix.T
        
        # For each pair, the constraint is distance >= sum_radii
        # So we want: distance - sum_radii >= 0
        # Return negative values for violated constraints (negative means constraint not met)
        violations = distances - radius_sums
        
        # Only consider upper triangular to avoid double counting
        mask = np.triu(np.ones_like(violations), k=1).astype(bool)
        violations = violations[mask]
        
        return violations
    
    def constraint_perimeter(vars):
        """Constraint: perimeter ≤ 4"""
        coords = vars[::3].reshape(-1, 1)  # x coordinates
        coords = np.column_stack([coords, vars[1::3].reshape(-1, 1)])  # y coordinates  
        radii = vars[2::3]  # radii
        
        # Compute bounding box
        min_x = np.min(coords[:, 0] - radii)
        max_x = np.max(coords[:, 0] + radii)
        min_y = np.min(coords[:, 1] - radii)
        max_y = np.max(coords[:, 1] + radii)
        
        width = max_x - min_x
        height = max_y - min_y
        
        # Constraint is w + h <= 2
        # Return negative values for violated constraints
        return 2.0 - (width + height)
    
    def constraint_nonnegative_radius(vars):
        """Constraint: all radii >= 0"""
        radii = vars[2::3]
        return radii  # Return positive values when constraints are satisfied
    
    # Generate multiple initial guesses
    initial_guesses = generate_initial_guesses()
    
    best_result = None
    best_score = -float('inf')
    
    # Try multiple restarts with different strategies
    for seed, guess in enumerate(initial_guesses):
        try:
            # Use bounds that prevent extreme positions that might violate perimeter
            bounds = [(-2.0, 2.0)] * (21 * 3)  # Allow wider range initially
            
            # Run optimization with SLSQP
            result = minimize(
                objective,
                guess,
                method='SLSQP',
                bounds=bounds,
                constraints=[
                    {'type': 'ineq', 'fun': lambda v: constraint_overlap(v)},
                    {'type': 'ineq', 'fun': lambda v: constraint_perimeter(v)},
                    {'type': 'ineq', 'fun': lambda v: constraint_nonnegative_radius(v)}
                ],
                options={'maxiter': 200, 'ftol': 1e-6, 'gtol': 1e-6}
            )
            
            if result.success:
                # Evaluate the actual solution (not augmented objective)
                actual_score = -objective(result.x)
                if actual_score > best_score:
                    best_score = actual_score
                    best_result = result.x.copy()
        except Exception:
            continue
    
    # Fallback to best initial guess if no optimization succeeded
    if best_result is None:
        # Find best initial guess based on sum of radii
        best_init_score = -float('inf')
        for guess in initial_guesses:
            init_score = -objective(guess)
            if init_score > best_init_score:
                best_init_score = init_score
                best_result = guess.copy()
    
    # Convert optimized variables back to circles format
    circles = np.zeros((21, 3))
    for i in range(21):
        circles[i] = [best_result[3*i], best_result[3*i+1], best_result[3*i+2]]
    
    # Repair pass to ensure validity
    def repair_packing(circles):
        circles = circles.copy()
        
        # Clip negative radii
        circles[:, 2] = np.maximum(circles[:, 2], 1e-10)
        
        # Resolve overlaps through iterative correction
        max_iter = 200
        for iteration in range(max_iter):
            changed = False
            min_ratio = 1.0
            
            # Check all pairs for overlaps
            for i in range(len(circles)):
                for j in range(i+1, len(circles)):
                    dx = circles[i, 0] - circles[j, 0]
                    dy = circles[i, 1] - circles[j, 1]
                    distance = np.sqrt(dx*dx + dy*dy)
                    r_sum = circles[i, 2] + circles[j, 2]
                    
                    if distance < r_sum and distance > 1e-12:
                        separation = r_sum - distance
                        ratio = distance / r_sum
                        min_ratio = min(min_ratio, ratio)
                        changed = True
                        
                        # Separate circles
                        if distance > 1e-12:
                            dx_norm = dx / distance
                            dy_norm = dy / distance
                            separation_amount = separation * 0.5
                            circles[i, 0] += dx_norm * separation_amount
                            circles[i, 1] += dy_norm * separation_amount
                            circles[j, 0] -= dx_norm * separation_amount
                            circles[j, 1] -= dy_norm * separation_amount
                        else:
                            # In case of exact coincidence, jitter slightly
                            circles[i, 0] += np.random.uniform(-0.001, 0.001)
                            circles[i, 1] += np.random.uniform(-0.001, 0.001)
                            
            if not changed:
                break
                
            # Apply proportional scaling if needed to ensure valid overlap resolution
            if min_ratio < 1.0:
                scale_factor = min_ratio * 0.999
                circles[:, 2] *= scale_factor
        
        # Final adjustment to perimeter constraint
        min_x = np.min(circles[:, 0] - circles[:, 2])
        max_x = np.max(circles[:, 0] + circles[:, 2])
        min_y = np.min(circles[:, 1] - circles[:, 2])
        max_y = np.max(circles[:, 1] + circles[:, 2])
        
        box_width = max_x - min_x
        box_height = max_y - min_y
        
        if box_width + box_height > 2.0:
            scale_factor = 1.999 / (box_width + box_height)
            circles[:, 0] *= scale_factor
            circles[:, 1] *= scale_factor
            circles[:, 2] *= scale_factor
            
        return circles
    
    circles = repair_packing(circles)
    return circles


# EVOLVE-BLOCK-END

if __name__ == "__main__":
    circles = circle_packing21()
    print(f"Radii sum: {np.sum(circles[:,-1])}")
