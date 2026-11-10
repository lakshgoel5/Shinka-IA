# EVOLVE-BLOCK-START
import numpy as np
from scipy.optimize import minimize
import random

def circle_packing21() -> np.ndarray:
    """
    Optimizes placement of 21 non-overlapping circles in a rectangle of perimeter 4
    to maximize the sum of their radii using a multi-start local optimization approach.
    
    Returns:
        circles: np.array of shape (21,3), where the i-th row (x,y,r) stores 
        the (x,y) coordinates of the i-th circle of radius r.
    """
    # Set seeds for reproducibility  
    random.seed(42)
    np.random.seed(42)
    
    best_circles = None
    best_sum = 0
    
    # Multiple high-quality initial configurations
    configs = []
    
    # Configuration 1: Optimized hexagonal-like arrangement
    config1 = np.zeros((21, 3))
    # Varying radii to utilize space better
    radii = [0.06, 0.065, 0.07, 0.075, 0.08, 0.085, 0.09]
    row_positions = [0.2, 0.3, 0.4]  # y positions
    col_positions = [0.15, 0.35, 0.55, 0.75, 0.95, 1.15, 1.35]  # x positions
    
    for i in range(3):
        for j in range(7):
            idx = i * 7 + j
            # Staggered layout with varying radii
            x_offset = (i % 2) * 0.1
            config1[idx] = [
                col_positions[j] + x_offset,
                row_positions[i],
                radii[j % len(radii)]  # Distribute radii properly
            ]
    configs.append(config1)
    
    # Configuration 2: More evenly spaced with medium radii
    config2 = np.zeros((21, 3))
    for i in range(3):
        for j in range(7):
            idx = i * 7 + j
            config2[idx] = [
                0.2 + j * 0.2,
                0.15 + i * 0.1,
                0.075
            ]
    configs.append(config2)
    
    # Configuration 3: Concentrated arrangement near center
    config3 = np.zeros((21, 3))
    center_x, center_y = 1.0, 0.2
    for i in range(3):
        for j in range(7):
            idx = i * 7 + j
            angle = (i * 7 + j) * 0.4
            distance = 0.15 * (i * 0.5 + j * 0.1)
            config3[idx] = [
                center_x + distance * np.cos(angle),
                center_y + distance * np.sin(angle),
                0.07 + np.random.uniform(-0.01, 0.01)
            ]
    configs.append(config3)
    
    # Try optimization from each configuration with SLSQP
    for config in configs:
        try:
            # Objective function that maximizes sum of radii
            def objective(params):
                circles = params.reshape(-1, 3)
                # Minimize negative sum of radii (maximize sum)
                return -np.sum(circles[:, 2])
            
            # Constraint function for non-overlapping circles
            def constraint_func(params):
                circles = params.reshape(-1, 3)
                # Return violations (positive means constraint violated)
                violations = []
                for i in range(len(circles)):
                    for j in range(i+1, len(circles)):
                        dx = circles[i, 0] - circles[j, 0]
                        dy = circles[i, 1] - circles[j, 1]
                        dist = np.sqrt(dx*dx + dy*dy)
                        r_sum = circles[i, 2] + circles[j, 2]
                        # For valid non-overlap: dist >= r_sum, so we want dist - r_sum >= 0
                        violations.append(dist - r_sum)  # Positive when overlapping
                return np.array(violations)
            
            # Perimeter constraint: width + height <= 2
            def perimeter_constraint(params):
                circles = params.reshape(-1, 3)
                min_x = np.min(circles[:, 0] - circles[:, 2])
                max_x = np.max(circles[:, 0] + circles[:, 2])
                min_y = np.min(circles[:, 1] - circles[:, 2])
                max_y = np.max(circles[:, 1] + circles[:, 2])
                width = max_x - min_x
                height = max_y - min_y
                return 2.0 - (width + height)  # Should be >= 0 for valid solution
            
            # Define constraints for SLSQP
            cons = [
                {'type': 'ineq', 'fun': constraint_func},
                {'type': 'ineq', 'fun': perimeter_constraint}
            ]
            
            # Bounds: x in [0.001, 1.999], y in [0.001, 0.399], r in [0.001, 0.199]
            bounds = []
            for _ in range(21):
                bounds.extend([(0.001, 1.999), (0.001, 0.399), (0.001, 0.199)])
            
            # Run optimization with SLSQP
            result = minimize(
                objective,
                config.flatten(),
                method='SLSQP',
                bounds=bounds,
                constraints=cons,
                options={'maxiter': 1000, 'ftol': 1e-6}
            )
            
            if result.success:
                optimized = result.x.reshape(-1, 3)
                # Apply repair to ensure validity
                repaired = repair_solution(optimized)
                current_sum = np.sum(repaired[:, 2])
                if current_sum > best_sum and is_valid(repaired):
                    best_sum = current_sum
                    best_circles = repaired.copy()
        except Exception:
            continue  # Skip this optimization attempt if it fails
    
    # If no optimization succeeded, use the best initial configuration
    if best_circles is None:
        best_circles = configs[0]
        best_circles = repair_solution(best_circles)
    
    return best_circles

def is_valid(circles):
    """Check if solution satisfies all constraints."""
    if circles.shape != (21, 3):
        return False
    
    if np.isnan(circles).any():
        return False
    
    if (circles[:, 2] < 0).any():
        return False
    
    # Check for overlaps
    for i in range(len(circles)):
        for j in range(i+1, len(circles)):
            dx = circles[i, 0] - circles[j, 0]
            dy = circles[i, 1] - circles[j, 1]
            dist = np.sqrt(dx*dx + dy*dy)
            r_sum = circles[i, 2] + circles[j, 2]
            if dist < r_sum - 1e-6:
                return False
    
    # Check perimeter constraint (w + h <= 2)
    min_x = np.min(circles[:, 0] - circles[:, 2])
    max_x = np.max(circles[:, 0] + circles[:, 2])
    min_y = np.min(circles[:, 1] - circles[:, 2])
    max_y = np.max(circles[:, 1] + circles[:, 2])
    
    width = max_x - min_x
    height = max_y - min_y
    
    if width + height > 2.0 + 1e-6:
        return False
    
    return True

def repair_solution(circles):
    """Repair solution to ensure validity with minimal disruption."""
    # Step 1: Clip radii to be non-negative
    circles[:, 2] = np.maximum(circles[:, 2], 0)
    
    # Step 2: Resolve overlaps by reducing radii proportionally - more efficient approach
    changed = True
    iterations = 0
    while changed and iterations < 50:
        changed = False
        # Keep track of minimum ratio to scale all radii properly
        min_ratio = float('inf')
        pairs_to_fix = []
        
        for i in range(len(circles)):
            for j in range(i+1, len(circles)):
                dx = circles[i, 0] - circles[j, 0]
                dy = circles[i, 1] - circles[j, 1]
                dist = np.sqrt(dx*dx + dy*dy)
                r_sum = circles[i, 2] + circles[j, 2]
                
                if dist < r_sum - 1e-6:
                    # Found overlap - calculate scale factor
                    scale = dist / (r_sum + 1e-12)
                    if scale < min_ratio:
                        min_ratio = scale
                    pairs_to_fix.append((i, j))
        
        if min_ratio < 1 and min_ratio < float('inf'):
            # Scale down all radii proportionally
            scale_factor = min_ratio * 0.999999
            for i, j in pairs_to_fix:
                circles[i, 2] *= scale_factor
                circles[j, 2] *= scale_factor
            changed = True
            
        iterations += 1
    
    # Step 3: Adjust to fit within perimeter constraint
    min_x = np.min(circles[:, 0] - circles[:, 2])
    max_x = np.max(circles[:, 0] + circles[:, 2])
    min_y = np.min(circles[:, 1] - circles[:, 2])
    max_y = np.max(circles[:, 1] + circles[:, 2])
    
    width = max_x - min_x
    height = max_y - min_y
    
    if width + height > 2.0 + 1e-6:
        # Scale everything to fit
        scale = 2.0 / (width + height) * 0.999999
        circles[:, 0] *= scale
        circles[:, 1] *= scale
        circles[:, 2] *= scale
    
    return circles

# EVOLVE-BLOCK-END

if __name__ == "__main__":
    circles = circle_packing21()
    print(f"Radii sum: {np.sum(circles[:,-1])}")
