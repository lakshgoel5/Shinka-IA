# EVOLVE-BLOCK-START
import numpy as np
from scipy.optimize import minimize
import random


def circle_packing21() -> np.ndarray:
    """
    Optimizes placement of 21 non-overlapping circles in a rectangle of perimeter 4
    to maximize the sum of their radii using a hybrid approach with strategic restarts.
    
    Returns:
        circles: np.array of shape (21,3), where the i-th row (x,y,r) stores the (x,y) coordinates 
        of the i-th circle of radius r.
    """
    np.random.seed(42)  # For reproducibility
    n = 21
    
    def objective(x):
        """Minimize negative sum of radii (maximize sum of radii)"""
        radii = x[2::3]
        return -np.sum(radii)
    
    def constraint_func(x):
        """Constraint: distance between centers >= sum of radii"""
        positions_x = x[0::3]
        positions_y = x[1::3]
        radii = x[2::3]
        
        # More efficient constraint computation using vectorization
        constraints = []
        # Vectorized pairwise distance calculation
        for i in range(n):
            for j in range(i+1, n):
                dx = positions_x[i] - positions_x[j]
                dy = positions_y[i] - positions_y[j]
                distance = np.sqrt(dx*dx + dy*dy)
                radii_sum = radii[i] + radii[j]
                constraint_val = distance - radii_sum
                constraints.append(constraint_val)
        return np.array(constraints)
    
    def box_constraint(x):
        """Constraint that total width + height <= 2"""
        positions_x = x[0::3]
        positions_y = x[1::3]
        radii = x[2::3]
        
        min_x = np.min(positions_x - radii)
        max_x = np.max(positions_x + radii)
        min_y = np.min(positions_y - radii)
        max_y = np.max(positions_y + radii)
        
        width = max_x - min_x
        height = max_y - min_y
        
        return 2.0 - (width + height)
    
    # Bounds for variables: [x0,y0,r0,x1,y1,r1,...,x20,y20,r20]
    bounds = [(0, 2), (0, 2), (0, 1)] * n
    
    # Better initial strategies for faster convergence
    best_result = None
    best_sum = -float('inf')
    
    # Try fewer but smarter restarts
    for start_iter in range(10):
        try:
            x0 = []
            
            # Strategy 1: Hexagonal packing with good initial radius
            if start_iter < 7:
                rows = 5
                cols_per_row = [4, 5, 5, 5, 4]
                radius = 0.13 if start_iter % 2 == 0 else 0.12
                
                # Grid spacing parameters
                row_height = radius * np.sqrt(3)
                col_width = radius * 2.0
                
                idx = 0
                for row in range(rows):
                    num_cols = cols_per_row[row]
                    x_offset = (radius * 2.0 * (5 - num_cols) / 2.0) if row % 2 == 0 else (radius * 2.0 * (5 - num_cols) / 2.0 + radius)
                    for col in range(num_cols):
                        if idx >= n:
                            break
                        x = col * col_width + x_offset
                        y = row * row_height
                        # Add small random perturbation to break symmetries
                        x += random.uniform(-0.03, 0.03)
                        y += random.uniform(-0.03, 0.03)
                        # Vary radii slightly for better packing
                        r = radius * (0.95 + random.uniform(-0.05, 0.05))
                        x0.extend([x, y, r])
                        idx += 1
                    if idx >= n:
                        break
            else:
                # Strategy 2: Random placement with better spread
                for i in range(n):
                    x = random.uniform(0.1, 1.9)  
                    y = random.uniform(0.1, 1.9)
                    r = random.uniform(0.02, 0.14)
                    x0.extend([x, y, r])
            
            # Run optimization with tuned parameters
            options = {'maxiter': 100, 'ftol': 1e-5, 'gtol': 1e-5}
            
            # Use simpler constraint handling
            try:
                result = minimize(
                    objective,
                    x0,
                    method='SLSQP',
                    bounds=bounds,
                    constraints=[
                        {'type': 'ineq', 'fun': lambda x: constraint_func(x) + 1e-6},
                        {'type': 'ineq', 'fun': box_constraint}
                    ],
                    options=options,
                    tol=1e-5
                )
            except:
                # If SLSQP fails, fallback to L-BFGS-B (usually faster)
                result = minimize(
                    objective,
                    x0,
                    method='L-BFGS-B',
                    bounds=bounds,
                    options=options
                )
            
            if result.success:
                radii = result.x[2::3]
                radius_sum = np.sum(radii)
                
                if radius_sum > best_sum and radius_sum > 0:
                    best_sum = radius_sum
                    best_result = result.x.copy()
                    
        except Exception:
            continue
    
    # Convert best result to circles array or use hexagonal packing
    if best_result is None:
        circles = np.zeros((n, 3))
        rows = 5
        cols_per_row = [4, 5, 5, 5, 4]
        radius = 0.11
        row_height = radius * np.sqrt(3)
        col_width = radius * 2.0
        
        idx = 0
        for row in range(rows):
            num_cols = cols_per_row[row]
            x_offset = (radius * 2.0 * (5 - num_cols) / 2.0) if row % 2 == 0 else (radius * 2.0 * (5 - num_cols) / 2.0 + radius)
            for col in range(num_cols):
                x = col * col_width + x_offset
                y = row * row_height
                circles[idx] = [x, y, radius]
                idx += 1
                if idx >= n:
                    break
            if idx >= n:
                break
    else:
        result_x = best_result
        circles = np.zeros((n, 3))
        for i in range(n):
            circles[i] = [result_x[3*i], result_x[3*i+1], result_x[3*i+2]]
    
    # Apply robust repair step
    # 1. Clip radii to non-negative
    circles[:, 2] = np.maximum(circles[:, 2], 0.0)
    
    # 2. Repair overlaps - simplified approach focusing on severe violations
    max_attempts = 3
    for attempt in range(max_attempts):
        overlaps_found = False
        min_ratio = 1.0
        
        # Check for overlaps
        for i in range(n):
            for j in range(i+1, n):
                dx = circles[i, 0] - circles[j, 0]
                dy = circles[i, 1] - circles[j, 1]
                distance = np.sqrt(dx*dx + dy*dy)
                radii_sum = circles[i, 2] + circles[j, 2]
                
                if distance < radii_sum:
                    overlap = radii_sum - distance
                    ratio = 1.0 - overlap / (radii_sum + 1e-12)
                    min_ratio = min(min_ratio, ratio)
                    overlaps_found = True
        
        if not overlaps_found or min_ratio >= 0.999:
            break
            
        # Apply scaling to reduce all radii
        if min_ratio < 0.999:
            scale = min_ratio * (1.0 - 1e-9)
            circles[:, 2] *= scale
    
    # 3. Scale to fit perimeter constraint
    min_x = np.min(circles[:, 0] - circles[:, 2])
    max_x = np.max(circles[:, 0] + circles[:, 2])
    min_y = np.min(circles[:, 1] - circles[:, 2])
    max_y = np.max(circles[:, 1] + circles[:, 2])
    
    width = max_x - min_x
    height = max_y - min_y
    
    if width + height > 2.0:
        scale_factor = 2.0 / (width + height) * (1.0 - 1e-9)
        circles[:, 0] *= scale_factor
        circles[:, 1] *= scale_factor
        circles[:, 2] *= scale_factor
    
    return circles


# EVOLVE-BLOCK-END

if __name__ == "__main__":
    circles = circle_packing21()
    print(f"Radii sum: {np.sum(circles[:,-1])}")
