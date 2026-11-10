# EVOLVE-BLOCK-START
import numpy as np
from scipy.optimize import minimize


def circle_packing21() -> np.ndarray:
    """
    Optimizes placement of 21 non-overlapping circles in a rectangle of perimeter 4 
    to maximize the sum of their radii using a hybrid approach with strategic 
    initialization and local optimization.
    
    Returns:
        circles: np.array of shape (21,3), where the i-th row (x,y,r) stores 
                 the (x,y) coordinates of the i-th circle of radius r.
    """
    
    def repair_solution(circles):
        """Apply final repair to ensure validity: no overlaps, fits in box, non-negative radii"""
        # Clip all radii to be non-negative
        circles[:, 2] = np.maximum(0, circles[:, 2])
        
        # Simple overlap resolution with a single pass
        for i in range(21):
            for j in range(i+1, 21):
                x1, y1, r1 = circles[i]
                x2, y2, r2 = circles[j]
                dist = np.hypot(x2 - x1, y2 - y1)
                
                # If circles overlap
                if dist < r1 + r2 - 1e-10:
                    # Scale radii to prevent overlap with safety margin
                    scale_factor = (dist - 1e-10) / (r1 + r2)
                    if scale_factor > 0:
                        safe_scale = scale_factor * 0.999999
                        circles[i, 2] *= safe_scale
                        circles[j, 2] *= safe_scale
        
        # Ensure bounding box constraint (width + height <= 2)
        x_min = np.min(circles[:, 0] - circles[:, 2])
        x_max = np.max(circles[:, 0] + circles[:, 2])
        y_min = np.min(circles[:, 1] - circles[:, 2])
        y_max = np.max(circles[:, 1] + circles[:, 2])
        
        w = x_max - x_min
        h = y_max - y_min
        
        # If container is too large, scale everything down
        if w + h > 2.0 + 1e-6:
            scale = 2.0 / (w + h) * 0.999999
            center_x = (x_min + x_max) / 2
            center_y = (y_min + y_max) / 2
            circles[:, 0] = center_x + (circles[:, 0] - center_x) * scale
            circles[:, 1] = center_y + (circles[:, 1] - center_y) * scale
            circles[:, 2] *= scale
        
        # Final clip of negative radii
        circles[:, 2] = np.maximum(0, circles[:, 2])
        
        return circles
    
    def optimize_from_config(initial_circles):
        """Run optimization from initial configuration with better parameter handling"""
        # Flatten initial circles
        initial_flat = initial_circles.flatten()
        
        def objective(params):
            # We want to maximize sum of radii, so minimize negative sum
            radii = params[2::3]
            return -np.sum(radii)
        
        def constraint_perimeter(params):
            # Calculate bounding box dimensions
            x_coords = params[::3]
            y_coords = params[1::3]
            radii = params[2::3]
            
            x_min = np.min(x_coords - radii)
            x_max = np.max(x_coords + radii)
            y_min = np.min(y_coords - radii)
            y_max = np.max(y_coords + radii)
            
            width = x_max - x_min
            height = y_max - y_min
            
            # Constraint: width + height <= 2 (perimeter <= 4)
            return 2.0 - (width + height)
        
        def constraint_overlap(i, j):
            """Return constraint function for pair i,j"""
            def constraint(params):
                x_coords = params[::3]
                y_coords = params[1::3]
                radii = params[2::3]
                
                x1, y1 = x_coords[i], y_coords[i]
                x2, y2 = x_coords[j], y_coords[j]
                r1, r2 = radii[i], radii[j]
                
                dist = np.hypot(x2 - x1, y2 - y1)
                # Distance between centers - sum of radii (should be >= 0 for no overlap)
                return dist - (r1 + r2)
            return constraint
        
        # Create overlap constraints
        constraints = []
        constraints.append({'type': 'ineq', 'fun': constraint_perimeter})
        
        # Add overlap constraints for all pairs
        for i in range(21):
            for j in range(i+1, 21):
                constraints.append({'type': 'ineq', 'fun': constraint_overlap(i, j)})
        
        # Bounds: x,y in [0.05, 1.95], r in [0.01, 0.4] 
        bounds = []
        for i in range(21):
            bounds.extend([(0.05, 1.95), (0.05, 1.95), (0.01, 0.4)])
        
        try:
            # Optimize using SLSQP with fewer iterations to reduce run time
            result = minimize(
                objective, 
                initial_flat, 
                method='SLSQP', 
                bounds=bounds, 
                constraints=constraints,
                options={'maxiter': 300, 'ftol': 1e-5, 'gtol': 1e-5}
            )
            
            if result.success:
                optimized = result.x.reshape(-1, 3)
                return repair_solution(optimized)
        except Exception:
            pass
            
        return repair_solution(initial_circles.copy())
    
    # Better hexagonal grid for initial configuration
    def create_hexagonal_grid():
        """Create optimized hexagonal packing with varied radii"""
        circles = np.zeros((21, 3))
        
        # More sophisticated layout with different radii for better space utilization
        # Rows arranged in hexagonal pattern with varied radii
        row_positions = [0.25, 0.65, 1.05]  # y positions for 3 rows
        col_positions = [0.25, 0.65, 1.05, 1.45, 1.85]  # x positions for 5 columns
        
        # Vary radii for better space utilization (larger in center, smaller at edges)
        radii = [0.14, 0.13, 0.12, 0.13, 0.14, 0.13, 0.12,
                 0.13, 0.12, 0.11, 0.12, 0.13, 0.12, 0.11,
                 0.12, 0.11, 0.10, 0.11, 0.12, 0.11, 0.10]
        
        idx = 0
        for i, y_pos in enumerate(row_positions):
            for j, x_pos in enumerate(col_positions):
                # Add offset for hexagonal pattern
                if i % 2 == 1:
                    x_pos += 0.2
                if idx < 21:
                    circles[idx] = [x_pos, y_pos, radii[idx]]
                    idx += 1
                else:
                    break
            if idx >= 21:
                break
                
        return circles
    
    # Create initial configuration
    circles = create_hexagonal_grid()
    
    # Run optimization to improve the initial configuration
    circles = optimize_from_config(circles)
    
    return circles


# EVOLVE-BLOCK-END

if __name__ == "__main__":
    circles = circle_packing21()
    print(f"Radii sum: {np.sum(circles[:,-1])}")
