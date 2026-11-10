# EVOLVE-BLOCK-START
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist


def circle_packing21() -> np.ndarray:
    """
    Global optimization approach using constrained nonlinear programming.
    Formulates the problem as maximizing the sum of radii subject to:
    1. Non-overlapping constraints  
    2. Container boundary constraints
    3. Radius non-negativity
    4. Width + height <= 2 constraint
    
    Uses scipy.optimize.minimize with SLSQP method to solve the constrained optimization problem,
    with multiple restarts to escape local optima and find better solutions.
    This approach leverages the success of the previous high-scoring attempt but refines
    the implementation for better performance and reliability.
    
    Returns:
        circles: np.array of shape (21,3), where the i-th row (x,y,r) stores 
        the (x,y) coordinates of the i-th circle of radius r.
    """
    np.random.seed(42)
    
    n = 21
    container_width = 2.0
    container_height = 2.0
    
    # Objective function to maximize (negative because minimize minimizes)
    def objective(vars):
        radii = vars[2::3]  # Every third element starting from index 2
        return -np.sum(radii)
    
    # Constraint functions for scipy.optimize
    def get_constraints(vars, n):
        """Get all constraints for scipy optimizer"""
        # Generate positions and radii from vars
        positions = vars[0::3].reshape(-1, 1), vars[1::3].reshape(-1, 1)
        radii = vars[2::3]
        
        # Non-overlap constraints (distance >= sum of radii)
        pos_array = np.column_stack([positions[0].flatten(), positions[1].flatten()])
        distance_matrix = cdist(pos_array, pos_array)
        
        # Create sum of radii matrix
        radii_reshaped = radii.reshape(-1, 1)
        sum_radii_matrix = radii_reshaped + radii_reshaped.T
        
        # Create constraint matrix: distance - (r_i + r_j) >= 0 for non-overlap
        # We want to return negative values for violations (positive if valid)
        # This creates a constraint that distance >= r_i + r_j (non-overlap)
        non_overlap_constraints = sum_radii_matrix - distance_matrix
        
        # Set diagonal to infinity to avoid self-overlap comparisons
        np.fill_diagonal(non_overlap_constraints, np.inf)
        
        # Boundary constraints: x-r >= 0, y-r >= 0, width <= 2, height <= 2
        left_boundary = vars[0::3] - vars[2::3]  # x - r >= 0
        right_boundary = container_width - vars[0::3] - vars[2::3]  # container_width - x - r >= 0
        bottom_boundary = vars[1::3] - vars[2::3]  # y - r >= 0
        top_boundary = container_height - vars[1::3] - vars[2::3]  # container_height - y - r >= 0
        
        # Container size constraint: width + height <= 2  
        # We compute these as the difference between max and min positions including radii
        x_positions = vars[0::3]
        y_positions = vars[1::3]
        radii_vals = vars[2::3]
        
        # These are used in our constraint function as they need to be >= 0
        min_x = np.min(x_positions - radii_vals)
        max_x = np.max(x_positions + radii_vals)
        min_y = np.min(y_positions - radii_vals)
        max_y = np.max(y_positions + radii_vals)
        
        box_constraint = 2.0 - ((max_x - min_x) + (max_y - min_y))
        
        return {
            'non_overlap': non_overlap_constraints.flatten(),
            'boundary': np.concatenate([left_boundary, right_boundary, bottom_boundary, top_boundary]),
            'box_constraint': np.array([box_constraint])
        }
    
    best_circles = None
    best_sum_radius = 0
    
    # Multiple restarts with different initializations
    for restart in range(5):
        # Generate initial guess with hexagonal-like arrangement
        vars_init = np.zeros(3 * n)
        
        # More carefully spaced hexagonal arrangement
        rows, cols = 5, 4
        spacing_x = container_width / (cols + 1)
        spacing_y = container_height / (rows + 1)
        
        for i in range(n):
            row = i // cols
            col = i % cols
            x_offset = (row % 2) * spacing_x * 0.5  # Offset every other row
            x = (col + 1) * spacing_x + x_offset + np.random.normal(0, 0.01)
            y = (row + 1) * spacing_y + np.random.normal(0, 0.01)
            # Radius based on distance to edges and reasonable size
            r = 0.06 + np.random.rand() * 0.05
            
            # Ensure within bounds initially
            x = np.clip(x, r, container_width - r)
            y = np.clip(y, r, container_height - r)
            
            vars_init[3*i] = x
            vars_init[3*i+1] = y
            vars_init[3*i+2] = r
        
        try:
            # Set up constraints properly for scipy
            cons = []
            
            # Non-overlap constraints - one per pair of circles
            overlap_cons = []
            for i in range(n):
                for j in range(i+1, n):
                    def overlap_constraint(vars, i=i, j=j):
                        x_i, y_i, r_i = vars[3*i], vars[3*i+1], vars[3*i+2]
                        x_j, y_j, r_j = vars[3*j], vars[3*j+1], vars[3*j+2]
                        distance = np.sqrt((x_i - x_j)**2 + (y_i - y_j)**2)
                        return distance - (r_i + r_j)
                    overlap_cons.append({'type': 'ineq', 'fun': overlap_constraint})
            
            # Boundary constraints (all should be >= 0)
            boundary_cons = []
            for i in range(n):
                # Left boundary: x - r >= 0
                def left_bound(vars, i=i):
                    x, r = vars[3*i], vars[3*i+2]
                    return x - r
                # Right boundary: container_width - x - r >= 0
                def right_bound(vars, i=i):
                    x, r = vars[3*i], vars[3*i+2]
                    return container_width - x - r
                # Bottom boundary: y - r >= 0
                def bottom_bound(vars, i=i):
                    y, r = vars[3*i+1], vars[3*i+2]
                    return y - r
                # Top boundary: container_height - y - r >= 0
                def top_bound(vars, i=i):
                    y, r = vars[3*i+1], vars[3*i+2]
                    return container_height - y - r
                boundary_cons.extend([
                    {'type': 'ineq', 'fun': left_bound},
                    {'type': 'ineq', 'fun': right_bound},
                    {'type': 'ineq', 'fun': bottom_bound},
                    {'type': 'ineq', 'fun': top_bound}
                ])
            
            # Container size constraint: width + height <= 2
            def box_constraint(vars):
                positions_x = vars[0::3]
                positions_y = vars[1::3]
                radii = vars[2::3]
                min_x = np.min(positions_x - radii)
                max_x = np.max(positions_x + radii)
                min_y = np.min(positions_y - radii)
                max_y = np.max(positions_y + radii)
                width = max_x - min_x
                height = max_y - min_y
                return 2.0 - (width + height)
            
            cons = overlap_cons + boundary_cons + [{'type': 'ineq', 'fun': box_constraint}]
            
            # Variable bounds - reasonable bounds to help solver
            bounds = []
            for i in range(n):
                bounds.extend([
                    (1e-6, container_width - 1e-6),      # x bounds
                    (1e-6, container_height - 1e-6),    # y bounds  
                    (1e-6, container_width)             # r bounds
                ])
            
            # Solve optimization problem
            result = minimize(
                objective, 
                vars_init, 
                method='SLSQP',
                bounds=bounds,
                constraints=cons,
                options={'maxiter': 500, 'ftol': 1e-6, 'gtol': 1e-6}
            )
            
            if result.success:
                # Extract solution
                circles = result.x.reshape(-1, 3)
                
                # Repair the solution to ensure feasibility
                circles = repair_solution(circles, container_width, container_height)
                
                # Check if this is better
                sum_radius = np.sum(circles[:, 2])
                if sum_radius > best_sum_radius:
                    best_sum_radius = sum_radius
                    best_circles = circles.copy()
                    
        except Exception:
            continue
    
    # Fallback to hexagonal arrangement if no good solution found
    if best_circles is None:
        circles = np.zeros((n, 3))
        rows, cols = 5, 4
        spacing_x = container_width / (cols + 1)
        spacing_y = container_height / (rows + 1)
        
        for i in range(n):
            row = i // cols
            col = i % cols
            x_offset = (row % 2) * spacing_x * 0.5
            x = (col + 1) * spacing_x + x_offset + np.random.normal(0, 0.01)
            y = (row + 1) * spacing_y + np.random.normal(0, 0.01)
            r = 0.06 + np.random.rand() * 0.05
            
            # Ensure within bounds
            x = np.clip(x, r, container_width - r)
            y = np.clip(y, r, container_height - r)
            
            circles[i] = [x, y, r]
        
        # Repair final result
        best_circles = repair_solution(circles, container_width, container_height)
    
    return best_circles


def repair_solution(circles, container_width, container_height):
    """Repair a solution to ensure all constraints are met."""
    n = len(circles)
    
    # Clip radii to be non-negative
    circles[:, 2] = np.maximum(circles[:, 2], 0)
    
    # Simple iterative repair to fix overlaps
    max_iters = 10
    for iter_num in range(max_iters):
        # Compute all pair distances
        positions = circles[:, :2]
        radii = circles[:, 2]
        
        if n > 1:
            distance_matrix = cdist(positions, positions)
            radii_i = radii.reshape(-1, 1)
            radii_j = radii.reshape(1, -1)
            sum_radii_matrix = radii_i + radii_j
            
            # Find minimum overlap ratio
            overlap_mask = distance_matrix < sum_radii_matrix
            np.fill_diagonal(overlap_mask, False)
            
            if np.any(overlap_mask):
                # Find worst case overlap and scale appropriately
                overlap_distances = distance_matrix[overlap_mask]
                sum_radii_values = sum_radii_matrix[overlap_mask]
                
                if len(overlap_distances) > 0:
                    ratios = overlap_distances / sum_radii_values
                    min_ratio = np.min(ratios)
                    if min_ratio < 1.0:
                        # Reduce all radii to fix overlaps
                        scale = min_ratio * (1 - 1e-9)
                        circles[:, 2] *= scale
            else:
                break
        else:
            break
    
    # Adjust overall size to meet box constraint
    if n > 0 and np.any(circles[:, 2] > 0):
        min_x = np.min(circles[:, 0] - circles[:, 2])
        max_x = np.max(circles[:, 0] + circles[:, 2])
        min_y = np.min(circles[:, 1] - circles[:, 2])
        max_y = np.max(circles[:, 1] + circles[:, 2])
        
        width = max_x - min_x
        height = max_y - min_y
        total_size = width + height
        
        if total_size > 2:
            scale_factor = 2.0 / total_size * (1 - 1e-9)
            circles[:, 0] *= scale_factor
            circles[:, 1] *= scale_factor
            circles[:, 2] *= scale_factor
    
    # Ensure boundary constraints
    for i in range(n):
        x, y, r = circles[i]
        x = np.clip(x, r, container_width - r)
        y = np.clip(y, r, container_height - r)
        circles[i] = [x, y, r]
        
    return circles


# EVOLVE-BLOCK-END

if __name__ == "__main__":
    circles = circle_packing21()
    print(f"Radii sum: {np.sum(circles[:,-1])}")
