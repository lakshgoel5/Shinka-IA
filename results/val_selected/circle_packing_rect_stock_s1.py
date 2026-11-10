# EVOLVE-BLOCK-START
import numpy as np
from scipy.optimize import minimize


def circle_packing21() -> np.ndarray:
    """
    Places 21 non-overlapping circles inside a rectangle of perimeter 4 to maximize sum of radii.
    Uses multiple initialization strategies, multiple optimizers, and aggressive repair for better results.
    
    Returns:
        circles: np.array of shape (21,3), where each row is (x,y,r) for circle center and radius.
    """
    np.random.seed(42)
    
    def generate_hexagonal_tight():
        """Generate tight hexagonal packing optimized for maximum density with tuned parameters"""
        circles = []
        rows, cols = 5, 5
        spacing_x = 0.135
        spacing_y = 0.135 * np.sqrt(3) / 2
        offset_x = 0.05
        offset_y = 0.05
        
        for i in range(rows):
            for j in range(cols):
                if len(circles) >= 21:
                    break
                x = offset_x + j * spacing_x
                if i % 2 == 1:
                    x += spacing_x / 2
                y = offset_y + i * spacing_y
                r = 0.037
                circles.append([x, y, r])
        return np.array(circles[:21])

    def generate_lattice_dense():
        """Generate dense lattice arrangement with optimized spacing and radius"""
        circles = []
        rows, cols = 5, 5
        spacing = 0.17
        offset_x = 0.05
        offset_y = 0.05
        
        for i in range(rows):
            for j in range(cols):
                if len(circles) >= 21:
                    break
                x = offset_x + j * spacing
                y = offset_y + i * spacing
                r = 0.035
                circles.append([x, y, r])
        return np.array(circles[:21])

    def generate_concentric_cluster():
        """Generate concentric arrangement with optimal radial distribution"""
        circles = []
        center_x, center_y = 0.5, 0.5
        
        # Central circle
        circles.append([center_x, center_y, 0.049])
        
        # Two rings of varying densities
        ring_configs = [
            (0.032, 8),   # Outer ring: 8 circles 
            (0.025, 12)   # Inner ring: 12 circles
        ]
        
        for radius, count in ring_configs:
            if len(circles) >= 21:
                break
            angle_step = 2 * np.pi / count
            for i in range(count):
                if len(circles) >= 21:
                    break
                angle = i * angle_step
                x = center_x + radius * np.cos(angle)
                y = center_y + radius * np.sin(angle)
                circles.append([x, y, 0.019])
                
        # Fill remaining with small circles
        while len(circles) < 21:
            circles.append([center_x, center_y, 0.013])
            
        return np.array(circles[:21])

    def generate_alternating_pattern():
        """Generate alternating horizontal and vertical alignment pattern"""
        circles = []
        # Create a pattern with alternating offsets to reduce packing inefficiency
        for i in range(5):
            for j in range(5):
                if len(circles) >= 21:
                    break
                x = 0.1 + j * 0.18
                y = 0.1 + i * 0.18
                # Alternate between larger and smaller radii
                r = 0.036 if (i+j) % 2 == 0 else 0.032
                circles.append([x, y, r])
        return np.array(circles[:21])

    def generate_random_feasible():
        """Generate high-quality random configuration with overlap detection"""
        circles = []
        max_attempts = 2000
        
        # Start with a central cluster
        circles.extend([[0.45, 0.45, 0.045], [0.55, 0.55, 0.045]])
        
        # Add more circles carefully
        attempts = 0
        while len(circles) < 21 and attempts < max_attempts:
            x = np.random.uniform(0.05, 0.95)
            y = np.random.uniform(0.05, 0.95)
            r = np.random.uniform(0.018, 0.062)
            
            # Check overlap with existing circles
            valid = True
            for cx, cy, cr in circles:
                dist = np.hypot(x - cx, y - cy)
                if dist < r + cr:
                    valid = False
                    break
                    
            if valid:
                circles.append([x, y, r])
            attempts += 1
            
        # Fill remaining slots
        while len(circles) < 21:
            circles.append([0.5, 0.5, 0.012])
            
        return np.array(circles)

    def objective(params):
        """Minimize negative sum of radii (equivalent to maximizing sum)"""
        circles = params.reshape(-1, 3)
        return -np.sum(circles[:, 2])

    def overlap_constraint(i, j):
        """Constraint ensuring no overlap between circles i and j"""
        def c(params):
            circles = params.reshape(-1, 3)
            x1, y1, r1 = circles[i]
            x2, y2, r2 = circles[j]
            dist = np.hypot(x1 - x2, y1 - y2)
            return dist - (r1 + r2)  # Positive if no overlap
        return c

    def repair_circles(circles):
        """Aggressive repair ensuring strict feasibility with minimal numerical error"""
        # Make a copy to avoid modifying original
        circles = circles.copy()
        
        # Step 1: Clip radii to non-negative values
        circles[:, 2] = np.maximum(circles[:, 2], 0)
        
        # Step 2: Multi-pass aggressive overlap resolution
        max_iter = 150
        for iteration in range(max_iter):
            changed = False
            # Check pairs more efficiently
            for i in range(len(circles)):
                for j in range(i+1, len(circles)):
                    x1, y1, r1 = circles[i]
                    x2, y2, r2 = circles[j]
                    dist = np.hypot(x1 - x2, y1 - y2)
                    
                    # If overlapping, resolve aggressively
                    if dist < r1 + r2 and dist > 1e-12:
                        # Very aggressive scaling to ensure strict feasibility
                        scale = dist / (r1 + r2) * 0.9999999999
                        circles[i, 2] *= scale
                        circles[j, 2] *= scale
                        changed = True
                        
            if not changed:
                break
        
        # Step 3: Enforce perimeter constraint with aggressive scaling
        min_x = np.min(circles[:, 0] - circles[:, 2])
        max_x = np.max(circles[:, 0] + circles[:, 2])
        min_y = np.min(circles[:, 1] - circles[:, 2])
        max_y = np.max(circles[:, 1] + circles[:, 2])
        
        w = max_x - min_x
        h = max_y - min_y
        
        # If too large, shrink everything aggressively
        if w + h > 2:
            scale = 2.0 / (w + h) * 0.9999999999
            circles[:, 0] *= scale
            circles[:, 1] *= scale
            circles[:, 2] *= scale
            
        return circles

    # Multiple initialization strategies
    initial_configs = [
        generate_hexagonal_tight(),
        generate_lattice_dense(),
        generate_concentric_cluster(),
        generate_alternating_pattern(),
        generate_random_feasible()
    ]
    
    # Add variants of good configurations
    for _ in range(3):
        initial_configs.append(generate_random_feasible())
    
    best_circles = None
    best_sum = -1
    
    # Try multiple optimization methods for diversity
    optimizers = ['trust-constr', 'SLSQP']
    
    # Run optimization with multiple strategies
    for init_circles in initial_configs:
        for method in optimizers:
            try:
                # Set up constraints
                cons = []
                for i in range(21):
                    for j in range(i+1, 21):
                        cons.append({'type': 'ineq', 'fun': overlap_constraint(i, j)})
                        
                # Set bounds for optimization
                bounds = [(None, None)] * 63
                for i in range(21):
                    bounds[3*i] = (0.01, 0.99)      # x coordinate
                    bounds[3*i+1] = (0.01, 0.99)    # y coordinate
                    bounds[3*i+2] = (0.001, 0.15)   # radius
                
                # Run optimization with reasonable settings
                result = minimize(
                    objective, 
                    init_circles.flatten(), 
                    method=method,
                    bounds=bounds, 
                    constraints=cons,
                    options={'maxiter': 200, 'ftol': 1e-12, 'gtol': 1e-12, 'verbose': 0}
                )
                
                if result.success:
                    optimized_circles = result.x.reshape(-1, 3)
                    repaired = repair_circles(optimized_circles)
                    sum_radii = np.sum(repaired[:, 2])
                    if sum_radii > best_sum:
                        best_sum = sum_radii
                        best_circles = repaired.copy()
                        
            except Exception:
                continue

    # Fallback if nothing worked
    if best_circles is None:
        # Use the best heuristic we have
        best_circles = generate_lattice_dense()
        best_circles = repair_circles(best_circles)

    return best_circles


# EVOLVE-BLOCK-END

if __name__ == "__main__":
    circles = circle_packing21()
    print(f"Radii sum: {np.sum(circles[:,-1])}")
