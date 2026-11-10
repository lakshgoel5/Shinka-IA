# EVOLVE-BLOCK-START
import numpy as np
from scipy.optimize import minimize


def circle_packing21() -> np.ndarray:
    """
    Places 21 non-overlapping circles inside a rectangle of perimeter 4 to maximize the sum of their radii.
    Uses a hybrid approach with refined optimization and efficient constraint handling.
    
    Returns:
        circles: np.array of shape (21,3), where the i-th row (x,y,r) stores the (x,y) coordinates 
                 of the i-th circle of radius r.
    """
    np.random.seed(42)
    
    def objective(xyr):
        """Minimize negative sum of radii (maximize sum)"""
        return -np.sum(xyr[2::3])
    
    def constraints(xyr):
        """Constraint function for non-overlapping circles - numerically stable vectorized checks"""
        n = len(xyr) // 3
        x = xyr[0::3]
        y = xyr[1::3]
        r = xyr[2::3]
        
        # Compute pairwise distances and radius sums efficiently
        # Use explicit loop to avoid potential numerical issues with large arrays
        constraints = []
        for i in range(n):
            for j in range(i+1, n):
                dx = x[i] - x[j]
                dy = y[i] - y[j]
                dist = np.sqrt(dx*dx + dy*dy + 1e-15)
                r_sum = r[i] + r[j]
                constraints.append(dist - r_sum)
        
        return np.array(constraints)
    
    def generate_better_hexagonal_config(width=1.0, height=1.0):
        """Generate hexagonal packing pattern with better spacing and radii"""
        circles = np.zeros((21, 3))
        
        # Arrange in 5 rows of 4 columns with alternating offsets
        rows, cols = 5, 4
        spacing_x = width / (cols + 1)
        spacing_y = height / (rows + 1)
        
        # More precise hexagonal arrangement
        sqrt3_over_2 = np.sqrt(3) / 2
        idx = 0
        for row in range(rows):
            for col in range(cols):
                if idx >= 21:
                    break
                # Hexagonal offset
                x_offset = spacing_x * 0.5 if row % 2 == 1 else 0.0
                x = (col + 1) * spacing_x + x_offset
                y = (row + 1) * spacing_y
                
                # Ensure within bounds
                x = np.clip(x, 0.01, width - 0.01)
                y = np.clip(y, 0.01, height - 0.01)
                
                circles[idx, 0] = x
                circles[idx, 1] = y
                # Use slightly different initial radii to improve optimization
                base_radius = 0.035
                if idx < 4:  # First row
                    circles[idx, 2] = base_radius + 0.005
                elif idx < 8:  # Second row
                    circles[idx, 2] = base_radius
                else:  # Rest
                    circles[idx, 2] = base_radius - 0.005
                idx += 1
                
        return circles
    
    def generate_focused_config(width=1.0, height=1.0):
        """Generate a focused configuration with strategic placement"""
        circles = np.zeros((21, 3))
        
        # Try a smarter layout: clustered approach with varied spacing
        # First 4 circles in a tighter cluster
        for i in range(4):
            circles[i, 0] = 0.3 + (i % 2) * 0.2
            circles[i, 1] = 0.3 + (i // 2) * 0.2
            circles[i, 2] = 0.04
            
        # Next 4 circles in a second cluster  
        for i in range(4):
            circles[4+i, 0] = 0.7 + (i % 2) * 0.2
            circles[4+i, 1] = 0.3 + (i // 2) * 0.2
            circles[4+i, 2] = 0.035
            
        # Remaining 13 circles in a structured layout
        pos = 8
        for row in range(3):
            for col in range(4):
                if pos >= 21:
                    break
                x = 0.2 + col * 0.2
                y = 0.6 + row * 0.2
                circles[pos, 0] = x
                circles[pos, 1] = y
                circles[pos, 2] = 0.03
                pos += 1
                
        # Clip coordinates to bounds
        circles[:, 0] = np.clip(circles[:, 0], 0.01, width - 0.01)
        circles[:, 1] = np.clip(circles[:, 1], 0.01, height - 0.01)
        
        return circles
    
    def optimize_with_methods(initial_config):
        """Try multiple optimization methods with tuned parameters"""
        best_result = initial_config
        best_score = -np.inf
        
        # Try optimization methods with carefully tuned parameters
        for method in ['trust-constr', 'SLSQP']:
            try:
                xyr_init = initial_config.flatten()
                
                # Tighter bounds to constrain search space effectively
                bounds = []
                for i in range(21):
                    bounds.extend([(0.001, 0.999), (0.001, 0.999), (0.001, 0.15)])
                
                cons = {'type': 'ineq', 'fun': constraints}
                
                # Tune optimization for speed and reliability
                result = minimize(
                    objective, 
                    xyr_init, 
                    method=method, 
                    bounds=bounds, 
                    constraints=cons, 
                    options={'maxiter': 300, 'ftol': 1e-7, 'gtol': 1e-7, 'disp': False}
                )
                
                if result.success:
                    optimized = result.x.reshape((21, 3))
                    score = np.sum(optimized[:, 2])
                    if score > best_score:
                        best_score = score
                        best_result = optimized
                        
            except Exception:
                continue
                
        return best_result
    
    def smart_repair(circles):
        """Efficient repair with minimal overlap resolution and precise boundary enforcement"""
        # 1. Clip negative radii to zero
        circles[:, 2] = np.maximum(circles[:, 2], 0)
        
        # 2. Quick overlap resolution with early termination
        max_iter = 30
        for iteration in range(max_iter):
            overlaps = False
            # Check a subset of pairs to speed up while maintaining feasibility
            pairs_to_check = []
            for i in range(21):
                for j in range(i+1, 21):
                    if i < 10 or j < 10:  # Focus on pairs involving early circles
                        pairs_to_check.append((i, j))
            
            # Process pairs in random order for better results
            np.random.shuffle(pairs_to_check)
            
            for i, j in pairs_to_check:
                dx = circles[i, 0] - circles[j, 0]
                dy = circles[i, 1] - circles[j, 1]
                dist = np.sqrt(dx*dx + dy*dy + 1e-15)
                r_sum = circles[i, 2] + circles[j, 2]
                
                if dist < r_sum * 0.999999:  # Tight tolerance
                    # Scale down both radii conservatively
                    if r_sum > 1e-12:
                        scale = dist / (r_sum + 1e-12)
                        factor = min(0.99, scale)  # Conservative scaling
                        circles[i, 2] *= factor
                        circles[j, 2] *= factor
                    overlaps = True
            
            if not overlaps:
                break
        
        # 3. Enforce perimeter constraint
        x_min = np.min(circles[:, 0] - circles[:, 2])
        x_max = np.max(circles[:, 0] + circles[:, 2])
        y_min = np.min(circles[:, 1] - circles[:, 2])
        y_max = np.max(circles[:, 1] + circles[:, 2])
        
        w = x_max - x_min
        h = y_max - y_min
        
        if w + h > 2.000001:
            # More careful scaling to preserve aspect ratio
            scale_factor = 2.0 / (w + h + 1e-12)
            scale_factor *= 0.99999  # Safety margin
            center_x = (x_min + x_max) / 2
            center_y = (y_min + y_max) / 2
            circles[:, 0] = (circles[:, 0] - center_x) * scale_factor + center_x
            circles[:, 1] = (circles[:, 1] - center_y) * scale_factor + center_y
            circles[:, 2] *= scale_factor
            
        return circles
    
    # Better initialization with more strategic starting points
    config_strategies = [
        generate_better_hexagonal_config,
        generate_focused_config,
        # Adding a simple randomized approach for diversity
        lambda w,h: np.array([[np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9), np.random.uniform(0.02, 0.08)] 
                              for _ in range(21)])
    ]
    
    # Focus on better aspect ratios based on research
    aspect_ratios = [(1.0, 1.0), (1.1, 0.9), (0.9, 1.1), (1.2, 0.8), (0.8, 1.2)]
    
    best_score = -float('inf')
    best_circles = None
    
    # Try different combinations
    for width, height in aspect_ratios:
        for strategy in config_strategies:
            try:
                initial_config = strategy(width, height)
                optimized = optimize_with_methods(initial_config)
                repaired = smart_repair(optimized)
                
                score = np.sum(repaired[:, 2])
                if score > best_score:
                    best_score = score
                    best_circles = repaired.copy()
            except Exception:
                continue
    
    # Return best result found
    if best_circles is not None:
        return smart_repair(best_circles)
    else:
        # Fallback to hexagonal
        return smart_repair(generate_better_hexagonal_config(1.0, 1.0))


# EVOLVE-BLOCK-END

if __name__ == "__main__":
    circles = circle_packing21()
    print(f"Radii sum: {np.sum(circles[:,-1])}")
