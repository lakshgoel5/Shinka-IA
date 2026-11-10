# EVOLVE-BLOCK-START
import numpy as np
from scipy.optimize import minimize
import random

def circle_packing21() -> np.ndarray:
    """
    Optimizes packing of 21 non-overlapping circles in a rectangle of perimeter 4 
    to maximize the sum of radii using a streamlined approach with focused optimization.
    Returns a numpy array of shape (21, 3) with (x, y, r) for each circle.
    """
    
    def create_hexagonal_pattern():
        """Create an optimized hexagonal packing pattern with better initial spacing."""
        config = np.zeros((21, 3))
        base_radius = 0.18  # Slightly larger base radius
        row_spacing = np.sqrt(3) * base_radius
        col_spacing = 2 * base_radius
        
        # Create 3 rows of 7 circles each in hexagonal pattern
        row_positions = [-row_spacing, 0, row_spacing] 
        
        for row_idx, row_pos in enumerate(row_positions):
            offset = 0 if row_idx % 2 == 0 else base_radius
            for col_idx in range(7):
                circle_idx = row_idx * 7 + col_idx
                if circle_idx >= 21:
                    break
                    
                x = offset + col_idx * col_spacing - 3 * base_radius
                y = row_pos
                
                # Small random perturbations for escape from local minima
                x += 0.003 * (random.random() - 0.5)
                y += 0.003 * (random.random() - 0.5)
                
                # More sophisticated radii distribution
                distance_from_center = abs(col_idx - 3)
                # Start with larger radii in center, gradually taper off
                r = base_radius * max(0.75, 1.0 - 0.15 * distance_from_center)
                config[circle_idx] = [x, y, r]
                
        return config
    
    def create_radial_pattern():
        """Create optimized radial cluster with better distribution."""
        config = np.zeros((21, 3))
        # Slightly larger initial radii for better density
        radii = [0.23, 0.22, 0.21, 0.20, 0.19, 0.18, 0.17, 0.16, 0.15, 0.14, 
                 0.13, 0.12, 0.11, 0.10, 0.09, 0.08, 0.07, 0.06, 0.05, 0.04, 0.03]
        
        # Radial distribution - inner cluster first
        for i in range(14):
            angle = 2 * np.pi * i / 14
            # Better spacing with exponential function for tighter clustering
            distance = 0.08 + 0.18 * (1 - np.exp(-i * 0.25))
            x = distance * np.cos(angle) + 0.003 * (random.random() - 0.5)
            y = distance * np.sin(angle) + 0.003 * (random.random() - 0.5)
            config[i] = [x, y, radii[i]]
        
        # Outer ring with better spacing
        for i in range(7):
            angle = 2 * np.pi * i / 7
            distance = 0.25 + 0.07 * random.random()
            x = distance * np.cos(angle) + 0.003 * (random.random() - 0.5)
            y = distance * np.sin(angle) + 0.003 * (random.random() - 0.5)
            config[i + 14] = [x, y, radii[i + 14]]
            
        return config
    
    def create_grid_pattern():
        """Create an optimized rectangular grid pattern."""
        config = np.zeros((21, 3))
        base_radius = 0.17  # Slightly increased for better utilization
        row_spacing = 2.0 * base_radius
        col_spacing = 2.0 * base_radius
        
        for i in range(21):
            row = i // 7
            col = i % 7
            
            # Offset every other row for better packing
            x_offset = (row % 2) * (col_spacing / 2)
            x = (col - 3) * col_spacing + x_offset + 0.003 * (random.random() - 0.5)
            y = (row - 1) * row_spacing + 0.003 * (random.random() - 0.5)
            
            # Better radius adjustment with more variation
            distance_from_center = np.sqrt((x)**2 + (y)**2)
            # Slight variation to avoid uniformity that causes poor packing
            r = base_radius * (0.85 + 0.15 * np.exp(-distance_from_center * 0.4))
            config[i] = [x, y, r]
            
        return config
    
    def get_initial_configurations():
        """Generate high-quality starting configurations."""
        configs = []
        configs.append(create_hexagonal_pattern())
        configs.append(create_radial_pattern())
        configs.append(create_grid_pattern())
        
        # Add one variant with randomized positions
        config = create_grid_pattern()
        for i in range(21):
            config[i, 0] += 0.005 * (random.random() - 0.5)
            config[i, 1] += 0.005 * (random.random() - 0.5)
        configs.append(config)
            
        return configs
    
    def constraint_violation_penalty(params):
        """Compute penalty for constraint violations with efficient vectorization."""
        circles = params.reshape(-1, 3)
        penalty = 0.0
        
        # Vectorized overlap computation for efficiency
        x = circles[:, 0]
        y = circles[:, 1] 
        r = circles[:, 2]
        
        # Compute pairwise distances and radii sums efficiently
        dx = x[:, None] - x[None, :]
        dy = y[:, None] - y[None, :]
        distances = np.sqrt(dx**2 + dy**2)
        radii_sums = r[:, None] + r[None, :]
        
        # Create masks for detecting overlaps
        mask = np.triu(np.ones_like(distances), k=1).astype(bool)
        # Use stricter threshold for overlap detection
        overlap_mask = (distances < radii_sums - 1e-9) & mask
        
        if np.any(overlap_mask):
            overlap_distances = distances[overlap_mask]
            overlap_radii_sums = radii_sums[overlap_mask]
            # More aggressive penalty for severe violations
            overlap_violations = overlap_radii_sums - overlap_distances
            penalty += np.sum(overlap_violations ** 3) * 100000.0
            
        # Perimeter constraint penalty  
        left = np.min(x - r)
        right = np.max(x + r)
        bottom = np.min(y - r)
        top = np.max(y + r)
        width = right - left
        height = top - bottom
        
        if width + height > 2.0:
            perimeter_violation = width + height - 2.0
            penalty += perimeter_violation ** 4 * 100000.0
            
        return penalty
    
    def objective_function(params):
        """Objective function that maximizes sum of radii with constraint penalties."""
        circles = params.reshape(-1, 3)
        objective = -np.sum(circles[:, 2])  # Negative because we minimize
        penalty = constraint_violation_penalty(params)
        return objective + penalty
    
    def optimize_single(config):
        """More thorough optimization with better parameter tuning."""
        try:
            flat_params = config.flatten()
            
            # Bounds that allow for better exploration
            bounds = []
            for i in range(21):
                bounds.extend([
                    (-1.0, 1.0),      # Broader x-range for flexibility  
                    (-0.5, 0.5),      # Broader y-range
                    (1e-6, 0.3)       # Wider radius range
                ])
            
            # Try multiple optimization methods for robustness
            methods = ['trust-constr', 'SLSQP']
            best_result = None
            best_value = float('inf')
            
            # Use more iterations for better convergence
            maxiter = 800
            
            for method in methods:
                try:
                    result = minimize(
                        objective_function,
                        flat_params,
                        method=method,
                        bounds=bounds,
                        options={'maxiter': maxiter, 'ftol': 1e-12, 'gtol': 1e-12}
                    )
                    
                    if result.success:
                        current_value = objective_function(result.x)
                        if current_value < best_value:
                            best_value = current_value
                            best_result = result
                            
                except Exception:
                    continue
            
            if best_result is not None and best_result.success:
                return best_result.x.reshape(-1, 3)
            else:
                return config
                    
        except Exception:
            return config
    
    def repair_config(packing):
        """Aggressive repair mechanism with better overlap resolution."""
        # Ensure valid radii
        packing[:, 2] = np.maximum(1e-10, packing[:, 2])
        
        # Aggressive overlap repair with more iterations
        max_iterations = 20
        for iteration in range(max_iterations):
            x = packing[:, 0]
            y = packing[:, 1]
            r = packing[:, 2]
            
            dx = x[:, None] - x[None, :]
            dy = y[:, None] - y[None, :]
            distances = np.sqrt(dx**2 + dy**2)
            radii_sums = r[:, None] + r[None, :]
            
            mask = np.triu(np.ones_like(distances), k=1).astype(bool)
            # Use more strict threshold for overlap detection
            overlap_mask = (distances < radii_sums - 1e-9) & mask
            
            if not np.any(overlap_mask):
                break
                
            overlap_distances = distances[overlap_mask]
            overlap_radii_sums = radii_sums[overlap_mask]
            overlap_ratios = overlap_distances / overlap_radii_sums
            
            if len(overlap_ratios) > 0:
                min_ratio = np.min(overlap_ratios)
                if min_ratio < 1.0:
                    # Apply more aggressive scaling factor
                    scale_factor = min(0.999999, min_ratio * 0.999)
                    packing[:, 2] *= scale_factor
            else:
                break
        
        # Final perimeter correction with more precise scaling
        x = packing[:, 0]
        y = packing[:, 1]
        r = packing[:, 2]
        
        left = np.min(x - r)
        right = np.max(x + r)
        bottom = np.min(y - r)
        top = np.max(y + r)
        width = right - left
        height = top - bottom
        
        if width + height > 2.0:
            scale_factor = 2.0 / (width + height) * 0.999999
            packing[:, 0] *= scale_factor
            packing[:, 1] *= scale_factor
            packing[:, 2] *= scale_factor
            
        return packing
    
    # Set seeds for reproducibility
    random.seed(42)
    np.random.seed(42)
    
    # Generate initial configurations
    initial_configs = get_initial_configurations()
    
    best_result = None
    best_sum = -float('inf')
    
    # More thorough optimization of all configs
    for config in initial_configs:
        optimized = optimize_single(config)
        repaired = repair_config(optimized)
        current_sum = np.sum(repaired[:, 2])
        
        if current_sum > best_sum:
            best_sum = current_sum
            best_result = repaired.copy()
    
    # Additional fine-tuning of the best result
    if best_result is not None:
        # Do one final optimization on the best result
        final_optimized = optimize_single(best_result)
        final_repaired = repair_config(final_optimized)
        return final_repaired
    
    # Final repair on whatever we have
    final_result = repair_config(best_result)
    
    return final_result


# EVOLVE-BLOCK-END

if __name__ == "__main__":
    circles = circle_packing21()
    print(f"Radii sum: {np.sum(circles[:,-1])}")
