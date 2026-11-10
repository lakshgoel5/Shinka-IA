# EVOLVE-BLOCK-START
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import pdist, squareform


def circle_packing21() -> np.ndarray:
    """
    Places 21 non-overlapping circles inside a rectangle of perimeter 4 to maximize sum of radii.
    Uses advanced initialization strategies, hybrid optimization with multiple restarts,
    and aggressive repair mechanisms to achieve high-scoring solutions.
    
    Returns:
        circles: np.array of shape (21,3), where the i-th row (x,y,r) stores the (x,y) coordinates 
        of the i-th circle of radius r.
    """
    np.random.seed(42)  # For reproducibility
    
    def generate_hexagonal_layout(n_circles=21, aspect_ratio=1.0):
        """Generate optimized hexagonal packing layout with careful spacing"""
        # Calculate grid dimensions based on aspect ratio  
        sqrt_n = np.sqrt(n_circles)
        cols = max(1, int(np.ceil(sqrt_n * np.sqrt(aspect_ratio))))
        rows = max(1, int(np.ceil(n_circles / cols)))
        
        # Ensure we have enough cells
        while cols * rows < n_circles:
            cols += 1
        
        # Layout parameters - tuned to allow more optimization freedom
        radius = 0.115
        spacing_x = 2 * radius * 1.005
        spacing_y = spacing_x * np.sqrt(3) / 2
        
        # Apply aspect ratio scaling
        spacing_x *= 1.0 / np.sqrt(aspect_ratio)
        spacing_y *= np.sqrt(aspect_ratio)
        
        # Create arrangement
        xyr = np.zeros((n_circles, 3))
        idx = 0
        
        for i in range(rows):
            for j in range(cols):
                if idx >= n_circles:
                    break
                # Offset every other row for hexagonal packing
                x_offset = 0.5 * (i % 2)
                x = (j + x_offset) * spacing_x - (cols * spacing_x / 2) * aspect_ratio
                y = i * spacing_y - (rows * spacing_y / 2) / aspect_ratio
                xyr[idx] = [x, y, radius]
                idx += 1
            if idx >= n_circles:
                break
        
        return xyr.flatten()
    
    def generate_lattice_layout(n_circles=21, aspect_ratio=1.0):
        """Generate optimized lattice packing layout with variable spacing"""
        # Calculate grid dimensions
        sqrt_n = np.sqrt(n_circles)
        cols = max(1, int(np.ceil(sqrt_n * np.sqrt(aspect_ratio))))
        rows = max(1, int(np.ceil(n_circles / cols)))
        
        # Ensure we have enough cells
        while cols * rows < n_circles:
            cols += 1
        
        # Layout parameters - slightly reduced spacing for better packing density
        radius = 0.12
        spacing_x = 2 * radius * 0.99
        spacing_y = 2 * radius * 0.99
        
        # Apply aspect ratio scaling carefully
        spacing_x *= 1.0 / np.sqrt(aspect_ratio)
        spacing_y *= np.sqrt(aspect_ratio)
        
        xyr = np.zeros((n_circles, 3))
        idx = 0
        
        for i in range(rows):
            for j in range(cols):
                if idx >= n_circles:
                    break
                x = j * spacing_x - (cols * spacing_x / 2) * aspect_ratio
                y = i * spacing_y - (rows * spacing_y / 2) / aspect_ratio
                xyr[idx] = [x, y, radius]
                idx += 1
            if idx >= n_circles:
                break
                
        return xyr.flatten()
    
    def generate_random_layout(n_circles=21):
        """Generate strategic random initial configuration"""
        xyr = np.zeros(3 * n_circles)
        # Centered distribution with some randomness
        xyr[::3] = np.random.uniform(-0.7, 0.7, n_circles)  # x coordinates
        xyr[1::3] = np.random.uniform(-0.7, 0.7, n_circles)  # y coordinates
        # Larger range for radii to encourage optimization growth
        xyr[2::3] = np.random.uniform(0.05, 0.18, n_circles)  # radii
        return xyr
    
    def generate_asymmetric_layout(n_circles=21):
        """Generate asymmetric layout that can escape local optima"""
        xyr = np.zeros((n_circles, 3))
        # Create clusters in different regions
        cluster_centers = [(-0.5, -0.5), (0, 0), (0.5, 0.5), (-0.5, 0.5), (0.5, -0.5)]
        base_radius = 0.12
        
        for i in range(n_circles):
            cluster_idx = i // 4  # 5 clusters of ~4 circles each
            cluster_center = cluster_centers[min(cluster_idx, len(cluster_centers)-1)]
            
            # Small random offset within cluster
            angle = np.random.uniform(0, 2*np.pi)
            radius = np.random.uniform(0, 0.2)
            x = cluster_center[0] + radius * np.cos(angle)
            y = cluster_center[1] + radius * np.sin(angle)
            
            # Perturb radius slightly
            r = base_radius + np.random.uniform(-0.02, 0.02)
            r = max(0.02, min(0.2, r))  # Clamp radius
            
            xyr[i] = [x, y, r]
            
        return xyr.flatten()
    
    def constraint_overlap(xyr):
        """Vectorized overlap constraint with numerical stability and early termination"""
        circles = xyr.reshape(-1, 3)
        x = circles[:, 0]
        y = circles[:, 1]
        r = circles[:, 2]
        
        # Compute all pairwise distances efficiently
        dx = x[:, np.newaxis] - x[np.newaxis, :]
        dy = y[:, np.newaxis] - y[np.newaxis, :]
        dist = np.sqrt(dx**2 + dy**2)
        
        # Compute radius sums
        radius_sums = r[:, np.newaxis] + r[np.newaxis, :]
        
        # Set diagonal to large value to avoid self-comparisons
        np.fill_diagonal(dist, 1e10)
        
        # Check minimum distance vs sum of radii (return positive if valid)
        violations = dist - radius_sums
        return np.min(violations) if len(violations) > 0 else 1.0
    
    def constraint_perimeter(xyr):
        """Fast perimeter constraint checking"""
        circles = xyr.reshape(-1, 3)
        x = circles[:, 0]
        y = circles[:, 1]
        r = circles[:, 2]
        
        # Compute bounding box efficiently
        min_x = np.min(x - r)
        max_x = np.max(x + r)
        min_y = np.min(y - r)
        max_y = np.max(y + r)
        
        width = max_x - min_x
        height = max_y - min_y
        return 2 - (width + height)
    
    def aggressive_repair(xyr):
        """Advanced repair routine that aggressively resolves conflicts"""
        circles = xyr.reshape(-1, 3)
        
        # Step 1: Ensure non-negative radii
        circles[:, 2] = np.maximum(circles[:, 2], 1e-10)
        
        # Step 2: Resolve overlaps iteratively with multiple passes
        max_iter = 100
        for iteration in range(max_iter):
            # Recompute all pairwise distances for current state
            x = circles[:, 0]
            y = circles[:, 1] 
            r = circles[:, 2]
            
            # Vectorized distance calculation
            dx = x[:, np.newaxis] - x[np.newaxis, :]
            dy = y[:, np.newaxis] - y[np.newaxis, :]
            dist = np.sqrt(dx**2 + dy**2)
            
            # Compute radius sums
            radius_sums = r[:, np.newaxis] + r[np.newaxis, :]
            
            # Identify overlaps
            overlap_mask = (dist < radius_sums * 0.999999) & (dist > 1e-12) & (np.arange(len(circles))[:, None] != np.arange(len(circles))[None, :])
            
            if not np.any(overlap_mask):
                break
                
            # Process overlaps in order of severity to avoid conflicts
            overlap_indices = np.where(overlap_mask)
            if len(overlap_indices[0]) == 0:
                break
                
            # Sort by distance to prioritize critical overlaps
            distances = dist[overlap_indices]
            sorted_indices = np.argsort(distances)
            
            processed_pairs = set()
            for idx in sorted_indices:
                i, j = overlap_indices[0][idx], overlap_indices[1][idx]
                if (i, j) in processed_pairs or (j, i) in processed_pairs:
                    continue
                    
                dist_ij = dist[i, j]
                min_dist = radius_sums[i, j]
                
                if dist_ij < min_dist * 0.999999:
                    # Calculate shrinkage needed
                    if min_dist > 1e-12:
                        scale = max(0.05, min(0.95, dist_ij / (min_dist * 0.99999)))
                        # Apply shrinkage with slight randomization to avoid getting stuck
                        r_i_old, r_j_old = r[i], r[j]
                        r[i] *= scale * np.random.uniform(0.98, 1.02)
                        r[j] *= scale * np.random.uniform(0.98, 1.02)
                        
                        # Clamp radii to prevent extreme shrinkage
                        r[i] = np.clip(r[i], 1e-6, 1.0)
                        r[j] = np.clip(r[j], 1e-6, 1.0)
                        
                        processed_pairs.add((i, j))
            
            # Early exit condition
            if iteration > 20 and not np.any(overlap_mask):
                break
        
        # Step 3: Perimeter correction with conservative scaling
        x = circles[:, 0]
        y = circles[:, 1]
        r = circles[:, 2]
        
        min_x = np.min(x - r)
        max_x = np.max(x + r)
        min_y = np.min(y - r)
        max_y = np.max(y + r)
        
        width = max_x - min_x
        height = max_y - min_y
        
        if width + height > 2.0:
            scale = 1.9999 / (width + height)
            circles[:, 0] *= scale
            circles[:, 1] *= scale
            circles[:, 2] *= scale
            
        return circles.flatten()
    
    def objective(xyr):
        """Minimize negative sum of radii (equivalent to maximizing sum of radii)"""
        return -np.sum(xyr[2::3])
    
    # Multiple restart strategies for maximum exploration
    best_result = None
    best_sum = -np.inf
    
    # Strategy combinations with more diversity
    strategies = [
        # Multiple hexagonal patterns
        ("hex_1x1", lambda: generate_hexagonal_layout(21, 1.0)),
        ("hex_1x3", lambda: generate_hexagonal_layout(21, 1/3)),
        ("hex_3x1", lambda: generate_hexagonal_layout(21, 3.0)),
        ("hex_1x2", lambda: generate_hexagonal_layout(21, 0.5)),
        ("hex_2x1", lambda: generate_hexagonal_layout(21, 2.0)),
        # Lattice arrangements
        ("lattice_1x1", lambda: generate_lattice_layout(21, 1.0)),
        ("lattice_1x2", lambda: generate_lattice_layout(21, 0.5)),
        ("lattice_2x1", lambda: generate_lattice_layout(21, 2.0)),
        # Asymmetric patterns
        ("asym", generate_asymmetric_layout),
        # Random patterns
        ("random", generate_random_layout),
    ]
    
    # Enhanced optimization with multiple restarts and different algorithms
    for strategy_name, strategy_func in strategies:
        try:
            # Multiple optimization runs for same strategy
            for attempt in range(2):  # Two optimization attempts per strategy
                # Generate and repair initial configuration
                xyr_start = strategy_func()
                xyr_start = aggressive_repair(xyr_start)
                
                # Skip if starting point is extremely bad
                initial_sum = -objective(xyr_start)
                if initial_sum < 0.3:  # Skip poor initial configurations
                    continue
                    
                # Constraints
                cons = [
                    {'type': 'ineq', 'fun': constraint_overlap},
                    {'type': 'ineq', 'fun': constraint_perimeter}
                ]
                
                # Bounds for radii only
                bounds = [(None, None)] * 63
                for i in range(2, 63, 3):
                    bounds[i] = (1e-10, None)
                
                # Try multiple optimization methods for better convergence
                methods_to_try = ['trust-constr', 'SLSQP'] 
                
                for method in methods_to_try:
                    try:
                        # Use lower tolerance for faster convergence with better repair
                        result = minimize(
                            objective,
                            xyr_start,
                            method=method,
                            bounds=bounds,
                            constraints=cons,
                            options={'maxiter': 200, 'ftol': 1e-7, 'gtol': 1e-7}
                        )
                        
                        if result.success:
                            # Repair the result thoroughly
                            repaired = aggressive_repair(result.x)
                            current_sum = -objective(repaired)
                            if current_sum > best_sum:
                                best_sum = current_sum
                                best_result = repaired
                        else:
                            # Even if not successful, repair and try anyway
                            repaired = aggressive_repair(xyr_start)
                            current_sum = -objective(repaired)
                            if current_sum > best_sum:
                                best_sum = current_sum
                                best_result = repaired
                    except:
                        # Continue to next method if current fails
                        continue
                
                # Also try without constraints (sometimes finds better starting points)
                try:
                    result = minimize(
                        objective,
                        xyr_start,
                        method='L-BFGS-B',
                        bounds=bounds,
                        options={'maxiter': 100}
                    )
                    
                    repaired = aggressive_repair(result.x if result.success else xyr_start)
                    current_sum = -objective(repaired)
                    if current_sum > best_sum:
                        best_sum = current_sum
                        best_result = repaired
                except:
                    pass
                    
        except Exception:
            continue
    
    # Fallback if nothing worked well
    if best_result is None:
        # Use multiple strong initialization approaches
        fallback_strategies = [
            generate_hexagonal_layout(21, 1.0),
            generate_asymmetric_layout(),
            generate_random_layout()
        ]
        
        best_fallback = None
        best_fallback_sum = -np.inf
        
        for fallback_strategy in fallback_strategies:
            repaired = aggressive_repair(fallback_strategy)
            current_sum = -objective(repaired)
            if current_sum > best_fallback_sum:
                best_fallback_sum = current_sum
                best_fallback = repaired
        
        best_result = best_fallback
    
    # Final comprehensive repair
    final_result = aggressive_repair(best_result)
    return final_result.reshape(-1, 3)


# EVOLVE-BLOCK-END

if __name__ == "__main__":
    circles = circle_packing21()
    print(f"Radii sum: {np.sum(circles[:,-1])}")
