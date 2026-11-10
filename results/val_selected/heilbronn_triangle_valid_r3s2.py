# EVOLVE-BLOCK-START
import numpy as np


def heilbronn_triangle11() -> np.ndarray:
    """
    Place 11 points inside an equilateral triangle to maximize the minimum triangle area.
    Uses a refined approach with improved initial configurations, more focused search,
    and better optimization parameters to improve upon existing results.
    
    Returns:
        points: np.ndarray of shape (11,2) with the x,y coordinates of the points.
    """
    np.random.seed(42)  # For reproducibility
    sqrt3 = np.sqrt(3)
    big_triangle_area = sqrt3 / 4  # Area of equilateral triangle with side length 1
    
    def project_to_valid_region(x, y):
        """Project point to nearest valid location within triangle with strict bounds"""
        # Ensure y >= 0 with minimal tolerance
        y = max(y, 1e-12)
        
        # Ensure x is within valid range based on y
        x_min = y / sqrt3 + 1e-12
        x_max = 1 - y / sqrt3 - 1e-12
        x = np.clip(x, x_min, x_max)
        
        # Ensure y is within valid range based on x
        y_max = sqrt3 * min(x, 1 - x) - 1e-12
        y = min(y, y_max)
        
        return x, y
    
    def triangle_area(p1, p2, p3):
        """Calculate area of triangle using cross product formula with numerical stability"""
        x1, y1 = p1
        x2, y2 = p2
        x3, y3 = p3
        # Use absolute value with epsilon to avoid numerical noise
        area = abs((x1*(y2-y3) + x2*(y3-y1) + x3*(y1-y2)) / 2.0)
        return max(area, 1e-15)
    
    def min_triangle_area(points):
        """Calculate the minimum area of all possible triangles formed by 3 points"""
        min_area = float('inf')
        n = len(points)
        # For 11 points, check all combinations - it's manageable and gives precise results
        for i in range(n):
            for j in range(i+1, n):
                for k in range(j+1, n):
                    area = triangle_area(points[i], points[j], points[k])
                    min_area = min(min_area, area)
        return min_area
    
    def create_better_initial_configs():
        """Create more strategic initial configurations based on geometric insight"""
        configs = []
        
        # Configuration 1: Vertex-focused + symmetric interior
        config1 = np.array([
            [0.0, 0.0], [1.0, 0.0], [0.5, sqrt3/2],  # vertices
            [0.1, 0.1], [0.9, 0.1], [0.25, 0.25],   # boundary points
            [0.75, 0.25], [0.3, 0.5], [0.7, 0.5],   # interior
            [0.5, 0.2], [0.5, 0.7]                  # center points
        ])
        configs.append(config1)
        
        # Configuration 2: Grid-like with triangular offsets
        config2 = np.array([
            [0.0, 0.0], [1.0, 0.0], [0.5, sqrt3/2],  # vertices
            [0.2, 0.1], [0.8, 0.1], [0.15, 0.3],    # mid layer  
            [0.85, 0.3], [0.3, 0.5], [0.7, 0.5],    # interior
            [0.4, 0.3], [0.6, 0.7]                  # center adjusted
        ])
        configs.append(config2)
        
        # Configuration 3: Concentric arrangement with key anchor points
        config3 = np.array([
            [0.0, 0.0], [1.0, 0.0], [0.5, sqrt3/2],  # vertices
            [0.5, 0.0], [0.5, sqrt3/2], [0.25, sqrt3/4], # midpoints
            [0.75, sqrt3/4], [0.1, 0.4], [0.9, 0.4],  # boundary interior
            [0.5, 0.1], [0.5, 0.6]                  # radial points
        ])
        configs.append(config3)
        
        # Configuration 4: More evenly spread with corner points emphasized
        config4 = np.array([
            [0.0, 0.0], [1.0, 0.0], [0.5, sqrt3/2],  # vertices
            [0.05, 0.05], [0.95, 0.05], [0.2, 0.2], # corner near
            [0.8, 0.2], [0.3, 0.4], [0.7, 0.4],     # mid layer
            [0.5, 0.15], [0.5, 0.65]                # center-adjusted
        ])
        configs.append(config4)
        
        return configs
    
    def improved_local_search(points, max_iter=40000):
        """Enhanced local search with better step selection and cooling"""
        current_points = points.copy()
        current_area = min_triangle_area(current_points)
        
        best_points = current_points.copy()
        best_area = current_area
        
        # Better cooling schedule for more thorough exploration
        temperature = 0.8
        cooling_rate = 0.9993
        
        # Improved improvement tracking
        recent_improvements = 0
        improvement_threshold = 300
        
        # Step size adaptation
        base_step_size = 0.08
        
        for iteration in range(max_iter):
            new_points = current_points.copy()
            
            # Select between single, double and triple moves with probabilities
            move_probs = [0.6, 0.25, 0.15]  # 60% single, 25% double, 15% triple
            move_type = np.random.choice([1, 2, 3], p=move_probs)
            
            # Apply moves
            for _ in range(move_type):
                idx = np.random.randint(0, len(new_points))
                
                # Dynamic step sizing based on iteration progress
                step_size = base_step_size * (1.0 - 0.6 * (iteration / max_iter))
                
                # Use smaller perturbations later to fine-tune
                delta_x = np.random.normal(0, step_size)
                delta_y = np.random.normal(0, step_size)
                
                new_x = current_points[idx][0] + delta_x
                new_y = current_points[idx][1] + delta_y
                
                # Immediate projection to valid region
                new_x, new_y = project_to_valid_region(new_x, new_y)
                new_points[idx] = [new_x, new_y]
            
            # Calculate new area
            new_area = min_triangle_area(new_points)
            
            # Enhanced acceptance criteria
            if new_area > current_area:
                current_points = new_points
                current_area = new_area
                recent_improvements = 0
                if current_area > best_area:
                    best_area = current_area
                    best_points = current_points.copy()
            else:
                # Metropolis criterion with temperature-adaptive acceptance
                if np.random.random() < np.exp((new_area - current_area) / max(temperature, 1e-15)):
                    current_points = new_points
                    current_area = new_area
                    recent_improvements = 0
                else:
                    recent_improvements += 1
            
            # Temperature cooling with adaptive rate
            temperature *= cooling_rate
            
            # Early stopping with more sensitive criteria
            if recent_improvements > improvement_threshold and iteration > max_iter * 0.7:
                break
                
        return best_points, best_area
    
    # Generate better initial configurations
    initial_configs = create_better_initial_configs()
    
    best_points = None
    best_min_area = 0
    
    # Run fewer but more strategic restarts
    num_restarts = 15  
    
    for restart in range(num_restarts):
        # Select configuration for diversity
        config_idx = restart % len(initial_configs)
        initial_points = initial_configs[config_idx].copy()
        
        # Add targeted perturbations
        if restart > 0:
            for i in range(len(initial_points)):
                # Apply more selective perturbations
                if np.random.random() < 0.3:  # 30% chance to perturb
                    # Use slightly larger variance for better exploration
                    initial_points[i][0] += np.random.normal(0, 0.025)
                    initial_points[i][1] += np.random.normal(0, 0.025)
        
        # Ensure all initial points are valid
        for i in range(len(initial_points)):
            initial_points[i] = project_to_valid_region(initial_points[i][0], initial_points[i][1])
        
        # Run improved local search with fewer iterations for faster testing
        optimized_points, min_area = improved_local_search(initial_points, 40000)
        
        if min_area > best_min_area:
            best_min_area = min_area
            best_points = optimized_points.copy()
    
    # Final robust repair step - always run this
    if best_points is not None:
        for i in range(len(best_points)):
            x, y = best_points[i]
            y = max(y, 1e-12)
            x_min = y / sqrt3 + 1e-12
            x_max = 1 - y / sqrt3 - 1e-12
            x = np.clip(x, x_min, x_max)
            y_max = sqrt3 * min(x, 1 - x) - 1e-12
            y = min(y, y_max)
            best_points[i] = [x, y]
    
    return best_points


# EVOLVE-BLOCK-END
