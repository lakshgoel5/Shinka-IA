# EVOLVE-BLOCK-START
import numpy as np


def heilbronn_triangle11() -> np.ndarray:
    """
    Construct an arrangement of 11 points inside an equilateral triangle to maximize 
    the area of the smallest triangle formed by any 3 points.
    
    Uses a multi-start approach with systematically generated initial configurations 
    combined with adaptive local search to find high-quality solutions.
    
    Returns:
        points: np.ndarray of shape (11,2) with the x,y coordinates of the points.
    """
    # Set seed for reproducibility
    np.random.seed(42)
    
    sqrt3 = np.sqrt(3)
    big_triangle_area = sqrt3 / 4  # Area of equilateral triangle with side length 1
    
    # Helper to compute triangle area using cross product (numerically stable)
    def triangle_area(p1, p2, p3):
        return abs((p2[0]-p1[0])*(p3[1]-p1[1]) - (p3[0]-p1[0])*(p2[1]-p1[1])) / 2.0
    
    # Helper to repair point position strictly within triangle boundaries
    def repair_point(x, y):
        # Ensure y >= 0 with strict safety margin
        y = max(y, 1e-10)
        
        # Clip x to valid range [y/sqrt(3), 1-y/sqrt(3)]
        x_min = y / sqrt3
        x_max = 1 - y / sqrt3
        x = max(x, x_min)
        x = min(x, x_max)
        
        # Ensure y <= sqrt(3) * min(x, 1-x) 
        y_max = sqrt3 * min(x, 1 - x)
        y = min(y, y_max)
        
        return x, y
    
    # Fast minimum triangle area calculation using vectorized operations where possible
    def get_min_area(current_points):
        min_area = float('inf')
        n = len(current_points)
        
        # Check all combinations for accuracy
        for i in range(n):
            for j in range(i+1, n):
                for k in range(j+1, n):
                    area = triangle_area(current_points[i], current_points[j], current_points[k])
                    min_area = min(min_area, area)
                    # Early termination for very small areas (prevent numerical issues)
                    if min_area < 1e-20:
                        return 0.0
        
        return min_area if min_area != float('inf') else 0
    
    # Generate improved initial configurations based on geometric principles
    def get_improved_initial_configurations():
        configs = []
        
        # Configuration 1: Optimized corner + grid pattern
        config1 = np.array([
            [0.0, 0.0],         # Bottom left corner
            [1.0, 0.0],         # Bottom right corner
            [0.5, sqrt3/2],     # Top center corner
            [0.1, 0.02],        # Near bottom left
            [0.9, 0.02],        # Near bottom right
            [0.5, 0.01],        # Near bottom center
            [0.25, 0.15],       # Lower left
            [0.75, 0.15],       # Lower right
            [0.5, 0.25],        # Middle center
            [0.35, 0.55],       # Upper left
            [0.65, 0.55],       # Upper right
        ])
        
        # Configuration 2: Honeycomb-like distribution 
        config2 = np.array([
            [0.0, 0.0],         # Bottom left corner
            [1.0, 0.0],         # Bottom right corner
            [0.5, sqrt3/2],     # Top center corner
            [0.05, 0.01],       # Near bottom left
            [0.95, 0.01],       # Near bottom right
            [0.5, 0.005],       # Near bottom center
            [0.2, 0.18],        # Lower left
            [0.8, 0.18],        # Lower right
            [0.5, 0.35],        # Middle center
            [0.3, 0.58],        # Upper left
            [0.7, 0.58],        # Upper right
        ])
        
        # Configuration 3: More symmetric and evenly distributed
        config3 = np.array([
            [0.0, 0.0],         # Bottom left corner
            [1.0, 0.0],         # Bottom right corner
            [0.5, sqrt3/2],     # Top center corner
            [0.1, 0.015],       # Near bottom left
            [0.9, 0.015],       # Near bottom right
            [0.5, 0.01],        # Near bottom center
            [0.25, 0.2],        # Lower left
            [0.75, 0.2],        # Lower right
            [0.5, 0.3],         # Middle center
            [0.35, 0.6],        # Upper left
            [0.65, 0.6],        # Upper right
        ])
        
        # Configuration 4: Concentrated core with outer ring
        config4 = np.array([
            [0.0, 0.0],         # Bottom left corner
            [1.0, 0.0],         # Bottom right corner
            [0.5, sqrt3/2],     # Top center corner
            [0.15, 0.03],       # Near bottom left
            [0.85, 0.03],       # Near bottom right
            [0.5, 0.02],        # Near bottom center
            [0.2, 0.15],        # Lower left
            [0.8, 0.15],        # Lower right
            [0.5, 0.28],        # Middle center
            [0.35, 0.5],        # Upper left
            [0.65, 0.5],        # Upper right
        ])
        
        configs.extend([config1, config2, config3, config4])
        return configs
    
    # Improved local search with adaptive perturbations and better acceptance criteria
    def improved_local_search(initial_points, max_iter=2000):
        current_points = initial_points.copy()
        current_area = get_min_area(current_points)
        
        best_points = current_points.copy()
        best_area = current_area
        
        # Adaptive perturbation scales based on iteration progress
        for iteration in range(max_iter):
            test_points = current_points.copy()
            
            # Decrease perturbation scale as iterations progress  
            progress = iteration / max_iter
            perturb_scale = 0.08 * np.exp(-progress * 2)
            
            # Perturb all points more frequently in early iterations
            num_perturb = max(1, int(4 * (1 - progress * 0.5)))
            indices_to_perturb = np.random.choice(len(test_points), 
                                                size=min(num_perturb, len(test_points)), 
                                                replace=False)
            
            # Perturb selected points
            for idx in indices_to_perturb:
                test_points[idx] += np.random.normal(0, perturb_scale, 2)
                # Repair immediately after perturbation
                x, y = test_points[idx]
                test_points[idx] = list(repair_point(x, y))
            
            test_area = get_min_area(test_points)
            
            # Accept improvement or based on Metropolis criterion
            if test_area > current_area:
                current_points = test_points.copy()
                current_area = test_area
                if test_area > best_area:
                    best_points = test_points.copy()
                    best_area = test_area
            else:
                # Accept worse solution with probability based on temperature
                if np.random.random() < np.exp(-abs(test_area - current_area) / max(1e-15, current_area * 0.01)):
                    current_points = test_points.copy()
                    current_area = test_area
        
        return best_points, best_area
    
    # Multi-start approach with more thorough exploration
    best_overall_points = None
    best_overall_area = 0
    
    # Try multiple initial configurations
    initial_configs = get_improved_initial_configurations()
    
    # Add random restarts for more robust exploration
    for restart in range(12):
        if restart < len(initial_configs):
            initial_config = initial_configs[restart].copy()
        else:
            # Generate random valid configuration with better distribution
            initial_config = np.zeros((11, 2))
            initial_config[0] = [0.0, 0.0]           # Bottom left corner
            initial_config[1] = [1.0, 0.0]           # Bottom right corner
            initial_config[2] = [0.5, sqrt3/2]       # Top center corner
            
            # Distribute remaining points more carefully
            for i in range(3, 11):
                if i % 3 == 0:
                    x = 0.1 + np.random.random() * 0.3  # Left region
                    y = 0.01 + np.random.random() * 0.1
                elif i % 3 == 1:
                    x = 0.6 + np.random.random() * 0.3  # Right region
                    y = 0.01 + np.random.random() * 0.1
                else:
                    x = 0.25 + np.random.random() * 0.5  # Center region
                    y = 0.1 + np.random.random() * 0.4
                
                initial_config[i] = [x, y]
            
            # Repair all points to ensure validity
            for i in range(len(initial_config)):
                x, y = initial_config[i]
                initial_config[i] = list(repair_point(x, y))
        
        # Apply improved local search with reduced iterations
        optimized_points, optimized_area = improved_local_search(initial_config, 2000)
        
        if optimized_area > best_overall_area:
            best_overall_area = optimized_area
            best_overall_points = optimized_points.copy()
    
    # Final fine-tuning with focused local search
    if best_overall_points is not None and best_overall_area > 0:
        final_points = best_overall_points.copy()
        
        # Additional fine-tuning with more precise search
        for _ in range(800):
            test_points = final_points.copy()
            
            # Perturb a few random points with small amplitude
            num_perturb = max(2, len(test_points) // 3)
            indices_to_perturb = np.random.choice(len(test_points), 
                                                size=num_perturb, 
                                                replace=False)
            
            for idx in indices_to_perturb:
                test_points[idx] += np.random.normal(0, 0.0015, 2)
                x, y = test_points[idx]
                test_points[idx] = list(repair_point(x, y))
            
            test_area = get_min_area(test_points)
            if test_area > get_min_area(final_points):
                final_points = test_points.copy()
    
    # Final robust repair step - critical validation
    for i in range(len(final_points)):
        x, y = final_points[i]
        final_points[i] = list(repair_point(x, y))
    
    return final_points


# EVOLVE-BLOCK-END
