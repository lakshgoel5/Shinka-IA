# EVOLVE-BLOCK-START
import numpy as np
from scipy.optimize import differential_evolution
import itertools


def heilbronn_triangle11() -> np.ndarray:
    """
    Construct an arrangement of 11 points on or inside an equilateral triangle to maximize
    the area of the smallest triangle formed by these points.

    Returns:
        points: np.ndarray of shape (11,2) with the x,y coordinates of the points.
    """
    # Triangle vertices: (0,0), (1,0), (0.5, sqrt(3)/2)
    sqrt3 = np.sqrt(3)
    big_triangle_area = sqrt3 / 4  # Area of the equilateral triangle with side length 1

    def is_inside_triangle(x, y):
        """Check if point (x,y) is inside or on the boundary of the triangle."""
        return (y >= -1e-6 and
                y <= sqrt3 * x + 1e-6 and
                y <= sqrt3 * (1 - x) + 1e-6)

    def project_to_triangle(x, y):
        """Project point to nearest point inside triangle."""
        # Clamp x to [0, 1]
        x = np.clip(x, 0, 1)
        # Clamp y to [0, sqrt(3)/2]
        y = np.clip(y, 0, sqrt3/2)

        # Ensure y stays below both constraint lines
        y = min(y, sqrt3 * x)
        y = min(y, sqrt3 * (1 - x))

        return x, y

    def triangle_area(p1, p2, p3):
        """Calculate triangle area using determinant formula."""
        x1, y1 = p1
        x2, y2 = p2
        x3, y3 = p3
        return abs((x2-x1)*(y3-y1) - (x3-x1)*(y2-y1)) / 2.0

    def min_triangle_area(points):
        """Calculate the minimum triangle area among all combinations."""
        if len(points) < 3:
            return 0

        min_area = float('inf')
        for i, j, k in itertools.combinations(range(len(points)), 3):
            area = triangle_area(points[i], points[j], points[k])
            min_area = min(min_area, area)

        return min_area if min_area != float('inf') else 0

    # Create a more sophisticated initial configuration using a grid-based approach
    # Generate a dense grid of candidate points within the triangle
    grid_density = 25
    candidate_points = []

    # Create grid points within triangle bounds
    for i in range(grid_density):
        for j in range(grid_density):
            x = i / (grid_density - 1)
            y = j / (grid_density - 1)

            # Only keep points inside triangle
            if (y >= 0 and
                y <= sqrt3 * x and
                y <= sqrt3 * (1 - x)):
                candidate_points.append([x, y])

    # Add some strategic points near corners and edges
    strategic_points = [
        [0.0, 0.0], [1.0, 0.0], [0.5, sqrt3/2],  # Corners
        [0.5, 0.0], [0.25, sqrt3/4], [0.75, sqrt3/4],  # Midpoints
        [0.1, 0.1*sqrt3], [0.9, 0.1*sqrt3],  # Near corners
        [0.3, 0.3*sqrt3], [0.7, 0.3*sqrt3],  # Upper positions
        [0.5, 0.2*sqrt3]  # Center top
    ]

    # Combine and deduplicate candidate points
    all_points = candidate_points + strategic_points
    unique_points = []
    seen = set()

    for pt in all_points:
        coord = (round(pt[0], 6), round(pt[1], 6))
        if coord not in seen:
            seen.add(coord)
            unique_points.append(pt)

    # Greedily select 11 points that maximize minimum distance
    selected_points = []
    remaining_points = unique_points[:]

    # Add corners first to ensure they're included
    corners = [[0.0, 0.0], [1.0, 0.0], [0.5, sqrt3/2]]
    for corner in corners:
        if corner in remaining_points:
            selected_points.append(corner)
            remaining_points.remove(corner)

    # Greedily select remaining points
    while len(selected_points) < 11 and remaining_points:
        best_point = None
        best_min_dist = -1

        for point in remaining_points:
            distances = []
            for selected_pt in selected_points:
                dist = np.sqrt((point[0] - selected_pt[0])**2 + (point[1] - selected_pt[1])**2)
                distances.append(dist)

            min_distance = min(distances) if distances else 0

            if min_distance > best_min_dist:
                best_min_dist = min_distance
                best_point = point

        if best_point:
            selected_points.append(best_point)
            remaining_points.remove(best_point)
        else:
            if remaining_points:
                selected_points.append(remaining_points.pop())

    # Take first 11 points
    initial_points = np.array(selected_points[:11])

    # Validate and project initial points
    for i in range(11):
        x, y = initial_points[i]
        if not is_inside_triangle(x, y):
            x, y = project_to_triangle(x, y)
        initial_points[i] = [x, y]

    # Optimization using differential evolution first for global search
    def objective_func(params):
        points = []
        for i in range(11):
            x = params[2*i]
            y = params[2*i+1]
            x, y = project_to_triangle(x, y)
            points.append([x, y])

        area = min_triangle_area(points)
        # Return negative because we want to maximize
        return -area if area > 1e-12 else 1e12

    # Use differential evolution for global optimization
    bounds = [(0, 1), (0, sqrt3/2)] * 11
    try:
        de_result = differential_evolution(
            objective_func,
            bounds,
            maxiter=200,
            popsize=15,
            mutation=(0.5, 1),
            recombination=0.7,
            seed=42,
            strategy='best1bin'
        )

        # Extract and validate points from DE result
        de_points = []
        for i in range(11):
            x = de_result.x[2*i]
            y = de_result.x[2*i+1]
            x, y = project_to_triangle(x, y)
            de_points.append([x, y])

        # Verify points are valid
        valid_points = []
        for x, y in de_points:
            if is_inside_triangle(x, y):
                valid_points.append([x, y])
            else:
                # Fallback to valid point if out of bounds
                valid_points.append([0.5, 0.1])

        de_min_area = min_triangle_area(valid_points)

    except Exception:
        # Fallback to initial configuration if DE fails
        valid_points = initial_points.tolist()
        de_min_area = min_triangle_area(valid_points)

    # Enhanced local search with multi-strategy optimization
    current_points = np.array(valid_points)
    current_min_area = de_min_area
    best_points = current_points.copy()
    best_min_area = current_min_area

    # Local search parameters
    np.random.seed(42)
    max_iterations = 3000
    max_improvement_stagnation = 150

    # Different step sizes for different phases
    step_sizes = [0.03, 0.02, 0.01]
    phase = 0

    improvement_stagnation = 0
    for iteration in range(max_iterations):
        improved = False

        # Choose step size based on iteration phase
        step_size = step_sizes[min(phase, len(step_sizes)-1)]

        # Try improving each point with various strategies
        for point_idx in range(11):
            # Save original point
            original_point = current_points[point_idx].copy()

            # Try several strategies for finding an improvement
            best_new_point = original_point.copy()
            best_area = current_min_area

            # Strategy 1: Systematic directional moves
            directions = [(step_size, 0), (0, step_size), (-step_size, 0), (0, -step_size)]
            for dx, dy in directions:
                new_x = current_points[point_idx, 0] + dx
                new_y = current_points[point_idx, 1] + dy

                # Project to triangle
                new_x, new_y = project_to_triangle(new_x, new_y)

                if is_inside_triangle(new_x, new_y):
                    temp_points = current_points.copy()
                    temp_points[point_idx] = [new_x, new_y]
                    new_area = min_triangle_area(temp_points)

                    if new_area > best_area:
                        best_area = new_area
                        best_new_point = [new_x, new_y]

            # Strategy 2: Random perturbations
            for _ in range(8):
                delta_x = np.random.uniform(-step_size, step_size)
                delta_y = np.random.uniform(-step_size, step_size)

                new_x = current_points[point_idx, 0] + delta_x
                new_y = current_points[point_idx, 1] + delta_y

                # Project to triangle
                new_x, new_y = project_to_triangle(new_x, new_y)

                if is_inside_triangle(new_x, new_y):
                    temp_points = current_points.copy()
                    temp_points[point_idx] = [new_x, new_y]
                    new_area = min_triangle_area(temp_points)

                    if new_area > best_area:
                        best_area = new_area
                        best_new_point = [new_x, new_y]

            # If improvement found, update
            if best_area > current_min_area:
                current_points[point_idx] = best_new_point
                current_min_area = best_area
                improved = True
                improvement_stagnation = 0

                # Increase phase if we see consistent improvement
                if iteration > 500:
                    phase = min(phase + 1, len(step_sizes) - 1)
            else:
                # Occasionally make larger perturbations when stuck
                if np.random.random() < 0.05 and improvement_stagnation > 50:
                    delta_x = np.random.uniform(-step_size*2, step_size*2)
                    delta_y = np.random.uniform(-step_size*2, step_size*2)
                    new_x = current_points[point_idx, 0] + delta_x
                    new_y = current_points[point_idx, 1] + delta_y
                    new_x, new_y = project_to_triangle(new_x, new_y)

                    if is_inside_triangle(new_x, new_y):
                        temp_points = current_points.copy()
                        temp_points[point_idx] = [new_x, new_y]
                        new_area = min_triangle_area(temp_points)

                        if new_area > current_min_area:
                            current_points[point_idx] = [new_x, new_y]
                            current_min_area = new_area
                            improved = True
                            improvement_stagnation = 0

        # Global perturbation to escape local minima
        if not improved:
            improvement_stagnation += 1
            # Randomly perturb a few points
            num_perturb = max(1, int(3 * (1 - improvement_stagnation/max_improvement_stagnation)))
            for _ in range(num_perturb):
                idx = np.random.randint(0, 11)
                delta_x = np.random.uniform(-step_size*0.5, step_size*0.5)
                delta_y = np.random.uniform(-step_size*0.5, step_size*0.5)
                current_points[idx, 0] += delta_x
                current_points[idx, 1] += delta_y
                # Project to triangle
                x, y = project_to_triangle(current_points[idx, 0], current_points[idx, 1])
                current_points[idx] = [x, y]

            # Recalculate minimum area
            current_min_area = min_triangle_area(current_points)
        else:
            # Reset phase when improving
            phase = max(0, phase - 1)

        # Update best solution if improved
        if current_min_area > best_min_area:
            best_points = current_points.copy()
            best_min_area = current_min_area
            improvement_stagnation = 0

        # Early stopping conditions
        if improvement_stagnation > max_improvement_stagnation:
            break

        # Adjust step size based on progress
        if iteration % 500 == 0 and iteration > 0:
            if improvement_stagnation > 50:
                step_sizes = [s * 0.95 for s in step_sizes]

    # Apply final validation to ensure all points are strictly inside triangle
    final_points = []
    for i in range(11):
        x, y = best_points[i]
        # Ensure we stay well within bounds to avoid numerical issues
        x = np.clip(x, 1e-6, 1 - 1e-6)
        y = np.clip(y, 1e-6, sqrt3/2 - 1e-6)
        # Project to ensure inside
        x, y = project_to_triangle(x, y)
        if is_inside_triangle(x, y):
            final_points.append([x, y])
        else:
            # Last resort fallback
            final_points.append([0.5, 0.1])

    return np.array(final_points)

    # Final validation - ensure all points are properly inside triangle
    final_points = []
    for i in range(11):
        x, y = best_points[i]
        x, y = project_to_triangle(x, y)
        if is_inside_triangle(x, y):
            final_points.append([x, y])
        else:
            # Fallback for invalid points
            final_points.append([0.5, 0.1])

    return np.array(final_points)

# EVOLVE-BLOCK-END