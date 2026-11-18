# EVOLVE-BLOCK-START
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist


def circle_packing21() -> np.ndarray:
    """
    Places 21 non-overlapping circles inside a rectangle of perimeter 4 in order to maximize the sum of their radii.

    Uses a sophisticated hexagonal packing approach with iterative refinement and proper constraint handling.
    """
    np.random.seed(42)

    def validate_and_repair(circles):
        """Repair circles to satisfy all constraints with iterative overlap resolution."""
        # Ensure no negative radii
        circles[:, 2] = np.maximum(circles[:, 2], 0)

        # Make sure circles stay within bounds (0,1) for both coordinates
        circles[:, 0] = np.clip(circles[:, 0], 0, 1)
        circles[:, 1] = np.clip(circles[:, 1], 0, 1)

        # Handle overlaps by shrinking overlapping circles
        repaired = circles.copy()
        for _ in range(100):  # Iterative repair
            any_changes = False
            for i in range(len(repaired)):
                for j in range(i+1, len(repaired)):
                    if repaired[i, 2] > 0 and repaired[j, 2] > 0:
                        dist = np.hypot(repaired[i, 0] - repaired[j, 0],
                                      repaired[i, 1] - repaired[j, 1])
                        min_dist = repaired[i, 2] + repaired[j, 2]

                        if dist < min_dist:
                            # Shrink overlapping circles
                            shrink_amount = (min_dist - dist) * 0.5
                            repaired[i, 2] = max(0, repaired[i, 2] - shrink_amount * 0.5)
                            repaired[j, 2] = max(0, repaired[j, 2] - shrink_amount * 0.5)
                            any_changes = True

            # If no changes made, we're done
            if not any_changes:
                break

        # Ensure bounding box satisfies perimeter constraint
        if np.any(repaired[:, 2] > 0):
            min_x = np.min(repaired[repaired[:, 2] > 0, 0] - repaired[repaired[:, 2] > 0, 2])
            max_x = np.max(repaired[repaired[:, 2] > 0, 0] + repaired[repaired[:, 2] > 0, 2])
            min_y = np.min(repaired[repaired[:, 2] > 0, 1] - repaired[repaired[:, 2] > 0, 2])
            max_y = np.max(repaired[repaired[:, 2] > 0, 1] + repaired[repaired[:, 2] > 0, 2])

            w = max_x - min_x
            h = max_y - min_y

            # Scale if needed
            if w + h > 2.0:
                scale = 2.0 / (w + h)
                cx = (min_x + max_x) / 2
                cy = (min_y + max_y) / 2

                repaired[:, 0] = cx + (repaired[:, 0] - cx) * scale
                repaired[:, 1] = cy + (repaired[:, 1] - cy) * scale
                repaired[:, 2] = repaired[:, 2] * scale

        return repaired

    def create_hexagonal_layout(width, height):
        """Create high-quality hexagonal packing with optimized parameters."""
        # Try multiple grid configurations to find the best one
        best_config = None
        best_radius = 0

        # Test various grid patterns
        grid_configs = [
            (4, 6, 0.13),   # 4x6 grid with medium radius
            (3, 8, 0.14),   # 3x8 grid with slightly larger radius
            (5, 5, 0.125),  # 5x5 grid
            (6, 4, 0.135),  # 6x4 grid
        ]

        for rows, cols, base_radius in grid_configs:
            # Calculate actual spacing needed
            spacing_x = 2 * base_radius
            spacing_y = spacing_x * np.sqrt(3) / 2

            # Adjust for container size
            actual_width = cols * spacing_x
            actual_height = rows * spacing_y

            # Scale factors
            scale_x = width / actual_width if actual_width > 0 else 1
            scale_y = height / actual_height if actual_height > 0 else 1

            # Use the smaller scale to maintain aspect ratio
            scale = min(scale_x, scale_y, 1.0)
            if scale < 1.0:
                spacing_x *= scale
                spacing_y *= scale
                base_radius *= scale

            # Create the hexagonal grid with appropriate spacing
            circles = []
            idx = 0

            for i in range(rows):
                for j in range(cols):
                    if idx >= 21:
                        break

                    # Calculate position with hexagonal offset
                    x_offset = j * spacing_x + (i % 2) * spacing_x * 0.5
                    y_offset = i * spacing_y

                    # Center the arrangement
                    x = x_offset + (width - cols * spacing_x) / 2
                    y = y_offset + (height - rows * spacing_y) / 2

                    # Ensure position is valid
                    if (x >= base_radius and x <= width - base_radius and
                        y >= base_radius and y <= height - base_radius):
                        circles.append([x, y, base_radius])
                        idx += 1
                if idx >= 21:
                    break

            if len(circles) >= 21:
                # Calculate how well this configuration fits
                avg_radius = np.mean([c[2] for c in circles[:21]])
                if avg_radius > best_radius:
                    best_radius = avg_radius
                    best_config = circles[:21].copy()

        if best_config is None:
            # Fallback to a standard configuration
            rows, cols = 4, 6
            base_radius = 0.13
            spacing_x = 2 * base_radius
            spacing_y = spacing_x * np.sqrt(3) / 2

            # Adjust for container size
            actual_width = cols * spacing_x
            actual_height = rows * spacing_y

            scale_x = width / actual_width if actual_width > 0 else 1
            scale_y = height / actual_height if actual_height > 0 else 1

            scale = min(scale_x, scale_y, 1.0)
            if scale < 1.0:
                spacing_x *= scale
                spacing_y *= scale
                base_radius *= scale

            circles = []
            for i in range(rows):
                for j in range(cols):
                    if len(circles) >= 21:
                        break
                    x_offset = j * spacing_x + (i % 2) * spacing_x * 0.5
                    y_offset = i * spacing_y
                    x = x_offset + (width - cols * spacing_x) / 2
                    y = y_offset + (height - rows * spacing_y) / 2

                    if (x >= base_radius and x <= width - base_radius and
                        y >= base_radius and y <= height - base_radius):
                        circles.append([x, y, base_radius])

            best_config = circles[:21] if len(circles) >= 21 else [[width/2, height/2, base_radius]] * 21

        circles_array = np.array(best_config)

        # Add some randomization to escape local minima
        circles_array[:, 0] += np.random.normal(0, 0.003, 21)
        circles_array[:, 1] += np.random.normal(0, 0.003, 21)
        circles_array[:, 2] += np.random.normal(0, 0.002, 21)

        # Ensure all radii are positive
        circles_array[:, 2] = np.maximum(circles_array[:, 2], 0.005)

        return validate_and_repair(circles_array)

    def optimize_with_constraints(initial_circles):
        """Perform optimization with proper constraints using scipy."""
        # Flatten the initial circles
        initial_flat = initial_circles.flatten()

        # Define constraint functions
        def constraint_overlap(vars, i, j):
            """Ensure no overlap between circles i and j."""
            xi, yi, ri = vars[3*i], vars[3*i+1], vars[3*i+2]
            xj, yj, rj = vars[3*j], vars[3*j+1], vars[3*j+2]
            dist_sq = (xi - xj)**2 + (yi - yj)**2
            # Constraint: distance^2 >= (ri + rj)^2 + epsilon for stability
            return dist_sq - (ri + rj)**2 + 1e-12

        def constraint_container(vars):
            """Ensure total bounding box fits within perimeter 4."""
            x_coords = vars[0::3]
            y_coords = vars[1::3]
            radii = vars[2::3]

            min_x = min(x - r for x, r in zip(x_coords, radii))
            max_x = max(x + r for x, r in zip(x_coords, radii))
            min_y = min(y - r for y, r in zip(y_coords, radii))
            max_y = max(y + r for y, r in zip(y_coords, radii))

            width = max_x - min_x
            height = max_y - min_y
            # Constraint: width + height <= 2
            return 2 - (width + height)

        # Create constraints list
        constraints = []

        # Overlap constraints for all pairs
        for i in range(21):
            for j in range(i+1, 21):
                constraints.append({'type': 'ineq', 'fun': lambda v, i=i, j=j: constraint_overlap(v, i, j)})

        # Container constraint
        constraints.append({'type': 'ineq', 'fun': constraint_container})

        # Bounds: x,y in [radius, 1-radius], r in [0, 1]
        bounds = []
        for i in range(21):
            bounds.extend([(1e-6, 1.0 - 1e-6), (1e-6, 1.0 - 1e-6), (1e-6, 1.0 - 1e-6)])

        # Objective: minimize negative sum of radii (maximize sum)
        def objective(vars):
            return -np.sum(vars[2::3])  # Sum of all radii

        # Perform optimization
        try:
            result = minimize(
                objective,
                initial_flat,
                method='SLSQP',
                bounds=bounds,
                constraints=constraints,
                options={'maxiter': 300, 'ftol': 1e-6, 'gtol': 1e-6}
            )

            if result.success:
                # Convert back to circles array
                optimized_circles = result.x.reshape(-1, 3)
                # Repair any issues that might occur during optimization
                return validate_and_repair(optimized_circles)
        except:
            pass

        # If optimization fails, return the original valid layout
        return validate_and_repair(initial_circles)

    # Main algorithm
    best_circles = None
    best_score = 0

    # Try different aspect ratios to find optimal container shape
    aspect_ratios = [0.8, 1.0, 1.2, 1.5]

    for aspect_ratio in aspect_ratios:
        # Calculate width and height such that width + height = 2
        # Using the relationship width/height = aspect_ratio
        width = 2.0 / (1 + 1/aspect_ratio)
        height = 2.0 / (1 + aspect_ratio)

        # Create hexagonal layout
        initial_layout = create_hexagonal_layout(width, height)

        # Refine with optimization
        refined_circles = optimize_with_constraints(initial_layout)

        # Evaluate score
        total_radius = np.sum(refined_circles[:, 2])

        if total_radius > best_score:
            best_score = total_radius
            best_circles = refined_circles.copy()

    # If no valid solution was found, create a fallback
    if best_circles is None:
        # Create basic hexagonal arrangement
        circles = np.zeros((21, 3))
        radius = 0.08
        spacing_x = 2 * radius
        spacing_y = spacing_x * np.sqrt(3) / 2

        count = 0
        for i in range(4):
            for j in range(6):
                if count >= 21:
                    break
                x_offset = j * spacing_x + (i % 2) * spacing_x * 0.5
                y_offset = i * spacing_y

                x = x_offset + 0.5 - 2.5 * spacing_x
                y = y_offset + 0.5 - 1.5 * spacing_y

                circles[count] = [np.clip(x, radius, 1-radius),
                                np.clip(y, radius, 1-radius),
                                radius]
                count += 1

        # Ensure all radii are positive
        circles[:, 2] = np.maximum(circles[:, 2], 0.01)

        best_circles = validate_and_repair(circles)

    return best_circles


# EVOLVE-BLOCK-END

if __name__ == "__main__":
    circles = circle_packing21()
    print(f"Radii sum: {np.sum(circles[:,-1])}")