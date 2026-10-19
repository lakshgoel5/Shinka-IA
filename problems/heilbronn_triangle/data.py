"""heilbronn_triangle data: a single instance, no train/validation split.

Place 11 points inside the equilateral triangle with vertices (0,0), (1,0),
(0.5, sqrt(3)/2) so that the smallest triangle formed by any 3 of them has the
largest possible area. The leaderboard re-runs your program on this same instance.
"""
import numpy as np

NUM_POINTS = 11
VERTICES = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3) / 2]])
BENCHMARK = 0.036529889880030156  # AlphaEvolve's normalised min area (score 1.0)


def load(split: str = "train"):
    return {"num_points": NUM_POINTS, "vertices": VERTICES, "benchmark": BENCHMARK}


if __name__ == "__main__":
    print(load())
