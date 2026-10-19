"""circle_packing_rect data: a single instance, no train/validation split.

Pack 21 non-overlapping circles inside a rectangle of perimeter 4 (width + height
<= 2) to maximise the sum of their radii. The leaderboard re-runs your program on
this same instance.
"""
NUM_CIRCLES = 21
PERIMETER = 4.0
BENCHMARK = 2.3658321334167627  # AlphaEvolve's sum of radii (score 1.0)


def load(split: str = "train"):
    return {"num_circles": NUM_CIRCLES, "perimeter": PERIMETER, "benchmark": BENCHMARK}


if __name__ == "__main__":
    print(load())
