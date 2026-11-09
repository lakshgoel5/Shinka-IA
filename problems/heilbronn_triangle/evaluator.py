"""heilbronn_triangle evaluator (checks from SkyDiscover's evaluator, Apache-2.0).

The program must define heilbronn_triangle11() -> array of shape (11, 2), all
points inside the triangle (tolerance 1e-6).

Score = (smallest triangle area / area of the big triangle) / 0.03653
(1.0 = AlphaEvolve's value). Timeout (360 s), crash or invalid points -> 0.
There is one instance, so --split train and val are identical.

  python problems/heilbronn_triangle/evaluator.py <program.py>
"""
import itertools
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import evalkit as common  # noqa: E402

data = common.load_program(HERE / "data.py", "heilbronn_data")
TIME_LIMIT, GRACE, TOL, SEED = 360.0, 10.0, 1e-6, 0


def tri_area(a, b, c):
    return abs(a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1])) / 2


def score_points(points):
    points = np.asarray(points, dtype=float)
    if points.shape != (data.NUM_POINTS, 2):
        raise ValueError(f"expected shape {(data.NUM_POINTS, 2)}, got {points.shape}")
    for x, y in points:
        if not (y >= -TOL and np.sqrt(3) * x <= np.sqrt(3) - y + TOL and y <= np.sqrt(3) * x + TOL):
            raise ValueError(f"point ({x}, {y}) is outside the triangle")
    smallest = min(tri_area(p, q, r) for p, q, r in itertools.combinations(points, 3))
    return smallest / tri_area(*data.VERTICES) / data.BENCHMARK


def _diagnose_points(points):
    points = np.asarray(points, dtype=float)
    big_area = tri_area(*data.VERTICES)
    triples = []
    for i, j, k in itertools.combinations(range(len(points)), 3):
        a = tri_area(points[i], points[j], points[k])
        triples.append((a, i, j, k))
    triples.sort(key=lambda t: t[0])
    if triples[0][0] <= 0:
        return "all/some points collinear or identical (min_area=0); spread 11 points across triangle"
    top3_bottleneck = [
        f"({i},{j},{k}):norm={a / big_area / data.BENCHMARK:.4f}"
        for a, i, j, k in triples[:3]
    ]
    # Closest pair of points
    min_dist = float("inf")
    closest_pair = (0, 1)
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            d = float(np.hypot(*(points[i] - points[j])))
            if d < min_dist:
                min_dist = d
                closest_pair = (i, j)
    _, b_i, b_j, b_k = triples[0]
    b_coords = [f"p{idx}=({points[idx,0]:.3f},{points[idx,1]:.3f})" for idx in (b_i, b_j, b_k)]
    return (
        f"min_tri=({b_i},{b_j},{b_k}) [{', '.join(b_coords)}], "
        f"3_smallest_tris=[{', '.join(top3_bottleneck)}], "
        f"closest_pair=p{closest_pair[0]}-p{closest_pair[1]} (dist={min_dist:.4f})"
    )


def _one(program):
    import random
    random.seed(SEED)
    np.random.seed(SEED)
    prog = common.load_program(program)
    t0 = time.perf_counter()
    pts = prog.heilbronn_triangle11()
    dt = time.perf_counter() - t0
    sc = float(score_points(pts))
    return {"score": sc, "program_time": dt, "diag": _diagnose_points(pts)}


def evaluate(program_path, split="train"):
    res = [common.run_instance(_one, (program_path,), TIME_LIMIT, GRACE)]
    metrics, feedback = common.summarize(res, ["heilbronn n=11"])
    return common.to_result(metrics, feedback)


if __name__ == "__main__":
    common.cli(evaluate)
