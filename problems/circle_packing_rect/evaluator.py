"""circle_packing_rect evaluator (checks from SkyDiscover's evaluator, Apache-2.0).

The program must define circle_packing21() -> array of shape (21, 3), rows
(x, y, radius): radii >= 0, no overlaps, and the bounding rectangle has
width + height <= 2 (tolerance 1e-6).

Score = sum of radii / 2.3658 (1.0 = AlphaEvolve's value). Timeout (360 s), crash
or invalid packing -> 0. There is one instance, so --split train and val are identical.

  python problems/circle_packing_rect/evaluator.py <program.py>
"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import evalkit as common  # noqa: E402

data = common.load_program(HERE / "data.py", "circle_data")
TIME_LIMIT, GRACE, TOL, SEED = 360.0, 10.0, 1e-6, 0


def score_circles(c):
    c = np.asarray(c, dtype=float)
    if c.shape != (data.NUM_CIRCLES, 3):
        raise ValueError(f"expected shape {(data.NUM_CIRCLES, 3)}, got {c.shape}")
    r = c[:, 2]
    if np.any(np.isnan(c)) or np.any(r < 0):
        raise ValueError("NaN or negative radius")
    for i in range(len(c)):
        for j in range(i + 1, len(c)):
            d = np.hypot(*(c[i, :2] - c[j, :2]))
            if d < r[i] + r[j] - TOL:
                raise ValueError(f"circles {i} and {j} overlap")
    w = np.max(c[:, 0] + r) - np.min(c[:, 0] - r)
    h = np.max(c[:, 1] + r) - np.min(c[:, 1] - r)
    if w + h > data.PERIMETER / 2 + TOL:
        raise ValueError(f"bounding rectangle has perimeter {2 * (w + h):.6f} > 4")
    return float(np.sum(r) / data.BENCHMARK)


def _one(program):
    import random
    random.seed(SEED)
    np.random.seed(SEED)
    prog = common.load_program(program)
    t0 = time.perf_counter()
    circles = prog.circle_packing21()
    dt = time.perf_counter() - t0
    return {"score": score_circles(circles), "program_time": dt}


def evaluate(program_path, split="train"):
    res = [common.run_instance(_one, (program_path,), TIME_LIMIT, GRACE)]
    metrics, feedback = common.summarize(res, ["21 circles"])
    return common.to_result(metrics, feedback)


if __name__ == "__main__":
    common.cli(evaluate)
