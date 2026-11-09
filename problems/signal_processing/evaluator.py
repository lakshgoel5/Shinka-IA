"""signal_processing evaluator.

The program must define run_signal_processing(noisy_signal, window_size=20)
returning {"filtered_signal": array}, a causal (real-time) filter output.

Per-signal score, using SkyDiscover's metrics (metrics.py):
  0.4 * J + 0.2 / (1 + S/20) + 0.2 * max(0, corr) + 0.1 * noise_reduction + 0.1
J = composite of slope changes, lag, tracking error and false reversals; S = slope
changes; corr = correlation with the clean signal (0 if corr < 0.1).
Timeout (10 s), crash or invalid output (not a dict, empty, NaN) -> 0. Score = mean.

  python problems/signal_processing/evaluator.py <program.py> --split val
SkyDiscover calls evaluate(program_path), which scores the training split.
"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import evalkit as common  # noqa: E402

data = common.load_program(HERE / "data.py", "signal_data")
M = common.load_program(HERE / "metrics.py", "signal_metrics")

TIME_LIMIT, GRACE, WINDOW = 10.0, 5.0, 20


def score_signal(y, noisy, clean):
    S = M.calculate_slope_changes(y)
    J = M.calculate_composite_score(S, M.calculate_lag_error(y, noisy, WINDOW),
                                    M.calculate_average_tracking_error(y, noisy, WINDOW),
                                    M.calculate_false_reversal_penalty(y, clean, WINDOW))
    delay = WINDOW - 1
    m = min(len(y), len(clean) - delay)
    if m < 2:
        raise ValueError("filtered_signal too short")
    yc, cc, nc = y[:m], clean[delay:delay + m], noisy[delay:delay + m]
    corr = float(np.corrcoef(yc, cc)[0, 1]) if np.std(yc) > 0 else 0.0
    corr = corr if np.isfinite(corr) else 0.0
    before, after = np.var(nc - cc), np.var(yc - cc)
    noise_red = max(0.0, (before - after) / before) if before > 0 else 0.0
    if corr < 0.1:
        return 0.0
    return float(0.4 * J + 0.2 / (1.0 + S / 20.0) + 0.2 * max(0.0, corr) + 0.1 * noise_red + 0.1)


def score_signal_with_diag(y, noisy, clean):
    S = float(M.calculate_slope_changes(y))
    L_rec = float(M.calculate_lag_error(y, noisy, WINDOW))
    L_avg = float(M.calculate_average_tracking_error(y, noisy, WINDOW))
    R = float(M.calculate_false_reversal_penalty(y, clean, WINDOW))
    J = float(M.calculate_composite_score(S, L_rec, L_avg, R))
    delay = WINDOW - 1
    m = min(len(y), len(clean) - delay)
    if m < 2:
        raise ValueError("filtered_signal too short")
    yc, cc, nc = y[:m], clean[delay:delay + m], noisy[delay:delay + m]
    corr = float(np.corrcoef(yc, cc)[0, 1]) if np.std(yc) > 0 else 0.0
    corr = corr if np.isfinite(corr) else 0.0
    before, after = np.var(nc - cc), np.var(yc - cc)
    noise_red = max(0.0, (before - after) / before) if before > 0 else 0.0
    diag = (
        f"J={J:.3f}, S={S:.0f}(wiggles), R={R:.0f}(false_rev), "
        f"L_rec={L_rec:.3f}, L_avg={L_avg:.3f}, corr={corr:.3f}, noise_red={noise_red:.3f}"
    )
    if corr < 0.1:
        return 0.0, diag + " [FAIL: corr<0.1]"
    sc = float(0.4 * J + 0.2 / (1.0 + S / 20.0) + 0.2 * max(0.0, corr) + 0.1 * noise_red + 0.1)
    return sc, diag


def _one(program, sig):
    prog = common.load_program(program)
    t0 = time.perf_counter()
    res = prog.run_signal_processing(noisy_signal=sig["noisy"].copy(), window_size=WINDOW)
    dt = time.perf_counter() - t0
    if not isinstance(res, dict) or "filtered_signal" not in res:
        raise ValueError("result must be a dict with 'filtered_signal'")
    y = np.asarray(res["filtered_signal"], dtype=float).ravel()
    if len(y) == 0 or not np.all(np.isfinite(y)):
        raise ValueError("filtered_signal is empty or contains NaN/inf")
    sc, diag = score_signal_with_diag(y, sig["noisy"], sig["clean"])
    return {"score": sc, "program_time": dt, "diag": diag}


def evaluate(program_path, split="train"):
    signals = data.load(split)
    res = common.run_instances(_one, [(program_path, s) for s in signals], TIME_LIMIT, GRACE, common.PARALLEL)
    labels = [f"signal {i} ({data.TYPES[s['type']]})" for i, s in enumerate(signals)]
    metrics, feedback = common.summarize(res, labels)
    return common.to_result(metrics, feedback)


if __name__ == "__main__":
    common.cli(evaluate)
