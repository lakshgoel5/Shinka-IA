import sys, importlib.util
from pathlib import Path
import numpy as np
P = Path("/Users/vijaybalajinarasimmabharathi/Desktop/7th-sem/spl. topics in ml/project/starter_kit/col8385_project/problems/signal_processing")
sys.path.insert(0, str(P.parent))
def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m; spec.loader.exec_module(m); return m
data = _load(P / "data.py", "sp_data")
M = _load(P / "metrics.py", "sp_metrics")
W = 20; D = W - 1
def score_parts(y, noisy, clean):
    y = np.asarray(y, float)
    S = M.calculate_slope_changes(y)
    Lr = M.calculate_lag_error(y, noisy, W); La = M.calculate_average_tracking_error(y, noisy, W)
    R = M.calculate_false_reversal_penalty(y, clean, W)
    J = M.calculate_composite_score(S, Lr, La, R)
    m = min(len(y), len(clean) - D)
    yc, cc, nc = y[:m], clean[D:D + m], noisy[D:D + m]
    corr = float(np.corrcoef(yc, cc)[0, 1]) if np.std(yc) > 0 else 0.0
    corr = corr if np.isfinite(corr) else 0.0
    before, after = np.var(nc - cc), np.var(yc - cc)
    nr = max(0.0, (before - after) / before) if before > 0 else 0.0
    total = 0.0 if corr < 0.1 else 0.4 * J + 0.2 / (1 + S / 20) + 0.2 * max(0, corr) + 0.1 * nr + 0.1
    return dict(S=S, Lr=Lr, La=La, R=R, J=J, corr=corr, nr=nr, score=total)
def score_fn(fn, split):
    """fn(noisy)->y (any length). returns mean score and mean parts"""
    sigs = data.load(split); parts = [score_parts(fn(s["noisy"].copy()), s["noisy"], s["clean"]) for s in sigs]
    keys = parts[0].keys()
    return np.mean([p["score"] for p in parts]), {k: float(np.mean([p[k] for p in parts])) for k in keys}, [p["score"] for p in parts], [s["type"] for s in sigs]
