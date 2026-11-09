"""Shared helpers for the problem evaluators.

Each instance runs in its own forked process: the program is imported there, the
heuristic call is timed there, and the process (with anything it started) is
killed if it has not reported back within limit + grace seconds. A timed-out,
crashed or infeasible instance scores 0; a problem's score is the mean over its
instances. This is the same rule the leaderboard uses.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing as mp
import multiprocessing.connection as mp_connection
import os
import signal
import sys
import time
import traceback
from pathlib import Path

MIN_SCORE = 0.0
PARALLEL = int(os.environ.get("EVAL_PARALLEL", "4"))  # instances at once; keep <= free CPU cores


def load_program(path, name="program"):
    """Import a candidate program file as a fresh module."""
    path = Path(path).resolve()
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses and pickling look the module up here
    spec.loader.exec_module(mod)
    return mod


def _die_with_parent():
    """Linux: SIGKILL this child if the evaluating process dies, even by SIGKILL,
    so a killed evaluation never leaves a hung heuristic running."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
    except Exception:  # noqa: BLE001 - not Linux / no libc: the finally-cleanup still applies
        pass


def _spawn(ctx, fn, args):
    reader, writer = ctx.Pipe(duplex=False)

    def target():
        os.setpgrp()  # own process group, so killpg also reaps anything it spawns
        _die_with_parent()
        try:
            writer.send(("ok", fn(*args)))
        except BaseException as e:  # noqa: BLE001 - student code can raise anything
            tb = traceback.format_exc(limit=3)[-400:]
            writer.send(("error", f"{type(e).__name__}: {e} | {tb}"))
        finally:
            writer.close()

    p = ctx.Process(target=target, daemon=True)
    p.start()
    writer.close()
    return p, reader


def _kill(p):
    if p.is_alive():
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            p.kill()
    p.join(5)


def _finish(status, payload, wall, limit, grace):
    if status == "timeout":
        return {"status": "timeout", "score": MIN_SCORE, "program_time": wall,
                "error": f"no result within {limit}s (+{grace}s grace); process killed", "diag": None}
    if status == "error":
        return {"status": "error", "score": MIN_SCORE, "program_time": None, "error": payload, "diag": None}
    pt = float(payload.get("program_time") or 0.0)
    if pt > limit:
        return {"status": "timeout", "score": MIN_SCORE, "program_time": pt,
                "error": f"program took {pt:.2f}s > {limit}s", "diag": None}
    score = float(payload["score"])
    if score != score or score < 0:  # NaN or negative -> failure
        return {"status": "error", "score": MIN_SCORE, "program_time": pt, "error": f"bad score {score}", "diag": None}
    return {"status": "ok", "score": score, "program_time": pt, "error": None, "diag": payload.get("diag")}


def run_instances(fn, args_list, limit: float, grace: float, parallel: int = 1) -> list:
    """Run fn(*args) for every args in args_list, each in its own forked child,
    at most `parallel` at a time (keep parallel <= free CPU cores so the
    per-instance timing stays fair).

    fn must return {"score": float >= 0, "program_time": seconds}. Returns one
    {"status": ok|timeout|error, "score", "program_time", "error"} per instance,
    in input order.
    """
    ctx = mp.get_context("fork")
    out = [None] * len(args_list)
    pending = list(enumerate(args_list))
    running = {}  # reader -> (index, process, start time)
    try:
        _loop(ctx, fn, pending, running, out, limit, grace, parallel)
    finally:
        # Interrupted (outer timeout, SIGTERM, ...): never leave children behind.
        for r, (_, p, _) in list(running.items()):
            r.close()
            _kill(p)
    return out


def _loop(ctx, fn, pending, running, out, limit, grace, parallel):
    while pending or running:
        while pending and len(running) < max(1, parallel):
            i, args = pending.pop(0)
            p, r = _spawn(ctx, fn, args)
            running[r] = (i, p, time.monotonic())
        now = time.monotonic()
        next_deadline = min(t0 + limit + grace for (_, _, t0) in running.values())
        for r in mp_connection.wait(list(running), timeout=max(0.0, next_deadline - now)):
            i, p, t0 = running.pop(r)
            try:
                status, payload = r.recv()
            except EOFError:
                status, payload = "error", "process died before reporting (killed / segfault / os._exit)"
            r.close()
            _kill(p)
            out[i] = _finish(status, payload, time.monotonic() - t0, limit, grace)
        now = time.monotonic()
        for r, (i, p, t0) in list(running.items()):
            if now - t0 >= limit + grace:
                running.pop(r)
                r.close()
                _kill(p)
                out[i] = _finish("timeout", None, now - t0, limit, grace)


def run_instance(fn, args, limit: float, grace: float) -> dict:
    return run_instances(fn, [args], limit, grace, 1)[0]




def summarize(results: list[dict], labels: list[str] | None = None, **extra):
    """Mean per-instance score plus counts and a short per-instance feedback text."""
    n = len(results)
    labels = labels or [str(i) for i in range(n)]
    metrics = {
        "combined_score": sum(r["score"] for r in results) / max(n, 1),
        "n_instances": float(n),
        "n_failed": float(sum(r["status"] != "ok" for r in results)),
        "n_timeout": float(sum(r["status"] == "timeout" for r in results)),
        **extra,
    }
    lines = [
        f"{lab}: {r['status']}, score={r['score']:.6g}"
        + (f" [{r['diag']}]" if r.get("status") == "ok" and r.get("diag") else "")
        + ("" if r["status"] == "ok" else f" ({str(r['error']).split(' | ')[0][:220]})")
        for lab, r in zip(labels, results)
    ]
    return metrics, "Per-instance results:\n" + "\n".join(lines)


def to_result(metrics: dict, feedback: str):
    """EvaluationResult (metrics + feedback for the LLM) under SkyDiscover, else a plain dict."""
    try:
        from skydiscover.optimize.evaluation.evaluation_result import EvaluationResult
        return EvaluationResult(metrics=metrics, artifacts={"feedback": feedback})
    except ImportError:
        return {**metrics, "feedback": feedback}


def cli(evaluate):
    """python problems/<name>/evaluator.py <program> [--split train|val]"""
    ap = argparse.ArgumentParser()
    ap.add_argument("program")
    ap.add_argument("--split", default="train", choices=["train", "val"])
    a = ap.parse_args()
    r = evaluate(a.program, split=a.split)
    if not isinstance(r, dict):
        r = {**r.metrics, **r.artifacts}
    fb = r.pop("feedback", "")
    print(json.dumps(r, indent=2, default=str))
    if fb:
        print(fb if len(fb) < 4000 else fb[:4000] + "\n...")
