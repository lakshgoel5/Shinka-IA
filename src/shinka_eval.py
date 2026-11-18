#!/usr/bin/env python3
"""Bridge between ShinkaEvolve's evaluator protocol and problems/<task>/evaluator.py.

ShinkaEvolve launches   python shinka_eval.py --problem <task> --program_path P --results_dir D
and reads D/metrics.json + D/correct.json. This script runs the repository's own
evaluator (train split, same code/time limits as the SkyDiscover runs) and converts
its output. Only programs with correct=true are used by Shinka as parents,
inspirations or "best", so correct := every instance ran (no failure, no timeout).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# problems/ is next to this file (repository), or one/two levels up (submission folder, or beside it).
PROBLEMS_ROOT = next((p for p in (ROOT / "problems", ROOT.parent / "problems", ROOT.parent.parent / "problems") if p.is_dir()), ROOT / "problems")


def _load_evaluator(problem: str):
    path = PROBLEMS_ROOT / problem / "evaluator.py"
    spec = importlib.util.spec_from_file_location(f"_eval_{problem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _split_result(result) -> tuple[dict, str]:
    """Normalise EvaluationResult / dict -> (metrics, feedback text)."""
    if hasattr(result, "metrics"):
        metrics = dict(result.metrics)
        artifacts = dict(getattr(result, "artifacts", None) or {})
    else:
        metrics = dict(result)
        artifacts = {}
    feedback = artifacts.get("feedback") or metrics.pop("feedback", "") or ""
    metrics.pop("feedback", None)
    return metrics, str(feedback)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--problem", required=True)
    parser.add_argument("--program_path", required=True)
    parser.add_argument("--results_dir", required=True)
    args = parser.parse_args()

    out = Path(args.results_dir)
    out.mkdir(parents=True, exist_ok=True)

    score = 0.0
    public: dict = {}
    feedback = ""
    error = None
    try:
        evaluator = _load_evaluator(args.problem)
        metrics, feedback = _split_result(evaluator.evaluate(args.program_path))
        score = float(metrics.get("combined_score", 0.0))
        if not math.isfinite(score):
            score = 0.0
        public = {k: v for k, v in metrics.items() if isinstance(v, (int, float, bool))}
        if public.get("n_failed", 0) or public.get("n_timeout", 0):
            error = (
                f"{public.get('n_failed', 0)} instance(s) failed, "
                f"{public.get('n_timeout', 0)} timed out"
            )
    except Exception:
        error = traceback.format_exc()[-2000:]
        feedback = feedback or error

    correct = error is None
    (out / "metrics.json").write_text(
        json.dumps(
            {
                "combined_score": score,
                "public": public,
                "private": {},
                "text_feedback": feedback,
            }
        )
    )
    (out / "correct.json").write_text(json.dumps({"correct": correct, "error": error}))
    print(f"combined_score={score} correct={correct}", file=sys.stderr)


if __name__ == "__main__":
    main()
