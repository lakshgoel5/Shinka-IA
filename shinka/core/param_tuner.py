"""AST-based numeric literal extraction and log-scale parameter tuning operator.

Experiment 3 (parameter_tuning branch):
At scheduled generations (default [150, 350]), select the top 3 distinct correct
programs in the database, extract their tunable numeric literals via Python's
``ast`` module (excluding array indices, shapes, random seeds, problem-fixed
constants, and numerical tolerances), and run a log-scale coordinate +
diagonal-CMA tuner for ~30-50 evaluations total (default 24 per trigger = 48
total across gens 150 and 350, taken out of the 500-evaluation budget).

All tuning events and parameter trajectories are logged to
``<results_dir>/parameter_tuning.jsonl``.
"""

from __future__ import annotations

import ast
import json
import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

logger = logging.getLogger(__name__)

EVOLVE_START_RE = re.compile(r"#[ \t]*EVOLVE-BLOCK-START")
EVOLVE_END_RE = re.compile(r"#[ \t]*EVOLVE-BLOCK-END")

# Functions whose arguments are seeds, shapes, indices, or combinatorial sizes
EXCLUDED_CALL_NAMES = {
    "seed",
    "randomstate",
    "default_rng",
    "zeros",
    "ones",
    "empty",
    "full",
    "eye",
    "identity",
    "reshape",
    "resize",
    "arange",
    "range",
    "len",
    "combinations",
    "permutations",
    "product",
    "randint",
    "choice",
    "clip",
    "subplot",
    "figure",
    "set_num_partitions",
}

# Variable / keyword names that represent problem invariants, shapes, or seeds
EXCLUDED_TARGET_NAMES = {
    "n",
    "n_circles",
    "num_circles",
    "n_points",
    "num_points",
    "num_partitions",
    "gpu_num",
    "gpu_mem_size",
    "max_perimeter",
    "perimeter",
    "window_size",
    "seed",
    "random_seed",
    "random_state",
    "rng_seed",
    "tol",
    "tolerance",
    "eps",
    "epsilon",
    "benchmark",
    "time_limit",
}

# Variable / keyword names that are high-priority hyperparameters
HIGH_PRIORITY_NAMES = {
    "temp",
    "initial_temp",
    "final_temp",
    "t_init",
    "t_min",
    "T",
    "T0",
    "cooling",
    "cooling_rate",
    "alpha",
    "beta",
    "gamma",
    "delta",
    "sigma",
    "step",
    "step_size",
    "lr",
    "learning_rate",
    "weight",
    "penalty",
    "penalty_weight",
    "max_iter",
    "n_iter",
    "iterations",
    "max_stagnation",
    "patience",
    "restarts",
    "n_restarts",
    "num_restarts",
    "popsize",
    "mutation",
    "recombination",
    "smoothness",
    "variance",
    "threshold",
    "scale",
    "radius",
    "perturbation",
}

# Problem-fixed magic numbers that should never be tuned
PROBLEM_INVARIANT_NUMBERS = {
    11,
    21,
    80,
    90,
    180,
    360,
    1e6,
    1e9,
    1e-6,
    1e-7,
    1e-8,
    1e-9,
    1e-10,
    1e-12,
    1e-15,
}


@dataclass
class TunableLiteral:
    """One tunable numeric literal located in the program source code."""

    idx: int
    value: Union[int, float]
    is_int: bool
    start_offset: int
    end_offset: int
    lineno: int
    context_name: str
    priority: int  # higher = more likely to be a meaningful hyperparameter
    original_text: str


def _line_col_to_offset(line_starts: List[int], lineno: int, col_offset: int) -> int:
    return line_starts[lineno - 1] + col_offset


def _build_line_starts(code: str) -> List[int]:
    starts = [0]
    for i, ch in enumerate(code):
        if ch == "\n":
            starts.append(i + 1)
    return starts


def _evolve_block_char_range(code: str) -> Tuple[int, int]:
    """Return (start_char, end_char) of the EVOLVE-BLOCK interior, or full file."""
    m_start = EVOLVE_START_RE.search(code)
    m_end = EVOLVE_END_RE.search(code)
    if m_start and m_end and m_start.end() < m_end.start():
        return m_start.end(), m_end.start()
    return 0, len(code)


def _get_call_func_name(call_node: ast.Call) -> str:
    func = call_node.func
    if isinstance(func, ast.Name):
        return func.id.lower()
    if isinstance(func, ast.Attribute):
        return func.attr.lower()
    return ""


def extract_tunable_literals(
    code: str,
    max_params: int = 12,
) -> List[TunableLiteral]:
    """Extract tunable numeric literals from ``code`` using AST analysis.

    Excludes:
    - Anything outside EVOLVE-BLOCK-START ... EVOLVE-BLOCK-END
    - Booleans, complex numbers, strings
    - Array indices and slices (`a[0]`, `a[:, 2]`, `a[1:-1]`)
    - Shape tuples and arguments to `zeros`, `ones`, `reshape`, `range`, `seed`, etc.
    - Assignments/keywords for seeds, tolerances, or problem invariants (11, 21, 80)
    - Very small tolerances (`<= 1e-5`) or huge sentinel values (`>= 1e5`)
    - Trivial structural integers (`0`, `1`, `2`, `3`) unless explicitly named as a hyperparameter
    """
    if not code:
        return []

    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []

    parent_map: Dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parent_map[child] = parent

    line_starts = _build_line_starts(code)
    eb_start, eb_end = _evolve_block_char_range(code)

    candidates: List[TunableLiteral] = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.Constant):
            continue
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            continue
        if not (
            hasattr(node, "lineno")
            and hasattr(node, "col_offset")
            and hasattr(node, "end_lineno")
            and hasattr(node, "end_col_offset")
            and node.end_lineno is not None
            and node.end_col_offset is not None
        ):
            continue

        val = node.value
        is_int = isinstance(val, int) and not isinstance(val, bool)
        fval = float(val)

        if not math.isfinite(fval) or fval <= 0.0:
            # Skip 0 and negative literals (unary minus is a parent UnaryOp; positive magnitude is tuned)
            continue

        # Skip if parent is UnaryOp USub (negative numbers are usually bounds/offsets/axes)
        parent = parent_map.get(node)
        if isinstance(parent, ast.UnaryOp) and isinstance(parent.op, ast.USub):
            continue

        start_off = _line_col_to_offset(line_starts, node.lineno, node.col_offset)
        end_off = _line_col_to_offset(line_starts, node.end_lineno, node.end_col_offset)
        if start_off < eb_start or end_off > eb_end:
            continue

        orig_text = code[start_off:end_off]

        # Skip scientific notation tolerances / sentinels and problem invariants
        if fval in PROBLEM_INVARIANT_NUMBERS or fval <= 1e-4 or fval >= 1e5:
            continue

        # Walk ancestors to check context
        anc = parent
        excluded = False
        context_name = ""
        priority = 1

        while anc is not None:
            # 1. Never tune inside a Subscript slice/index: x[0], x[:, 2]
            if isinstance(anc, ast.Subscript):
                # Check if node is inside anc.slice
                curr = node
                while curr is not None and curr is not anc:
                    if curr is anc.slice:
                        excluded = True
                        break
                    curr = parent_map.get(curr)
                if excluded:
                    break

            # 2. Check function calls
            if isinstance(anc, ast.Call):
                fname = _get_call_func_name(anc)
                if fname in EXCLUDED_CALL_NAMES:
                    excluded = True
                    break
                if fname == "linspace":
                    # In np.linspace(start, stop, num), the 3rd positional arg is count, first 2 are bounds
                    if len(anc.args) >= 3 and node is anc.args[2]:
                        excluded = True
                        break
                if fname in ("normal", "uniform", "clip", "minimize", "savgol_filter"):
                    priority = max(priority, 3)
                    if not context_name:
                        context_name = fname

            # 3. Check keyword argument name: foo(cooling_rate=0.999) or foo(seed=42)
            if isinstance(anc, ast.keyword) and anc.arg:
                kname = anc.arg.lower()
                if kname in EXCLUDED_TARGET_NAMES or "seed" in kname or "tol" in kname:
                    excluded = True
                    break
                if not context_name:
                    context_name = kname
                if kname in HIGH_PRIORITY_NAMES or any(h in kname for h in HIGH_PRIORITY_NAMES):
                    priority = max(priority, 5)
                else:
                    priority = max(priority, 3)

            # 4. Check function default arguments: def sim(max_iter=20000, initial_temp=0.2)
            if isinstance(anc, ast.FunctionDef):
                defaults = list(anc.args.defaults)
                if node in defaults:
                    idx_from_end = len( defaults ) - defaults.index(node)
                    arg_idx = len(anc.args.args) - idx_from_end
                    if 0 <= arg_idx < len(anc.args.args):
                        aname = anc.args.args[arg_idx].arg.lower()
                        if aname in EXCLUDED_TARGET_NAMES or "seed" in aname or "tol" in aname:
                            excluded = True
                            break
                        context_name = f"{anc.name}.{aname}"
                        priority = max(priority, 5)

            # 5. Check assignment targets: cooling_rate = 0.999
            if isinstance(anc, ast.Assign):
                target_names: List[str] = []
                for t in anc.targets:
                    if isinstance(t, ast.Name):
                        target_names.append(t.id.lower())
                    elif isinstance(t, ast.Attribute):
                        target_names.append(t.attr.lower())
                for tname in target_names:
                    if tname in EXCLUDED_TARGET_NAMES or "seed" in tname or "tol" in tname:
                        excluded = True
                        break
                    if not context_name:
                        context_name = tname
                    if tname in HIGH_PRIORITY_NAMES or any(h in tname for h in HIGH_PRIORITY_NAMES):
                        priority = max(priority, 5)
                    else:
                        priority = max(priority, 3)
                if excluded:
                    break

            # 6. Check comparisons: if smoothness > 0.7:
            if isinstance(anc, ast.Compare):
                for comp_child in ast.walk(anc.left):
                    if isinstance(comp_child, ast.Name):
                        cname = comp_child.id.lower()
                        if cname in EXCLUDED_TARGET_NAMES:
                            excluded = True
                            break
                        if not context_name:
                            context_name = f"cmp_{cname}"
                        priority = max(priority, 4)
                if excluded:
                    break

            # 7. Binary operations (e.g. x ** 2 or i % 2): skip exponents and modulo divisors
            if isinstance(parent, ast.BinOp):
                if isinstance(parent.op, (ast.Pow, ast.Mod, ast.FloorDiv, ast.BitAnd, ast.BitOr, ast.LShift, ast.RShift)):
                    if node is parent.right:
                        excluded = True
                        break

            anc = parent_map.get(anc)

        if excluded:
            continue

        # Filter out trivial integers and exact geometric/complement constants
        if is_int:
            # Only tune integers if they look like iteration counts / grid / stagnation caps (>= 5)
            # and have a named assignment/default context
            if val < 5 or priority < 3:
                continue
        else:
            # Never tune 1.0 when used in 1.0 - x or 1.0 / x or 1.0 + x
            if fval == 1.0 and isinstance(parent, ast.BinOp):
                continue
            # Float literal: skip exact 0.5, 1.0, 2.0 unless it is a standalone hyperparameter default/kwarg
            if fval in (0.5, 1.0, 2.0) and not isinstance(
                parent, (ast.keyword, ast.FunctionDef)
            ):
                continue
            priority = max(priority, 2)

        candidates.append(
            TunableLiteral(
                idx=len(candidates),
                value=val,
                is_int=is_int,
                start_offset=start_off,
                end_offset=end_off,
                lineno=node.lineno,
                context_name=context_name or f"line_{node.lineno}",
                priority=priority,
                original_text=orig_text,
            )
        )

    # Sort by priority descending, then prefer floats over ints, then earlier line numbers
    candidates.sort(
        key=lambda c: (c.priority, 0 if c.is_int else 1, -c.lineno),
        reverse=True,
    )
    selected = candidates[:max_params]
    # Re-index in source order so offset replacement is trivial
    selected.sort(key=lambda c: c.start_offset)
    for i, c in enumerate(selected):
        c.idx = i
    return selected


def transform_log_scale(
    lit: TunableLiteral,
    z: float,
) -> Union[int, float]:
    """Map a log-scale perturbation ``z`` (where ``z = 0`` is the original value)
    to a new numeric literal value.

    - For values near 1 from below (e.g. `cooling_rate = 0.999` in `[0.85, 1.0)`),
      tunes the gap `1 - v` on a log scale: `1 - (1 - v0) * exp(z)`, keeping `v in (0.5, 0.999999)`.
    - For other positive floats, `v = v0 * exp(z)`.
    - For integers, rounds `v0 * exp(z)` to int >= 2, ensuring a non-zero change when `|z| >= 0.15`.
    """
    v0 = float(lit.value)
    z_clipped = float(np.clip(z, -1.25, 1.25))

    if not lit.is_int and 0.85 <= v0 < 1.0:
        gap0 = 1.0 - v0
        new_gap = gap0 * math.exp(z_clipped)
        new_val = 1.0 - new_gap
        return float(np.clip(new_val, 0.5, 0.999999))

    raw_new = v0 * math.exp(z_clipped)
    if lit.is_int:
        ival = max(2, int(round(raw_new)))
        if ival == lit.value and abs(z_clipped) >= 0.15:
            ival = max(2, int(lit.value) + (1 if z_clipped > 0 else -1))
        return ival

    # If original value was a probability/weight in (0, 1) and context suggests bounded weight
    if 0.0 < v0 < 0.85 and any(
        k in lit.context_name for k in ("prob", "rate", "smooth", "ratio", "alpha", "weight")
    ):
        return float(np.clip(raw_new, 1e-4, 0.9999))

    return float(raw_new)


def format_literal_value(lit: TunableLiteral, new_val: Union[int, float]) -> str:
    """Format a tuned numeric value cleanly as a Python literal."""
    if lit.is_int:
        return str(int(round(new_val)))
    fval = float(new_val)
    if abs(fval) < 1e-2 or abs(fval) >= 1e4:
        return f"{fval:.5g}"
    return f"{fval:.6g}" if "." in f"{fval:.6g}" or "e" in f"{fval:.6g}" else f"{fval:.6g}.0"


def render_tuned_code(
    original_code: str,
    literals: List[TunableLiteral],
    z_vec: np.ndarray,
) -> Tuple[str, Dict[str, Any]]:
    """Replace ``literals`` in ``original_code`` using log-scale vector ``z_vec``.

    Returns ``(new_code, param_changes_dict)``.
    """
    if not literals:
        return original_code, {}

    # Replace from back to front so character offsets stay valid
    out = original_code
    changes: Dict[str, Any] = {}
    for lit, z in sorted(
        zip(literals, z_vec), key=lambda pair: pair[0].start_offset, reverse=True
    ):
        new_val = transform_log_scale(lit, float(z))
        formatted = format_literal_value(lit, new_val)
        out = out[: lit.start_offset] + formatted + out[lit.end_offset :]
        changes[f"{lit.context_name}@L{lit.lineno}"] = {
            "old": lit.value,
            "new": int(new_val) if lit.is_int else round(float(new_val), 6),
            "z": round(float(z), 4),
        }

    return out, changes


class LogScaleParamOptimizer:
    """Ask-tell optimizer combining coordinate line probes with diagonal CMA-ES
    on log-scale parameter perturbations ``z in R^D``."""

    def __init__(
        self,
        dim: int,
        budget: int,
        sigma0: float = 0.25,
        seed: int = 42,
    ):
        self.dim = dim
        self.budget = max(1, budget)
        self.sigma = sigma0
        self.rng = np.random.default_rng(seed)

        self.mean = np.zeros(dim, dtype=float)
        self.diag_cov = np.ones(dim, dtype=float)
        self.best_z = np.zeros(dim, dtype=float)
        self.best_score: float = -float("inf")
        self.step_idx = 0
        self.history: List[Tuple[np.ndarray, float]] = []

    def set_baseline(self, score: float) -> None:
        self.best_score = float(score)
        self.history.append((np.zeros(self.dim, dtype=float), float(score)))

    def ask(self) -> Tuple[np.ndarray, str]:
        """Propose the next log-scale perturbation vector ``z`` and a strategy tag."""
        k = self.step_idx
        self.step_idx += 1

        if self.dim == 0:
            return np.zeros(0, dtype=float), "noop"

        # Phase 1: Coordinate probes on the top parameters (up to half the budget)
        coord_steps = min(self.dim, max(2, self.budget // 2))
        if k < coord_steps:
            z = self.best_z.copy()
            direction = 1.0 if (k % 2 == 0) else -1.0
            # Probe parameter k with a log-step of ~25%
            z[k % self.dim] += direction * self.sigma
            return np.clip(z, -1.25, 1.25), f"coord_d{k % self.dim}"

        # Phase 2: Diagonal CMA / adaptive log-normal sampling around current best/mean
        std = self.sigma * np.sqrt(self.diag_cov)
        center = 0.7 * self.best_z + 0.3 * self.mean
        z = center + self.rng.normal(0.0, 1.0, size=self.dim) * std
        return np.clip(z, -1.25, 1.25), "diag_cma"

    def tell(self, z: np.ndarray, score: float, correct: bool) -> bool:
        """Record evaluation outcome; returns True if a new best for this program was found."""
        if not correct or not math.isfinite(score):
            # Shrink step size slightly on invalid/crashing perturbation
            self.sigma = max(0.05, self.sigma * 0.92)
            return False

        fscore = float(score)
        self.history.append((z.copy(), fscore))
        improved = fscore > self.best_score + 1e-12

        if improved:
            delta = z - self.best_z
            self.best_score = fscore
            self.best_z = z.copy()
            # Move mean and adapt diagonal covariance toward successful step
            self.mean = 0.6 * self.mean + 0.4 * z
            self.diag_cov = np.clip(
                0.8 * self.diag_cov + 0.2 * (delta**2 / max(1e-4, self.sigma**2) + 0.1),
                0.1,
                4.0,
            )
            self.sigma = min(0.6, self.sigma * 1.08)
        else:
            # Update mean from top quartile of history if enough samples exist
            if len(self.history) >= 4:
                sorted_h = sorted(self.history, key=lambda item: item[1], reverse=True)
                mu = max(2, len(sorted_h) // 3)
                weights = np.array([math.log(mu + 0.5) - math.log(i + 1) for i in range(mu)])
                weights /= weights.sum()
                self.mean = sum(w * sorted_h[i][0] for i, w in enumerate(weights))
            self.sigma = max(0.06, self.sigma * 0.96)

        return improved


def log_param_tuning_event(
    results_dir: Union[str, Path], payload: Dict[str, Any]
) -> None:
    """Append one JSON record to <results_dir>/parameter_tuning.jsonl."""
    try:
        out_path = Path(results_dir) / "parameter_tuning.jsonl"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("a", encoding="=" if False else "utf-8") as f:
            f.write(json.dumps(payload, default=str) + "\n")
    except Exception:
        logger.debug("Could not write parameter_tuning.jsonl", exc_info=True)
