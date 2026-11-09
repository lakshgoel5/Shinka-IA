"""Family-forcing rewrite operator and `# FAMILY:` tagging for ShinkaEvolve.

Experiment 2 (forcing_rewrite branch):
1. Free `# FAMILY: <family_name>` tagging on every program (no extra LLM call):
   - Every prompt format (`diff`, `full`, `cross`, `fix`, `family_rewrite`)
     instructs the model to include `# FAMILY: <algorithmic_family_name>` as the
     first line inside `EVOLVE-BLOCK-START`.
   - If the model omits `# FAMILY:` in its edit/rewrite, we infer a concise
     family tag from the program's code / `<NAME>` / parent family and inject
     `# FAMILY: <tag>` automatically at the start of `EVOLVE-BLOCK-START` so
     every stored program starts with `# FAMILY: ...`.
2. Family-forcing rewrite operator (`patch_type = "family_rewrite"`, ~15% of calls):
   - Summarizes all algorithmic families tried so far in the database and their
     best scores (`families tried and their best scores: ...`), plus the
     incumbent/parent family.
   - Instructs the model to perform a full rewrite using a genuinely DIFFERENT
     algorithmic family from the incumbent and already-saturated families, and
     to declare the new family on the first line `# FAMILY: <new_family_name>`.
   - Strips conflicting `SEARCH/REPLACE only` instructions from the task system
     prompt when running full-rewrite operators (`full`, `cross`,
     `family_rewrite`) and repairs unclosed ```` ```python ```` fences ending
     with `</CODE>` so full rewrites do not get rejected on fence formatting.

All `family_rewrite` calls and family transitions are logged to
``<results_dir>/forcing_rewrite.jsonl``.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

logger = logging.getLogger(__name__)

FAMILY_COMMENT_RE = re.compile(
    r"^\s*#\s*FAMILY\s*:\s*([^\r\n]+)", re.IGNORECASE | re.MULTILINE
)
EVOLVE_START_LINE_RE = re.compile(r"(^[ \t]*#[ \t]*EVOLVE-BLOCK-START[^\r\n]*\r?\n?)", re.MULTILINE)


FAMILY_TAG_INSTRUCTION_DIFF = """
* Maintain a `# FAMILY: <snake_case_algorithm_family>` comment as the first line right after `EVOLVE-BLOCK-START` naming the core algorithmic family of the program (e.g., `# FAMILY: slsqp_multistart`, `# FAMILY: simulated_annealing`, `# FAMILY: savitzky_golay_adaptive`). Update it if your edit changes the core algorithm family.
""".rstrip()

FAMILY_TAG_INSTRUCTION_FULL = """
* The VERY FIRST line inside `EVOLVE-BLOCK-START` MUST be `# FAMILY: <snake_case_algorithm_family>` naming the core algorithmic family of your program (e.g., `# FAMILY: slsqp_multistart`, `# FAMILY: annealed_penalty_lbfgs`, `# FAMILY: steiner_tree_multicast`).
""".rstrip()


FAMILY_REWRITE_SYS_FORMAT = """
You are executing a **FAMILY-FORCING REWRITE** operator.
Your goal is to escape the current local optimum by rewriting the program using a **fundamentally different algorithmic family (paradigm)** from the incumbent program.

Ignore any conflicting "SEARCH/REPLACE only" instructions above: for this operator you MUST provide the complete rewritten program using `<NAME>`, `<DESCRIPTION>`, and `<CODE>`:

<NAME>
A shortened snake_case name summarizing the new algorithm family and approach.
</NAME>

<DESCRIPTION>
1. State the incumbent's algorithmic family and why it may be plateauing.
2. State the NEW algorithmic family you are implementing (which MUST be distinct from the incumbent's family) and explain why it can achieve a higher score.
</DESCRIPTION>

<CODE>
```{language}
# EVOLVE-BLOCK-START
# FAMILY: <new_snake_case_algorithm_family>
# The complete new rewritten program here.
# EVOLVE-BLOCK-END
```
</CODE>

Critical rules:
* The VERY FIRST line right after `# EVOLVE-BLOCK-START` MUST be `# FAMILY: <new_snake_case_algorithm_family>` declaring your new algorithmic paradigm.
* Choose an algorithmic family that is genuinely DIFFERENT from the current program's family (`{incumbent_family}`). Do NOT merely tune hyperparameters or make small local tweaks to `{incumbent_family}`.
* Keep the markers `EVOLVE-BLOCK-START` and `EVOLVE-BLOCK-END` in the code, and do not change any read-only code outside those markers.
* Preserve the exact entry-point function signature and return format expected by the evaluator.
* Always validate/repair the output before returning and wrap risky steps in `try/except` with a valid fallback so the program is guaranteed to score > 0.
* Close your code block with ``` followed by `</CODE>`.
""".rstrip()


FAMILY_REWRITE_ITER_MSG = """# Current Incumbent / Parent Program (Family: `{incumbent_family}`)

Here is the current program (using family `{incumbent_family}`):

```{language}
{code_content}
```

Performance metrics of the current program:
{performance_metrics}{text_feedback_section}

# Algorithmic Families Tried So Far
{families_summary_table}

# Task: Rewrite Using a DIFFERENT Algorithmic Family

Rewrite the program using a **different algorithmic family from the incumbent (`{incumbent_family}`)**.
- Families tried and their best scores: {families_inline_summary}
- Do NOT reuse `{incumbent_family}`. Pick a distinct mathematical formulation, optimization solver, search metaheuristic, constructive paradigm, or signal/graph decomposition that has NOT been tried yet (or that approaches the problem with a genuinely different mechanism).
- Start the code inside `# EVOLVE-BLOCK-START` with `# FAMILY: <your_new_family_name>`.
- Provide the complete rewritten program inside `<CODE>` ```{language} ... ``` `</CODE>`.
""".rstrip()


def strip_reply_format_instructions(task_sys_msg: Optional[str]) -> str:
    """Remove the 'HOW TO REPLY (SEARCH/REPLACE only)' tail from task prompts
    when running full-rewrite operators (`full`, `cross`, `family_rewrite`), so
    the model does not receive contradictory format instructions."""
    if not task_sys_msg:
        return ""
    marker = "HOW TO REPLY"
    idx = task_sys_msg.find(marker)
    if idx != -1:
        return task_sys_msg[:idx].rstrip()
    return task_sys_msg.rstrip()


def normalize_family_name(raw: Optional[str]) -> str:
    """Normalize a family label into a concise snake_case identifier."""
    if not raw:
        return ""
    # Take only the first phrase before punctuation/parentheses/dashes
    head = re.split(r"[\(\)\[\];—–\-\n\r]", str(raw))[0].strip()
    cleaned = re.sub(r"[^a-z0-9]+", "_", head.lower()).strip("_")
    tokens = [t for t in cleaned.split("_") if t]
    if not tokens:
        return ""
    return "_".join(tokens[:5])


def extract_family_comment(code: Optional[str]) -> Optional[str]:
    """Extract `# FAMILY: ...` from program code if present."""
    if not code:
        return None
    m = FAMILY_COMMENT_RE.search(code)
    if not m:
        return None
    fam = normalize_family_name(m.group(1))
    return fam or None


def infer_family_from_code_or_meta(
    code: Optional[str],
    patch_name: Optional[str] = None,
    parent_family: Optional[str] = None,
    is_seed: bool = False,
) -> str:
    """Heuristic fallback to infer a `# FAMILY:` tag without an extra LLM call
    when the code does not already have an explicit `# FAMILY:` comment."""
    explicit = extract_family_comment(code)
    if explicit:
        return explicit

    if is_seed:
        c = (code or "").lower()
        if "circle_packing21" in c:
            return "zero_radii_seed"
        if "heilbronn_triangle11" in c:
            return "origin_points_seed"
        if "compute_model_placement" in c:
            return "single_pass_greedy_kvpr"
        if "dijkstra_path" in c:
            return "independent_dijkstra_shortest_path"
        if "enhanced_filter_with_trend_preservation" in c:
            return "exponential_weighted_moving_average"
        return "baseline_seed"

    # If the LLM provided a descriptive <NAME> tag, derive the family from it
    norm_patch = normalize_family_name(patch_name)
    generic_names = {
        "initial_program",
        "improved_program",
        "rewrite",
        "full_rewrite",
        "diff_edit",
        "crossover",
        "fix_program",
        "none",
    }
    if norm_patch and norm_patch not in generic_names:
        return norm_patch

    # Otherwise inspect keywords in the code
    c = (code or "").lower()
    if "basinhopping" in c:
        return "basin_hopping"
    if "differential_evolution" in c:
        return "differential_evolution"
    if "dual_annealing" in c:
        return "dual_annealing"
    if "slsqp" in c:
        return "slsqp_constrained_opt"
    if "l-bfgs-b" in c or "lbfgs" in c:
        return "lbfgs_quasi_newton"
    if "trust-constr" in c:
        return "trust_region_constrained"
    if "nelder-mead" in c or "powell" in c:
        return "simplex_powell_search"
    if "linprog" in c or "milp" in c:
        return "linear_programming_relaxation"
    if "savgol_filter" in c:
        return "savitzky_golay_filter"
    if "kalman" in c:
        return "kalman_state_space_filter"
    if "butter" in c or "filtfilt" in c:
        return "zero_phase_butterworth_filter"
    if "steiner" in c or "minimum_spanning_tree" in c:
        return "steiner_tree_overlay"

    if parent_family:
        return parent_family
    return "custom_heuristic"


def ensure_family_comment_in_code(
    code: str,
    patch_name: Optional[str] = None,
    parent_family: Optional[str] = None,
    is_seed: bool = False,
) -> Tuple[str, str]:
    """Ensure ``code`` starts its evolve block (or file) with ``# FAMILY: <tag>``.

    Returns ``(updated_code, family_name)``.
    """
    if not code:
        fam = infer_family_from_code_or_meta(
            code, patch_name=patch_name, parent_family=parent_family, is_seed=is_seed
        )
        return f"# FAMILY: {fam}\n", fam

    existing = extract_family_comment(code)
    if existing:
        return code, existing

    fam = infer_family_from_code_or_meta(
        code, patch_name=patch_name, parent_family=parent_family, is_seed=is_seed
    )
    comment_line = f"# FAMILY: {fam}\n"

    m = EVOLVE_START_LINE_RE.search(code)
    if m:
        insert_pos = m.end()
        prefix = code[:insert_pos]
        if not prefix.endswith("\n"):
            prefix += "\n"
        updated = prefix + comment_line + code[insert_pos:]
    else:
        updated = comment_line + code

    return updated, fam


def summarize_tried_families(
    programs: Iterable[Any],
    max_families: int = 12,
) -> Tuple[List[Dict[str, Any]], str, str]:
    """Aggregate all tried algorithmic families and their best scores.

    Returns:
        - ``stats_list``: list of dicts sorted by best_score descending
        - ``table_str``: multi-line markdown bullet summary for the prompt
        - ``inline_str``: compact single-line summary (`fam1 (best: 0.85, n=4), ...`)
    """
    by_family: Dict[str, Dict[str, Any]] = {}
    for p in programs:
        code = getattr(p, "code", None) if not isinstance(p, dict) else p.get("code")
        meta = (
            getattr(p, "metadata", None)
            if not isinstance(p, dict)
            else p.get("metadata")
        ) or {}
        if isinstance(meta, str):
            try:
                meta = json.loads(meta)
            except Exception:
                meta = {}
        correct = bool(
            getattr(p, "correct", False)
            if not isinstance(p, dict)
            else p.get("correct", False)
        )
        score = (
            getattr(p, "combined_score", None)
            if not isinstance(p, dict)
            else p.get("combined_score", None)
        )
        gen = (
            getattr(p, "generation", 0)
            if not isinstance(p, dict)
            else p.get("generation", 0)
        )

        fam = (
            meta.get("family")
            or extract_family_comment(code)
            or infer_family_from_code_or_meta(
                code,
                patch_name=meta.get("patch_name"),
                is_seed=(gen == 0),
            )
        )
        fam = normalize_family_name(fam) or "unknown_family"

        entry = by_family.setdefault(
            fam,
            {
                "family": fam,
                "count": 0,
                "correct_count": 0,
                "best_score": None,
                "first_gen": gen,
            },
        )
        entry["count"] += 1
        entry["first_gen"] = min(entry["first_gen"], gen)
        if correct and score is not None:
            entry["correct_count"] += 1
            fscore = float(score)
            if entry["best_score"] is None or fscore > entry["best_score"]:
                entry["best_score"] = fscore

    stats_list = sorted(
        by_family.values(),
        key=lambda d: (
            d["best_score"] if d["best_score"] is not None else -float("inf"),
            d["correct_count"],
            d["count"],
        ),
        reverse=True,
    )

    shown = stats_list[:max_families]
    if not shown:
        return [], "- None recorded yet.", "none yet"

    lines = []
    inline_parts = []
    for d in shown:
        b_str = f"{d['best_score']:.4f}" if d["best_score"] is not None else "0.0000 (invalid)"
        lines.append(
            f"- `{d['family']}`: best score = {b_str} "
            f"({d['correct_count']}/{d['count']} valid programs)"
        )
        inline_parts.append(f"{d['family']} (best: {b_str}, n={d['count']})")

    return stats_list, "\n".join(lines), "; ".join(inline_parts)


def normalize_full_rewrite_response(
    response_text: str,
    language: str = "python",
) -> str:
    """Repair common Qwen3-Coder-30B fence omissions on full rewrites.

    In failure_modes.md, 323 of 449 rejected full rewrites opened ```python,
    wrote the program, and closed with </CODE> without the closing ```.
    """
    if not response_text:
        return response_text

    fence_open = f"```{language}"
    if fence_open in response_text:
        after_open = response_text.split(fence_open, 1)[1]
        if "```" not in after_open:
            if "</CODE>" in after_open:
                return response_text.replace("</CODE>", "\n```\n</CODE>", 1)
            return response_text.rstrip() + "\n```\n"
    return response_text


def log_forcing_rewrite_event(
    results_dir: Union[str, Path], payload: Dict[str, Any]
) -> None:
    """Append one JSON record to <results_dir>/forcing_rewrite.jsonl."""
    try:
        out_path = Path(results_dir) / "forcing_rewrite.jsonl"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, default=str) + "\n")
    except Exception:
        logger.debug("Could not write forcing_rewrite.jsonl", exc_info=True)
