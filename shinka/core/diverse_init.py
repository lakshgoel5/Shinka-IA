"""Paradigm-diverse initialization and island halving for ShinkaEvolve.

Experiment 1 (diverse_init branch):
1. Ideation call (1 LLM call, 0 evaluations):
   Ask the generator for ~8 algorithmically distinct paradigm families tailored
   to the task description and seed program, then deduplicate to K families.
2. Family implementation pre-pass (K * M evaluations, default 8 * 3 = 24, or up
   to 8 * 5 = 40; configurable, taken out of the 500-evaluation budget):
   For each family i in 0..K-1, make M full-rewrite attempts starting from the
   seed program, evaluate every valid candidate, and place them in island i.
   If a family produces no correct program across its M attempts, copy the
   seed program into island i so the island is still initialized.
3. Island halving at configured generations (default [100, 200]):
   Rank active islands by their best correct score (tie-broken by mean correct
   score, then lower island index) and retire the bottom half so future parent
   sampling and migration focus on the surviving islands.

All decisions and per-family / halving summaries are logged to
``<results_dir>/diverse_init.jsonl``.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from shinka.edit.apply_diff import apply_diff_patch
from shinka.edit.apply_full import apply_full_patch
from shinka.llm import extract_between

logger = logging.getLogger(__name__)


@dataclass
class ParadigmFamily:
    """One algorithmic paradigm proposed by the ideation step."""

    idx: int
    name: str
    summary: str
    key_mechanism: str = ""
    raw: Dict[str, Any] = field(default_factory=dict)


IDEATION_SYS_PROMPT = """You are an algorithm design expert.
Given a problem specification and its seed program, propose {num_Request} algorithmically distinct families (paradigms) to solve the problem.

Requirements:
1. Each family MUST use a genuinely different mathematical formulation, optimization paradigm, data structure, or search strategy — not minor hyperparameter variations of the same method.
2. Every family must be implementable in pure Python using only the installed libraries mentioned in the problem description (standard library, numpy, scipy, pandas, networkx) and must finish well within the evaluator time limit.
3. Output ONLY a valid JSON array of objects (no markdown prose outside the JSON block). Each object must have:
   - "name": snake_case identifier (e.g. "slsqp_multistart", "annealed_penalty_lbfgs")
   - "summary": 2-3 sentences explaining the core algorithmic idea and how it constructs/optimizes a valid solution
   - "key_mechanism": 1 sentence stating what makes this family structurally distinct from the other families
"""

IDEATION_USER_PROMPT = """# Problem Specification
{task_sys_msg}

# Seed Program
```{language}
{seed_code}
```

Propose {num_request} algorithmically distinct paradigm families for this task as a JSON array inside ```json ... ``` fences.
"""

FAMILY_REWRITE_SYS_FORMAT = """
You are implementing a specific algorithmic paradigm family for this task:
- Family Name: `{family_name}`
- Paradigm Description: {family_summary}
- Key Mechanism: {family_mechanism}
{attempt_variation_note}

Rewrite the program from scratch inside the `EVOLVE-BLOCK-START` ... `EVOLVE-BLOCK-END` region to implement this exact paradigm family.
Ignore any conflicting "SEARCH/REPLACE only" instructions above: for this initialization step you MUST provide the complete rewritten program using `<NAME>`, `<DESCRIPTION>`, and `<CODE>`:

<NAME>
{family_name}_v{attempt_idx}
</NAME>

<DESCRIPTION>
Explain how your implementation realizes the `{family_name}` paradigm and guarantees a valid output.
</DESCRIPTION>

<CODE>
```{language}
# Complete program here (keep EVOLVE-BLOCK-START and EVOLVE-BLOCK-END markers and all read-only code outside them).
```
</CODE>

Critical rules:
* Keep the markers `EVOLVE-BLOCK-START` and `EVOLVE-BLOCK-END` in the code. Do not modify anything outside those markers.
* Preserve the exact entry-point function signature and return type expected by the evaluator.
* Always validate/repair the solution before returning, and wrap risky numerical steps in `try/except` falling back to a valid baseline solution so the program never crashes or returns an invalid result.
* Close your code block with ``` and `</CODE>`.
""".rstrip()

FAMILY_REWRITE_USER_MSG = """# Seed Program (to rewrite using the `{family_name}` paradigm)

```{language}
{seed_code}
```

# Seed Performance
{seed_perf}

# Task
Write a complete implementation of the `{family_name}` paradigm ({family_summary}).
Respond with `<NAME>`, `<DESCRIPTION>`, and `<CODE>` containing a ```{language} ... ``` block.
""".rstrip()


ATTEMPT_VARIATION_NOTES = (
    "Attempt 1: Build a clean, self-contained, well-tuned canonical implementation of this paradigm with strong validity guarantees.",
    "Attempt 2: Implement a distinct structural variant of this paradigm (e.g. different initialization layout, multi-stage refinement Schedule, or hybrid local polish within the same family).",
    "Attempt 3: Implement a high-throughput multi-start or adaptive-schedule variant of this paradigm that explores multiple restarts within the time budget and keeps the best valid solution.",
    "Attempt 4: Implement a robustness-focused variant of this paradigm with analytical gradients/fast vectorized objective evaluation and post-optimization feasibility repair.",
    "Attempt 5: Implement an aggressive exploration variant of this paradigm with diverse perturbations and local search polish.",
)


def strip_reply_format_instructions(task_sys_msg: Optional[str]) -> str:
    """Remove the 'HOW TO REPLY (SEARCH/REPLACE only)' tail from task prompts
    when asking for JSON ideation or full-program rewrites, so the 30B model
    does not get conflicting format instructions."""
    if not task_sys_msg:
        return ""
    marker = "HOW TO REPLY"
    idx = task_sys_msg.find(marker)
    if idx != -1:
        return task_sys_msg[:idx].rstrip()
    return task_sys_msg.rstrip()


def _normalize_name(name: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", (name or "").strip().lower()).strip("_")
    return cleaned or "paradigm"


def _token_set(text: str) -> set[str]:
    stop = {
        "the", "and", "for", "with", "that", "this", "from", "into", "using",
        "uses", "used", "algorithm", "approach", "method", "based", "problem",
        "solution", "optimize", "optimization", "search", "each", "over",
    }
    tokens = set(re.findall(r"[a-z0-9]{3,}", (text or "").lower()))
    return tokens - stop


def parse_and_deduplicate_families(
    raw_text: str,
    target_count: int = 8,
) -> List[ParadigmFamily]:
    """Parse JSON array of paradigm families from LLM response and deduplicate."""
    if not raw_text:
        return []

    # Try fenced ```json ... ``` first, then any [...] block.
    candidates: List[str] = []
    fenced = extract_between(raw_text, "```json", "```", False)
    if fenced and fenced != "none" and not isinstance(fenced, dict):
        candidates.append(str(fenced))
    fenced_any = extract_between(raw_text, "```", "```", False)
    if fenced_any and fenced_any != "none" and not isinstance(fenced_any, dict):
        candidates.append(str(fenced_any))

    bracket_match = re.search(r"\[[\s\S]*\]", raw_text)
    if bracket_match:
        candidates.append(bracket_match.group(0))
    candidates.append(raw_text)

    parsed_list: Optional[List[Any]] = None
    for cand in candidates:
        try:
            loaded = json.loads(cand.strip())
            if isinstance(loaded, dict):
                for v in loaded.values():
                    if isinstance(v, list):
                        loaded = v
                        break
            if isinstance(loaded, list) and loaded:
                parsed_list = loaded
                break
        except Exception:
            continue

    if not parsed_list:
        return []

    raw_families: List[ParadigmFamily] = []
    for item in parsed_list:
        if not isinstance(item, dict):
            continue
        name = _normalize_name(str(item.get("name") or item.get("family") or ""))
        summary = str(
            item.get("summary")
            or item.get("description")
            or item.get("approach")
            or ""
        ).strip()
        mechanism = str(
            item.get("key_mechanism")
            or item.get("mechanism")
            or item.get("distinction")
            or ""
        ).strip()
        if not summary:
            continue
        raw_families.append(
            ParadigmFamily(
                idx=len(raw_families),
                name=name,
                summary=summary,
                key_mechanism=mechanism,
                raw=item,
            )
        )

    # Deduplicate by normalized name and token Jaccard similarity.
    deduped: List[ParadigmFamily] = []
    seen_names: set[str] = set()
    seen_tokens: List[set[str]] = []

    for fam in raw_families:
        if fam.name in seen_names:
            continue
        toks = _token_set(f"{fam.name} {fam.summary} {fam.key_mechanism}")
        is_dup = False
        for prev_toks in seen_tokens:
            if toks and prev_toks:
                jaccard = len(toks & prev_toks) / max(1, len(toks | prev_toks))
                if jaccard > 0.65:
                    is_dup = True
                    break
        if is_dup:
            continue
        fam.idx = len(deduped)
        deduped.append(fam)
        seen_names.add(fam.name)
        seen_tokens.append(toks)
        if len(deduped) >= target_count:
            break

    # If strict Jaccard filtered too many, fill from remaining unique names.
    if len(deduped) < target_count:
        for fam in raw_families:
            if len(deduped) >= target_count:
                break
            if fam.name not in seen_names:
                fam.idx = len(deduped)
                deduped.append(fam)
                seen_names.add(fam.name)

    return deduped[:target_count]


def fallback_paradigm_families(target_count: int = 8) -> List[ParadigmFamily]:
    """Generic algorithmic families if the ideation LLM call ever fails to parse."""
    defaults = [
        (
            "multistart_constrained_nonlinear",
            "Formulate the problem as a smooth constrained nonlinear program and run multi-start local optimization (e.g. SLSQP or L-BFGS-B) from diverse structured initializations, followed by feasibility projection.",
            "Direct continuous gradient-based optimization with explicit constraint repair.",
        ),
        (
            "annealed_penalty_relaxation",
            "Replace hard constraints with a smooth penalized objective whose penalty weight increases across stages, optimizing each stage with fast quasi-Newton or conjugate-gradient steps.",
            "Continuation / homotopy over smooth penalty surfaces.",
        ),
        (
            "simulated_annealing_metropolis",
            "Use temperature-scheduled stochastic local perturbations with Metropolis acceptance and adaptive step sizes, maintaining feasibility at every move.",
            "Stochastic thermal exploration escaping local optima via controlled uphill moves.",
        ),
        (
            "population_evolutionary_search",
            "Maintain a population of candidate solutions evolved via differential evolution, crossover, and Gaussian mutation with elitist selection.",
            "Population-based derivative-free global search.",
        ),
        (
            "constructive_greedy_lookahead",
            "Build a solution incrementally using a domain-specific greedy look-ahead scoring rule over multiple ordering heuristics, keeping the best constructed layout.",
            "Deterministic multi-heuristic constructive search.",
        ),
        (
            "iterated_local_search_kick",
            "Alternate between fast local improvement moves (1-opt / 2-opt swaps or coordinate descent) and structured basin-hopping kicks when stuck at a local optimum.",
            "Iterated local search with structured diversification kicks.",
        ),
        (
            "alternating_projection_block_coord",
            "Decompose the decision variables into natural blocks (e.g. positions vs sizes, or routing vs allocation) and alternate exact/linearized subproblem updates.",
            "Block coordinate descent / alternating projections.",
        ),
        (
            "spectral_or_physics_relaxation",
            "Model interactions as a repulsive/attractive physical potential or graph flow relaxation, evolve to equilibrium, and project onto the feasible set.",
            "Physics-inspired potential minimization / continuous relaxation.",
        ),
    ]
    return [
        ParadigmFamily(idx=i, name=n, summary=s, key_mechanism=m)
        for i, (n, s, m) in enumerate(defaults[:target_count])
    ]


def build_ideation_prompts(
    task_sys_msg: Optional[str],
    seed_code: str,
    num_families: int = 8,
    language: str = "python",
) -> Tuple[str, str]:
    """Build system and user prompts for the single paradigm-ideation call."""
    clean_task = strip_reply_format_instructions(task_sys_msg)
    # Ask for a couple extra so deduplication still leaves num_families.
    num_request = max(num_families + 2, int(num_families * 1.25))
    sys_msg = IDEATION_SYS_PROMPT.format(num_Request=num_request)
    user_msg = IDEATION_USER_PROMPT.format(
        task_sys_msg=clean_task,
        language=language,
        seed_code=seed_code,
        num_request=num_request,
    )
    return sys_msg, user_msg


def build_family_rewrite_prompts(
    task_sys_msg: Optional[str],
    seed_code: str,
    seed_perf: str,
    family: ParadigmFamily,
    attempt_idx: int,
    language: str = "python",
) -> Tuple[str, str]:
    """Build system and user prompts for one family full-rewrite attempt."""
    clean_task = strip_reply_format_instructions(task_sys_msg)
    note_idx = min(max(0, attempt_idx - 1), len(ATTEMPT_VARIATION_NOTES) - 1)
    variation_note = ATTEMPT_VARIATION_NOTES[note_idx]

    sys_msg = (
        clean_task
        + "\n\n"
        + FAMILY_REWRITE_SYS_FORMAT.format(
            family_name=family.name,
            family_summary=family.summary,
            family_mechanism=family.key_mechanism or family.summary,
            attempt_variation_note=variation_note,
            attempt_idx=attempt_idx,
            language=language,
        )
    )
    user_msg = FAMILY_REWRITE_USER_MSG.format(
        family_name=family.name,
        family_summary=family.summary,
        language=language,
        seed_code=seed_code,
        seed_perf=seed_perf,
    )
    return sys_msg, user_msg


def normalize_full_rewrite_response(
    response_text: str,
    language: str = "python",
) -> str:
    """Repair common Qwen3-Coder-30B fence omissions on full rewrites.

    In failure_modes.md, 323 of 449 rejected full rewrites opened ```python,
    wrote the program, and closed with </CODE> without the closing ```.
    Fixing that fence before apply_full_patch avoids wasting pre-pass draws.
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


def apply_family_rewrite_patch(
    original_str: str,
    patch_str: str,
    patch_dir: Union[str, Path],
    language: str = "python",
) -> Tuple[Optional[str], int, Optional[Path], Optional[str], Optional[str], Optional[Path]]:
    """Apply a family rewrite response as a full patch, with fallback to diff
    if the model emitted a SEARCH/REPLACE block despite instructions."""
    normalized = normalize_full_rewrite_response(patch_str, language=language)
    res = apply_full_patch(
        patch_str=normalized,
        original_str=original_str,
        patch_dir=patch_dir,
        language=language,
        verbose=False,
    )
    _, num_applied, _, error_msg, _, _ = res
    if error_msg is None and num_applied > 0:
        return res

    # Fallback: if the model replied with SEARCH/REPLACE blocks, apply as diff.
    if "<<<<<<< SEARCH" in patch_str and ">>>>>>> REPLACE" in patch_str:
        diff_res = apply_diff_patch(
            patch_str=patch_str,
            original_str=original_str,
            patch_dir=patch_dir,
            language=language,
            verbose=False,
        )
        if diff_res[3] is None and diff_res[1] > 0:
            return diff_res

    return res


def log_diverse_init_event(results_dir: Union[str, Path], payload: Dict[str, Any]) -> None:
    """Append a structured JSON event to <results_dir>/diverse_init.jsonl."""
    try:
        out_path = Path(results_dir) / "diverse_init.jsonl"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, default=str) + "\n")
    except Exception:
        logger.debug("Could not write diverse_init.jsonl", exc_info=True)
