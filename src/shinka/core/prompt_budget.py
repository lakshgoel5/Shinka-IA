"""Prompt construction under a strict token budget.

Problem being solved
--------------------
vLLM hard-caps a request at 16384 tokens (input + output). On circle / prism /
cloudcast / signal the prompt alone grows past ~13.4k tokens, which leaves too
little room for the reply. The model is then cut off mid-diff, the SEARCH block
never closes and the candidate is discarded (or vLLM answers 400 because the
prompt alone is already over the limit).

Fix: when the prompt is over budget, drop the LEAST valuable sections first and
always keep the minimum context the model needs to write a valid diff.

Priority (what is kept when the budget is tight)
-------------------------------------------------
1. system_instructions -- format rules; no valid diff without them
2. current_program     -- SEARCH must match the exact text; cannot be omitted
3. last_error          -- most recent failure signal; avoids repeating a mistake
4. history_entries     -- drop the OLDEST first; recent history is more useful

Degradation ladder (first level that fits the budget wins)
-----------------------------------------------------------
level  action name             what is kept
-----  ----------------------  --------------------------------------------------
0      full                    everything
1      partial_history         drop oldest history entries one at a time (keeps at
                               least ``min_history_keep`` of the newest ones)
2      compact_history         keep ALL history, but each entry is a one-liner
3      error_only              no history, last error only
4      bare_minimum            no history, no error: instructions + program only
                               (+ the crossover partner, for crossover)
5      drop_crossover_partner  crossover only: drop the partner too (-> diff)
6      emergency_truncation    additionally truncate the program itself

A level that would render exactly the same prompt as the previous one (for
example ``error_only`` when there is no error) is skipped, so the logged action
always describes what was really changed.

This module is pure logic (no LLM, no I/O). The prompt sampler supplies a
``render`` callback that turns a :class:`BudgetPlan` into a prompt.

(Copy of skydiscover/optimize/context_builder/prompt_budget.py plus ``allow_compact``;
Shinka is vendored as its own package, so it cannot import from skydiscover.)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

ACTION_FULL = "full"
ACTION_PARTIAL_HISTORY = "partial_history"
ACTION_COMPACT_HISTORY = "compact_history"
ACTION_ERROR_ONLY = "error_only"
ACTION_BARE_MINIMUM = "bare_minimum"
ACTION_DROP_PARTNER = "drop_crossover_partner"
ACTION_EMERGENCY_TRUNCATION = "emergency_truncation"

LEVEL_ACTIONS = (
    ACTION_FULL,
    ACTION_PARTIAL_HISTORY,
    ACTION_COMPACT_HISTORY,
    ACTION_ERROR_ONLY,
    ACTION_BARE_MINIMUM,
    ACTION_DROP_PARTNER,
    ACTION_EMERGENCY_TRUNCATION,
)

# Chat-template tokens added around the two messages (role markers, etc.).
MESSAGE_OVERHEAD_TOKENS = 32
# Never truncate the program below this many characters, even in an emergency.
MIN_PROGRAM_CHARS = 1500


@dataclass
class HistoryEntry:
    """One droppable unit of history.

    kind: "context_program" | "previous_attempt" | "failed_attempt"
    age:  smaller = older. Programs use ``iteration_found``; failed attempts of
          the current iteration are the newest thing there is.
    seq:  tie-breaker for equal ages (insertion order, older first).
    """

    kind: str
    age: float
    seq: int
    payload: Any
    label: str = ""

    @property
    def sort_key(self):
        return (self.age, self.seq)


@dataclass
class BudgetPlan:
    """What the renderer should include."""

    history: List[HistoryEntry] = field(default_factory=list)
    compact_history: bool = False
    include_last_error: bool = True
    program_char_limit: Optional[int] = None  # None = whole program
    keep_cross_partner: bool = True  # crossover partner shown (crossover only)


class TokenCounter:
    """Token estimate used for budgeting.

    Default is a conservative characters-per-token ratio (over-estimating is the
    safe direction here). If ``tokenizer_path`` is given and ``transformers`` can
    load it, exact counts are used instead.
    """

    def __init__(self, chars_per_token: float = 2.6, tokenizer_path: Optional[str] = None):
        self.chars_per_token = max(0.5, float(chars_per_token))
        self._tok = None
        if tokenizer_path:
            try:
                from transformers import AutoTokenizer  # type: ignore

                self._tok = AutoTokenizer.from_pretrained(tokenizer_path)
            except Exception as e:  # pragma: no cover - environment dependent
                logger.warning(
                    "prompt_budget: could not load tokenizer %r (%s); using %.2f chars/token",
                    tokenizer_path,
                    e,
                    self.chars_per_token,
                )

    @property
    def exact(self) -> bool:
        return self._tok is not None

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self._tok is not None:
            return len(self._tok.encode(text, add_special_tokens=False))
        return int(len(text) / self.chars_per_token) + 1

    def chars_for(self, tokens: int) -> int:
        """Approximate number of characters that fit into ``tokens``."""
        return max(0, int(tokens * self.chars_per_token))


class PromptBudgeter:
    """Picks the least-lossy prompt that fits the input-token budget."""

    def __init__(
        self,
        max_input_tokens: int,
        counter: TokenCounter,
        min_history_keep: int = 1,
    ):
        self.max_input_tokens = int(max_input_tokens)
        self.counter = counter
        self.min_history_keep = max(0, int(min_history_keep))

    # ------------------------------------------------------------------

    def prompt_tokens(self, prompt: Dict[str, str]) -> int:
        return (
            self.counter.count(prompt.get("system", ""))
            + self.counter.count(prompt.get("user", ""))
            + MESSAGE_OVERHEAD_TOKENS
        )

    def fit(
        self,
        render: Callable[[BudgetPlan], Dict[str, str]],
        history: List[HistoryEntry],
        has_error: bool,
        program_chars: int,
        allow_compact: bool = True,
        allow_truncation: bool = True,
        max_input_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Return ``{"prompt": {...}, "report": {...}}`` for the first level that fits.

        ``render`` must be deterministic and side-effect free (draw any randomness
        before calling). ``allow_compact=False`` skips level 2 (used when the full
        text of the history entries is the point, e.g. crossover).
        ``allow_truncation=False`` skips level 5 (used when the model must reproduce
        the whole program, e.g. fix mode): the bare-minimum prompt is returned with
        ``fits=False`` instead of a truncated program.
        """
        budget = int(max_input_tokens) if max_input_tokens else self.max_input_tokens
        history = sorted(history, key=lambda e: e.sort_key)  # oldest first

        full_plan = BudgetPlan(history=list(history), include_last_error=True)
        prompt = render(full_plan)
        full_tokens = self.prompt_tokens(prompt)

        def report(level: int, plan: BudgetPlan, p: Dict[str, str], tokens: int) -> Dict[str, Any]:
            kept = len(plan.history)
            program_kept = (
                program_chars
                if plan.program_char_limit is None
                else min(program_chars, plan.program_char_limit)
            )
            return {
                "action": LEVEL_ACTIONS[level],
                "level": level,
                "budget_tokens": budget,
                "tokens_full": full_tokens,
                "tokens_final": tokens,
                "fits": tokens <= budget,
                "exact_tokens": self.counter.exact,
                "history_total": len(history),
                "history_kept": kept,
                "history_dropped": len(history) - kept if not plan.compact_history else 0,
                "history_compacted": bool(plan.compact_history and history),
                "last_error_kept": bool(has_error and plan.include_last_error),
                "program_chars": program_chars,
                "program_chars_kept": program_kept,
            }

        if full_tokens <= budget:
            return {"prompt": prompt, "report": report(0, full_plan, prompt, full_tokens)}

        last_text = prompt["user"]
        best = (0, full_plan, prompt, full_tokens)

        def consider(level: int, plan: BudgetPlan):
            """Render ``plan``; return result dict if it fits, else None. Skips no-op plans."""
            nonlocal last_text, best
            p = render(plan)
            if p["user"] == last_text:
                return None  # identical to the previous attempt: not a real level
            last_text = p["user"]
            tokens = self.prompt_tokens(p)
            best = (level, plan, p, tokens)
            if tokens <= budget:
                return {"prompt": p, "report": report(level, plan, p, tokens)}
            return None

        # Level 1: drop the oldest history entries one at a time.
        floor = min(self.min_history_keep, len(history))
        remaining = list(history)
        while len(remaining) > floor:
            remaining = remaining[1:]
            out = consider(1, BudgetPlan(history=list(remaining), include_last_error=True))
            if out:
                return out

        # Level 2: keep all history, one line each.
        if history and allow_compact:
            out = consider(
                2, BudgetPlan(history=list(history), compact_history=True, include_last_error=True)
            )
            if out:
                return out

        # Level 3: last error only.
        out = consider(3, BudgetPlan(history=[], include_last_error=True))
        if out:
            return out

        # Level 4: instructions + program only.
        bare = BudgetPlan(history=[], include_last_error=False)
        out = consider(4, bare)
        if out:
            return out

        # Level 5: crossover only -- drop the partner as well (renders identically,
        # and is skipped, for every other operator).
        out = consider(5, BudgetPlan(history=[], include_last_error=False, keep_cross_partner=False))
        if out:
            return out

        # Level 6: truncate the program itself.
        if not allow_truncation:
            level, plan, p, tokens = best
            logger.warning(
                "prompt_budget: prompt still ~%d tokens at the bare minimum (budget %d) and "
                "truncation is not allowed for this operator",
                tokens,
                budget,
            )
            return {"prompt": p, "report": report(level, plan, p, tokens)}
        overhead_plan = BudgetPlan(
            history=[], include_last_error=False, program_char_limit=0, keep_cross_partner=False
        )
        overhead_tokens = self.prompt_tokens(render(overhead_plan))
        allowed = self.counter.chars_for(budget - overhead_tokens)
        limit = max(MIN_PROGRAM_CHARS, min(program_chars, allowed))
        for _ in range(8):
            plan = BudgetPlan(
                history=[], include_last_error=False, program_char_limit=limit,
                keep_cross_partner=False,
            )
            p = render(plan)
            tokens = self.prompt_tokens(p)
            best = (6, plan, p, tokens)
            if tokens <= budget or limit <= MIN_PROGRAM_CHARS:
                break
            limit = max(MIN_PROGRAM_CHARS, int(limit * 0.9))

        level, plan, p, tokens = best
        if tokens > budget:
            logger.warning(
                "prompt_budget: prompt still ~%d tokens after emergency truncation (budget %d); "
                "system instructions alone are probably too large",
                tokens,
                budget,
            )
        return {"prompt": p, "report": report(6, plan, p, tokens)}
