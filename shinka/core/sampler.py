import dataclasses
from typing import Any, Dict, List, Optional, Tuple, Literal
import numpy as np
from shinka.core.prompt_budget import (
    BudgetPlan,
    HistoryEntry,
    PromptBudgeter,
    TokenCounter,
)
from shinka.database import Program
from shinka.database.inspirations import InspirationContextBuilder
from shinka.prompts import (
    construct_eval_history_msg,
    perf_str,
    format_text_feedback_section,
    BASE_SYSTEM_MSG,
    DIFF_SYS_FORMAT,
    DIFF_ITER_MSG,
    FULL_ITER_MSG,
    FULL_SYS_FORMATS,
    CROSS_SYS_FORMAT,
    CROSS_ITER_MSG,
    choose_cross_partner,
    format_cross_component,
    FIX_SYS_FORMAT,
    FIX_ITER_MSG,
    format_error_output_section,
)
from shinka.prompts.prompts_init import INIT_SYSTEM_MSG, INIT_USER_MSG
from shinka.defaults import default_patch_type_probs, default_patch_types
import logging

logger = logging.getLogger(__name__)


class PromptSampler:
    def __init__(
        self,
        task_sys_msg: Optional[str] = None,
        language: str = "python",
        patch_types: Optional[List[str]] = None,
        patch_type_probs: Optional[List[float]] = None,
        use_text_feedback: bool = False,
        inspiration_sort_order: Literal[
            "ascending", "chronological", "none"
        ] = "ascending",
        prompt_budget_enabled: bool = False,
        prompt_budget_max_input_tokens: int = 13384,
        prompt_budget_chars_per_token: float = 2.6,
        prompt_budget_min_history_keep: int = 1,
        prompt_budget_tokenizer: Optional[str] = None,
        prompt_budget_rewrite_reserve: bool = False,
        prompt_budget_reply_tokens: int = 3000,
    ):
        if patch_types is None:
            patch_types = default_patch_types()
        if patch_type_probs is None:
            patch_type_probs = default_patch_type_probs()

        self.task_sys_msg = task_sys_msg
        self.language = language
        self.patch_types = patch_types
        self.patch_type_probs = patch_type_probs
        # Check if probabilities sum to 1.0 w. tolerance for errors
        prob_sum = np.sum(patch_type_probs)
        if not np.isclose(prob_sum, 1.0, atol=1e-6):
            raise ValueError(
                f"Coding type probabilities must sum to 1.0, got {prob_sum:.6f}"
            )
        # Whether to use text feedback in the prompt
        self.use_text_feedback = use_text_feedback
        # Context builder for sorting inspirations (least-to-most by default)
        self.context_builder = InspirationContextBuilder(
            sort_order=inspiration_sort_order
        )

        # Prompt budgeting (opt-in, see shinka/core/prompt_budget.py). When enabled,
        # sample()/sample_fix() keep the input under the token budget by dropping
        # the least valuable sections first. ``last_budget_report`` describes the
        # most recent call; callers must read it right after the (synchronous)
        # sample() call, before any ``await``.
        self.last_budget_report: Optional[Dict[str, Any]] = None
        self.last_cross_info: Optional[Dict[str, Any]] = None
        self._budgeter: Optional[PromptBudgeter] = None
        # Context = input budget + the reply room it was sized for. With
        # ``prompt_budget_rewrite_reserve`` a full rewrite / crossover (whose reply is
        # a whole program) reserves room for that program instead of the fixed
        # ``prompt_budget_reply_tokens``; diffs keep the fixed reserve.
        self._rewrite_reserve = bool(prompt_budget_rewrite_reserve)
        self._reply_tokens = int(prompt_budget_reply_tokens)
        self._context_tokens = int(prompt_budget_max_input_tokens) + self._reply_tokens
        if prompt_budget_enabled:
            self._budgeter = PromptBudgeter(
                max_input_tokens=prompt_budget_max_input_tokens,
                counter=TokenCounter(
                    chars_per_token=prompt_budget_chars_per_token,
                    tokenizer_path=prompt_budget_tokenizer,
                ),
                min_history_keep=prompt_budget_min_history_keep,
            )
            logger.info(
                "Prompt budget ON: max_input_tokens=%d (%s)",
                prompt_budget_max_input_tokens,
                "exact tokenizer"
                if self._budgeter.counter.exact
                else f"~{prompt_budget_chars_per_token} chars/token estimate",
            )

    def initial_program_prompt(self) -> Tuple[str, str]:
        """Generate the prompt for the initial program."""
        if self.task_sys_msg is None:
            sys_msg = INIT_SYSTEM_MSG
            task_description = "The user has not provided a task description."
        else:
            sys_msg = self.task_sys_msg
            task_description = self.task_sys_msg

        user_msg = INIT_USER_MSG.format(
            language=self.language,
            task_description=task_description,
        )
        return sys_msg, user_msg

    def sample(
        self,
        parent: Program,
        archive_inspirations: List[Program],
        top_k_inspirations: List[Program],
        meta_recommendations: Optional[str] = None,
        cross_partner: Optional[Program] = None,
        cross_note: Optional[str] = None,
        cross_prob: Optional[float] = None,
        operator_probs: Optional[Dict[str, float]] = None,
    ) -> Tuple[str, str, str]:
        """``cross_partner``/``cross_note``/``cross_prob``: complementary
        crossover (idea 3). When given, crossover is drawn with probability
        ``cross_prob`` (other operators keep their relative weights) and uses
        ``cross_partner`` with ``cross_note`` explaining what each program wins.
        ``operator_probs``: fixed probabilities for some operators for this call
        (idea 4); the rest keep their relative weights."""
        self.last_cross_info = None
        if self.task_sys_msg is None:
            sys_msg = BASE_SYSTEM_MSG
        else:
            sys_msg = self.task_sys_msg

        # Sample coding type
        # Filter out crossover if no inspirations
        if len(archive_inspirations) == 0 and len(top_k_inspirations) == 0:
            valid_types = [t for t in self.patch_types if t != "cross"]
            valid_probs = [
                p
                for t, p in zip(self.patch_types, self.patch_type_probs)
                if t != "cross"
            ]
            # Renormalize probabilities
            prob_sum = sum(valid_probs)
            if prob_sum > 0:
                valid_probs = [p / prob_sum for p in valid_probs]
            else:
                # Fallback: uniform distribution if all probs are zero
                if len(valid_types) > 0:
                    valid_probs = [1.0 / len(valid_types)] * len(valid_types)
                else:
                    # No valid types, fall back to original patch types
                    valid_types = self.patch_types
                    valid_probs = self.patch_type_probs
            patch_type = np.random.choice(valid_types, p=valid_probs)
        else:
            patch_type = np.random.choice(
                self.patch_types,
                p=self.patch_type_probs,
            )
        overrides: Dict[str, float] = {}
        if cross_partner is not None and cross_prob is not None:
            overrides["cross"] = cross_prob
        for op, prob in (operator_probs or {}).items():
            overrides[op] = prob
        overrides = {k: v for k, v in overrides.items() if k in self.patch_types}
        if overrides:
            if (
                "cross" in self.patch_types
                and cross_partner is None
                and len(archive_inspirations) == 0
                and len(top_k_inspirations) == 0
            ):
                overrides["cross"] = 0.0  # nobody to cross with
            probs = _override_probs(self.patch_types, self.patch_type_probs, overrides)
            patch_type = np.random.choice(self.patch_types, p=probs)

        # Add meta-recommendations BEFORE format instructions (if provided)
        if meta_recommendations not in [None, "none"] and patch_type != "cross":
            sys_msg += "\n\n# Potential Recommendations"
            sys_msg += (
                "\nThe following are potential recommendations for the "
                "next program generation:\n"
            )
            sys_msg += f"\n{meta_recommendations}"
            logger.info(
                f"Added meta recommendation to system prompt: "
                f"{meta_recommendations[:80]}..."
            )
        else:
            logger.debug(
                f"No meta recommendation added: "
                f"meta_recommendations={bool(meta_recommendations)}, "
                f"patch_type={patch_type}"
            )

        # Format instructions are appended AFTER meta-recommendations (in _assemble).
        # All randomness is drawn here, once, so that the prompt can be re-rendered
        # at several budget levels deterministically.
        full_format = None
        if patch_type == "full":
            # Randomly sample from different full rewrite variants
            full_variant_idx = np.random.randint(0, len(FULL_SYS_FORMATS))
            full_format = FULL_SYS_FORMATS[full_variant_idx]

        # Build sorted inspiration context (combines archive + top-k)
        sorted_inspirations = self.context_builder.build_context(
            archive_inspirations, top_k_inspirations
        )

        # Crossover partner: chosen once, with the same random draw as before. It is
        # shown in its own "Crossover Inspiration" section, which is PROTECTED: it is
        # not a droppable history entry and survives every level until bare_minimum.
        cross_component = ""
        partner_id = None
        if patch_type == "cross":
            if cross_partner is not None:
                partner = cross_partner
                cross_component = format_cross_component(partner, language=self.language)
                if cross_note:
                    cross_component += cross_note + "\n"
                self.last_cross_info = {"partner_id": partner.id, "complementary": True}
            else:
                partner = choose_cross_partner(archive_inspirations, top_k_inspirations)
                cross_component = format_cross_component(partner, language=self.language)
                self.last_cross_info = {"partner_id": partner.id, "complementary": False}
            partner_id = partner.id

        def render(plan: BudgetPlan) -> Dict[str, str]:
            sys_out, user_out, final_type = self._assemble(
                base_sys=sys_msg,
                patch_type=str(patch_type),
                full_format=full_format,
                parent=parent,
                inspirations=sorted_inspirations,
                plan=plan,
                cross_component=cross_component,
            )
            return {"system": sys_out, "user": user_out, "patch_type": final_type}

        prompt = self._fit_prompt(
            render,
            history=[
                # The partner's copy in the "prior programs" history is redundant (its
                # full code is already in the protected crossover section), so it is
                # the FIRST thing dropped, whatever its age. Every other inspiration
                # drops oldest-generation first.
                HistoryEntry(
                    "inspiration",
                    float("-inf") if p.id == partner_id else self._age(p),
                    i,
                    p,
                    "crossover_partner_copy" if p.id == partner_id else "",
                )
                for i, p in enumerate(sorted_inspirations)
            ],
            parent=parent,
            has_error=bool(self.use_text_feedback and parent.text_feedback),
            initial_patch_type=str(patch_type),
            # Crossover needs the full code of the inspirations, a one-liner is useless.
            allow_compact=patch_type != "cross",
        )
        return prompt["system"], prompt["user"], prompt["patch_type"]

    # ------------------------------------------------------------------
    # Prompt assembly / budgeting
    # ------------------------------------------------------------------

    @staticmethod
    def _age(program: Program) -> float:
        return float(program.generation or 0)

    def _fit_prompt(
        self,
        render,
        history: List[HistoryEntry],
        parent: Program,
        has_error: bool,
        initial_patch_type: str,
        allow_compact: bool = True,
        allow_truncation: bool = True,
    ) -> Dict[str, str]:
        """Render at full detail, or degrade until it fits the token budget."""
        self.last_budget_report = None
        if self._budgeter is None:
            full = BudgetPlan(history=list(history), include_last_error=True)
            return render(full)

        budget = None
        if self._rewrite_reserve and initial_patch_type in ("full", "cross", "fix"):
            # The reply is a whole program: reserve ~its size (+10% growth, + name
            # and description) instead of the fixed diff reserve. Large programs
            # get MORE reply room than a diff; small ones less, so their prompt
            # can keep a crossover partner.
            reply = int(1.1 * self._budgeter.counter.count(parent.code or "")) + 1000
            budget = self._context_tokens - max(3000, reply)
        result = self._budgeter.fit(
            render,
            history,
            has_error=has_error,
            program_chars=len(parent.code or ""),
            allow_compact=allow_compact,
            allow_truncation=allow_truncation,
            max_input_tokens=budget,
        )
        report = result["report"]
        report["patch_type_initial"] = initial_patch_type
        report["patch_type_final"] = result["prompt"]["patch_type"]
        report["crossover_partner_kept"] = (
            initial_patch_type == "cross" and report["patch_type_final"] == "cross"
        )
        self.last_budget_report = report
        if report["action"] != "full":
            logger.info(
                "Prompt budget: %s (~%d -> ~%d tokens, budget %d, history %d/%d kept, "
                "patch type %s -> %s)",
                report["action"],
                report["tokens_full"],
                report["tokens_final"],
                report["budget_tokens"],
                report["history_kept"],
                report["history_total"],
                initial_patch_type,
                report["patch_type_final"],
            )
        return result["prompt"]

    @staticmethod
    def _one_line_summary(program: Program, max_chars: int = 200) -> str:
        """One line describing a program: the edit that made it, else its first comment."""
        meta = program.metadata or {}
        text = ""
        name = meta.get("patch_name")
        desc = meta.get("patch_description")
        if isinstance(desc, str) and desc.strip():
            text = desc.strip().splitlines()[0]
            if isinstance(name, str) and name.strip():
                text = f"{name.strip()}: {text}"
        elif isinstance(name, str) and name.strip():
            text = name.strip()
        if not text:
            for raw in (program.code or "").splitlines():
                line = raw.strip().strip("\"'#").strip()
                if len(line) > 15 and not line.startswith(("import ", "from ")):
                    text = line
                    break
        n_lines = (program.code or "").count("\n") + 1
        text = f"{text} ({n_lines} lines)" if text else f"{n_lines}-line program"
        return text if len(text) <= max_chars else text[: max_chars - 3] + "..."

    def _compact_history_msg(self, programs: List[Program], correct: bool = True) -> str:
        """Same information as construct_eval_history_msg, one line per program."""
        if correct:
            out = (
                "Here are the performance metrics of a set of previously "
                "implemented programs (code omitted to save space):\n\n"
            )
        else:
            out = (
                "Here is a summary of a set of previously implemented but "
                "incorrect programs (code omitted to save space):\n\n"
            )
        for prog in programs:
            if correct:
                perf = perf_str(prog.combined_score, prog.public_metrics).replace(
                    "\n", "; "
                )
            else:
                perf = "incorrect, does not pass validation"
            out += (
                f"- Generation {prog.generation}: {perf}. "
                f"{self._one_line_summary(prog)}\n"
            )
        return out + "\n"

    @staticmethod
    def _truncate_code(program: Program, char_limit: Optional[int]) -> str:
        """Code shown to the model, cut at a line boundary if ``char_limit`` is set.

        Only the displayed text is cut: patches are applied to the real parent code.
        """
        code = program.code or ""
        if char_limit is None or len(code) <= char_limit:
            return code
        head = code[:char_limit]
        if "\n" in head:
            head = head[: head.rindex("\n")]  # whole lines only
        omitted = code.count("\n") - head.count("\n")
        return head + (
            f"\n# ... [{omitted} more lines omitted to fit the context window; "
            "only quote the code shown above in SEARCH blocks] ..."
        )

    def _assemble(
        self,
        base_sys: str,
        patch_type: str,
        full_format: Optional[str],
        parent: Program,
        inspirations: List[Program],
        plan: BudgetPlan,
        cross_component: str,
    ) -> Tuple[str, str, str]:
        """Deterministically build (system, user, final_patch_type) for ``plan``.

        With a full plan this is exactly the original sample() output. Under budget
        pressure two patch-type downgrades keep the prompt coherent:
          * a truncated program cannot be rewritten (full/cross) -> diff
          * crossover whose partner was dropped (last level before truncation) -> diff
        """
        final_type = patch_type
        if final_type in ("full", "cross") and plan.program_char_limit is not None:
            final_type = "diff"
        if final_type == "cross" and not plan.keep_cross_partner:
            # Crossover keeps its (single) crossover partner through every level up
            # to bare_minimum (no history, no feedback); only when even that does not
            # fit is the partner dropped, and the operator falls back to a diff.
            final_type = "diff"

        kept = {id(e.payload) for e in plan.history}
        shown = [p for p in inspirations if id(p) in kept]

        sys_msg = base_sys
        if final_type == "diff":
            sys_msg += DIFF_SYS_FORMAT
        elif final_type == "full":
            sys_msg += full_format
        elif final_type == "cross":
            sys_msg += CROSS_SYS_FORMAT

        if shown:
            if plan.compact_history:
                eval_history_msg = self._compact_history_msg(shown)
            else:
                eval_history_msg = construct_eval_history_msg(
                    shown,
                    language=self.language,
                    include_text_feedback=self.use_text_feedback,
                )
        else:
            eval_history_msg = ""

        text_feedback_section = ""
        if self.use_text_feedback and plan.include_last_error:
            text_feedback_section = "\n" + format_text_feedback_section(
                parent.text_feedback
            )

        fmt = dict(
            language=self.language,
            code_content=self._truncate_code(parent, plan.program_char_limit),
            performance_metrics=perf_str(parent.combined_score, parent.public_metrics),
            text_feedback_section=text_feedback_section,
        )
        if final_type == "diff":
            iter_msg = DIFF_ITER_MSG.format(**fmt)
        elif final_type == "full":
            iter_msg = FULL_ITER_MSG.format(**fmt)
        elif final_type == "cross":
            iter_msg = CROSS_ITER_MSG.format(**fmt)
            iter_msg += "\n\n" + cross_component
        elif final_type == "paper":
            raise NotImplementedError("Paper edit not implemented.")
        else:
            raise ValueError(f"Invalid patch type: {final_type}")

        return sys_msg, eval_history_msg + "\n" + iter_msg, final_type

    def sample_fix(
        self,
        incorrect_program: Program,
        ancestor_inspirations: Optional[List[Program]] = None,
    ) -> Tuple[str, str, str]:
        """
        Generate prompts for fixing an incorrect program.

        This is used when no correct parent exists in the database,
        and we need to fix an incorrect program using its error output.

        Args:
            incorrect_program: The incorrect program to fix
            ancestor_inspirations: Programs from the ancestry of the program
                (sorted chronologically, oldest first)
            meta_recommendations: Optional recommendations from meta summarizer

        Returns:
            Tuple of (system_message, user_message, patch_type="fix")
        """
        if self.task_sys_msg is None:
            sys_msg = BASE_SYSTEM_MSG
        else:
            sys_msg = self.task_sys_msg

        sys_msg += FIX_SYS_FORMAT.format(language=self.language)

        ancestors = list(ancestor_inspirations or [])

        # Extract stdout/stderr from metadata if available
        metadata = incorrect_program.metadata or {}
        stdout_log = metadata.get("stdout_log", "")
        stderr_log = metadata.get("stderr_log", "")

        error_output_section = format_error_output_section(
            stdout_log=stdout_log,
            stderr_log=stderr_log,
        )

        def render(plan: BudgetPlan) -> Dict[str, str]:
            # Ancestors arrive chronologically (oldest first); keep that order.
            kept = {id(e.payload) for e in plan.history}
            shown = [p for p in ancestors if id(p) in kept]
            if not shown:
                eval_history_msg = ""
            elif plan.compact_history:
                eval_history_msg = self._compact_history_msg(shown, correct=False)
            else:
                eval_history_msg = construct_eval_history_msg(
                    shown,
                    language=self.language,
                    include_text_feedback=self.use_text_feedback,
                    correct=False,
                )

            # last_error for a fix prompt = evaluator feedback + captured stdout/stderr
            text_feedback_section = ""
            err_section = ""
            if plan.include_last_error:
                if self.use_text_feedback and incorrect_program.text_feedback:
                    text_feedback_section = "\n" + format_text_feedback_section(
                        incorrect_program.text_feedback
                    )
                err_section = error_output_section

            iter_msg = FIX_ITER_MSG.format(
                language=self.language,
                code_content=self._truncate_code(
                    incorrect_program, plan.program_char_limit
                ),
                text_feedback_section=text_feedback_section,
                error_output_section=err_section,
            )
            user_out = eval_history_msg + "\n" + iter_msg if eval_history_msg else iter_msg
            return {"system": sys_msg, "user": user_out, "patch_type": "fix"}

        prompt = self._fit_prompt(
            render,
            history=[
                HistoryEntry("ancestor", self._age(p), i, p)
                for i, p in enumerate(ancestors)
            ],
            parent=incorrect_program,
            has_error=bool(
                error_output_section or
                (self.use_text_feedback and incorrect_program.text_feedback)
            ),
            initial_patch_type="fix",
            # The fix reply is the WHOLE program (applied as a full rewrite), so the
            # model must see all of it: never truncate the program in fix mode.
            allow_truncation=False,
        )

        patch_type = "fix"
        logger.info(
            f"Generated FIX prompt for incorrect program "
            f"(Gen: {incorrect_program.generation}, "
            f"Score: {incorrect_program.combined_score or 0.0:.4f}, "
            f"Ancestors: {len(ancestors)})"
        )

        return (
            prompt["system"],
            prompt["user"],
            patch_type,
        )


def _override_probs(patch_types, probs, overrides):
    """Fix the probabilities of the operators in ``overrides`` and rescale the
    others to fill the remaining mass (keeping their relative weights)."""
    probs = [float(p) for p in probs]
    fixed = {t: max(0.0, float(v)) for t, v in overrides.items() if t in patch_types}
    fixed_mass = min(1.0, sum(fixed.values()))
    rest = sum(p for t, p in zip(patch_types, probs) if t not in fixed)
    out = []
    for t, p in zip(patch_types, probs):
        if t in fixed:
            out.append(fixed[t])
        else:
            out.append((1.0 - fixed_mass) * (p / rest) if rest > 0 else 0.0)
    total = sum(out)
    if total <= 0:
        return [1.0 / len(out)] * len(out)
    return [p / total for p in out]
