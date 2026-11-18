"""Default context builder for SkyDiscover.

Builds LLM prompts with the following structure:

System message:
    Role/instructions loaded from config or template override.

User message (populated from a template, all templates share this layout):
    1. Metrics & focus areas   — current combined_score + per-metric breakdown,
                                 and suggested improvement directions.
    2. Previous attempts        — top recent programs with their changes, metrics,
                                 and whether they improved/regressed.
    3. context programs     — other programs from the database
                                 shown with their metrics and code.
    4. Current program          — the current program's code, metrics, score
                                 breakdown, and evaluator feedback (if any).
    5. Task instructions        — how to respond (diff format, full rewrite, or
                                 image generation depending on the template).

Each section is formatted by a dedicated helper (_format_metrics,
_format_previous_attempts, _format_other_context_programs, _format_current_program).
"""

import dataclasses
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from skydiscover.optimize.config import Config
from skydiscover.optimize.context_builder.base import ContextBuilder
from skydiscover.optimize.context_builder.prompt_budget import (
    BudgetPlan,
    HistoryEntry,
    PromptBudgeter,
    TokenCounter,
)
from skydiscover.optimize.context_builder.utils import TemplateManager, format_artifacts, prog_attr
from skydiscover.optimize.search.base_database import Program

logger = logging.getLogger(__name__)

_TEMPLATES_DIR = str(Path(__file__).parent / "templates")
_TEXT_LANGUAGES = {"text", "prompt", "text/plain"}


def _filter_other_metrics(metrics: dict) -> dict:
    return {k: v for k, v in metrics.items() if k not in {"combined_score", "error"}}


class DefaultContextBuilder(ContextBuilder):
    """
    Builds LLM prompts from current program, metrics, and context programs.
    """

    def __init__(self, config: Config):
        super().__init__(config)
        self.system_template_override = None
        self.user_template_override = None
        self.template_manager = TemplateManager(_TEMPLATES_DIR, self.context_config.template_dir)

        # Prompt budgeting (opt-in). ``last_budget_report`` describes the most recent
        # build_prompt() call; the controller reads it right after the call.
        self.last_budget_report: Optional[Dict[str, Any]] = None
        self._budgeter: Optional[PromptBudgeter] = None
        if getattr(self.context_config, "prompt_budget_enabled", False):
            cc = self.context_config
            self._budgeter = PromptBudgeter(
                max_input_tokens=cc.prompt_budget_input_tokens,
                counter=TokenCounter(
                    chars_per_token=cc.prompt_budget_chars_per_token,
                    tokenizer_path=cc.prompt_budget_tokenizer,
                ),
                min_history_keep=cc.prompt_budget_min_history_keep,
            )
            logger.info(
                "Prompt budget ON: max_input_tokens=%d (%s)",
                self._budgeter.max_input_tokens,
                "exact tokenizer" if self._budgeter.counter.exact else
                f"~{cc.prompt_budget_chars_per_token} chars/token estimate",
            )

    def set_templates(
        self, system_template: Optional[str] = None, user_template: Optional[str] = None
    ) -> None:
        """Override the default system/user template keys.

        Pass None for either argument to keep the current value.
        """
        self.system_template_override = system_template
        self.user_template_override = user_template
        logger.debug(f"Templates set: system={system_template}, user={user_template}")

    # ------------------------------------------------------------------
    # Main Prompt Builder
    # ------------------------------------------------------------------

    def build_prompt(
        self,
        current_program: Union[Program, Dict[str, Program]],
        context: Dict[str, Any] = None,
        **kwargs: Any,
    ) -> Dict[str, str]:
        """
        Build a prompt dict with "system" and "user" keys.

        Args:
            current_program: Program or {info: Program} to evolve from.
            context: optional dict with program_metrics, other_context_programs,
                previous_programs, etc.

        Returns:
            {"system": str, "user": str} ready for LLM.generate().

        With ``prompt.prompt_budget_enabled`` the prompt is additionally kept under
        the input-token budget (see ``prompt_budget.py``); the decision is left in
        ``self.last_budget_report``. Otherwise the prompt is built exactly as before.
        """
        context = context or {}
        self.last_budget_report = None
        if self._budgeter is None:
            return self._render_prompt(current_program, context, **kwargs)
        return self._build_budgeted_prompt(current_program, context, **kwargs)

    def _render_prompt(
        self,
        current_program: Union[Program, Dict[str, Program]],
        context: Dict[str, Any],
        *,
        compact_history: bool = False,
        program_char_limit: Optional[int] = None,
        history_omitted: bool = False,
        **kwargs: Any,
    ) -> Dict[str, str]:
        """Render the prompt from ``context``.

        The keyword-only arguments are only used by the prompt budgeter:
        compact_history      -- one-liners instead of full programs / failed attempts
        program_char_limit   -- truncate the current program to this many chars
        history_omitted      -- say so instead of "No previous attempts yet."
        """
        # EXPERIENCES: information needed from the database
        program_metrics = context.get("program_metrics", {})
        other_context_programs = context.get("other_context_programs", {})
        previous_programs = context.get("previous_programs", [])

        # Information needed from the config
        language = self.config.language or "python"
        diff_based_generation = self.config.diff_based_generation

        # Format experiences
        metrics_str = self._format_metrics(program_metrics)
        previous_attempts_section = self._format_previous_attempts(
            context.get("shown_previous_programs", previous_programs)
        )
        if history_omitted and not context.get("shown_previous_programs", previous_programs):
            previous_attempts_section = "Previous attempts omitted to fit the context window."
        other_context_section = self._format_other_context_programs(
            other_context_programs, language, compact=compact_history
        )
        current_program_section = self._format_current_program(
            self._truncate_current_program(current_program, program_char_limit), language
        )
        has_current_program = bool(current_program_section)

        if isinstance(current_program, dict) and current_program:
            actual_program = list(current_program.values())[0]
            current_solution = prog_attr(actual_program, "solution")
        else:
            current_solution = prog_attr(current_program, "solution")

        improvement_areas = self._identify_improvement_areas(
            current_solution, program_metrics, previous_programs
        )

        if context.get("errors"):
            other_context_section += self._format_failed_attempts(
                context["errors"], language, compact=compact_history
            )

        evaluator_timeout = getattr(self.config.evaluator, "timeout", None)
        timeout_warning = (
            f"- Time limit: Programs should complete execution within {evaluator_timeout} seconds; otherwise, they will timeout."
            if evaluator_timeout
            else ""
        )

        user_template_key = self._select_template_key(
            language, diff_based_generation, has_current_program
        )
        user_template = self.template_manager.get_template(user_template_key)

        user_message = user_template.format(
            current_program=current_program_section,
            metrics=metrics_str,
            previous_attempts=previous_attempts_section,
            other_context_programs=other_context_section,
            improvement_areas=improvement_areas,
            language=language,
            timeout_warning=timeout_warning,
            **kwargs,
        )

        return {"system": self._get_system_message(), "user": user_message}

    # ------------------------------------------------------------------
    # Prompt budgeting
    # ------------------------------------------------------------------

    def _build_budgeted_prompt(
        self,
        current_program: Union[Program, Dict[str, Program]],
        context: Dict[str, Any],
        **kwargs: Any,
    ) -> Dict[str, str]:
        """Build the prompt, degrading it level by level until it fits the budget.

        Sections and their priority (kept longest first):
          system_instructions  system message + template format rules (never dropped)
          current_program      parent code, metrics, evaluator feedback
          last_error           most recent failed attempt of this iteration
          history_entries      inspiration programs, top previous attempts and the
                               older failed attempts; dropped oldest first
        """
        parent = (
            list(current_program.values())[0]
            if isinstance(current_program, dict) and current_program
            else current_program
        )

        errors = list(context.get("errors") or [])
        last_error = errors[-1:]  # most recent failure
        older_errors = errors[:-1]

        # ---- collect history entries (each one is independently droppable) ----
        entries: List[HistoryEntry] = []
        seq = 0
        other = context.get("other_context_programs") or {}
        groups = other.items() if isinstance(other, dict) else [("", other)]
        for label, programs in groups:
            for program in programs or []:
                if program is None:
                    continue
                entries.append(
                    HistoryEntry(
                        "context_program",
                        float(prog_attr(program, "iteration_found", 0) or 0),
                        seq,
                        program,
                        label,
                    )
                )
                seq += 1

        previous_programs = context.get("previous_programs") or []
        shown_previous = sorted(
            previous_programs,
            key=lambda p: prog_attr(p, "metrics", {}).get("combined_score", 0.0),
            reverse=True,
        )[:3]
        for program in shown_previous:
            entries.append(
                HistoryEntry(
                    "previous_attempt",
                    float(prog_attr(program, "iteration_found", 0) or 0),
                    seq,
                    program,
                )
            )
            seq += 1

        newest = max([e.age for e in entries], default=0.0) + 1.0
        for attempt in older_errors:
            n = attempt.get("metadata", {}).get("attempt_number", seq)
            entries.append(HistoryEntry("failed_attempt", newest, seq, attempt, str(n)))
            seq += 1

        def render(plan: BudgetPlan) -> Dict[str, str]:
            # The same Program can be both an inspiration and a previous attempt, so
            # membership is tracked per kind.
            kept = {(e.kind, id(e.payload)) for e in plan.history}
            # Rebuild the context keeping the original order within each group.
            if isinstance(other, dict):
                kept_other = {
                    label: [p for p in (programs or []) if ("context_program", id(p)) in kept]
                    for label, programs in other.items()
                }
            else:
                kept_other = [p for p in other if ("context_program", id(p)) in kept]
            shown_prev = [p for p in shown_previous if ("previous_attempt", id(p)) in kept]
            shown_errors = [a for a in older_errors if ("failed_attempt", id(a)) in kept]
            if plan.include_last_error:
                shown_errors = shown_errors + last_error
            ctx = dict(context)
            ctx["other_context_programs"] = kept_other
            ctx["shown_previous_programs"] = shown_prev
            ctx["errors"] = shown_errors
            return self._render_prompt(
                current_program,
                ctx,
                compact_history=plan.compact_history,
                program_char_limit=plan.program_char_limit,
                history_omitted=len(plan.history) < len(entries) and not plan.compact_history,
                **kwargs,
            )

        result = self._budgeter.fit(
            render,
            entries,
            has_error=bool(last_error),
            program_chars=len(prog_attr(parent, "solution") or ""),
        )
        report = result["report"]
        report["history_by_kind"] = {
            k: sum(1 for e in entries if e.kind == k)
            for k in ("context_program", "previous_attempt", "failed_attempt")
        }
        self.last_budget_report = report
        if report["action"] != "full":
            logger.info(
                "Prompt budget: %s (~%d -> ~%d tokens, budget %d, history %d/%d kept)",
                report["action"],
                report["tokens_full"],
                report["tokens_final"],
                report["budget_tokens"],
                report["history_kept"],
                report["history_total"],
            )
        return result["prompt"]

    @staticmethod
    def _truncate_current_program(
        current_program: Union[Program, Dict[str, Program]], char_limit: Optional[int]
    ):
        """Return the current program with its code cut to ``char_limit`` chars.

        Only the text shown to the model is cut: diffs are applied to the real,
        untruncated parent, so SEARCH blocks that quote the visible part still match.
        """
        if char_limit is None or not current_program:
            return current_program

        def cut(program):
            solution = prog_attr(program, "solution") or ""
            if len(solution) <= char_limit:
                return program
            head = solution[:char_limit]
            if "\n" in head:
                head = head[: head.rindex("\n")]  # whole lines only
            omitted = solution.count("\n") - head.count("\n")
            head += (
                f"\n# ... [{omitted} more lines of the program omitted to fit the context "
                "window; only quote the code shown above in SEARCH blocks] ..."
            )
            if isinstance(program, dict):
                return {**program, "solution": head}
            return dataclasses.replace(program, solution=head)

        if isinstance(current_program, dict):
            return {k: cut(v) for k, v in current_program.items()}
        return cut(current_program)

    def _select_template_key(
        self, language: str, diff_based: bool, has_current_program: bool = True
    ) -> str:
        """Pick template: override > auto (from_scratch / image / diff / full rewrite)."""
        if self.user_template_override:
            return self.user_template_override

        if not has_current_program:
            return "from_scratch_user_message"

        if language == "image":
            return "image_user_message"

        if diff_based:
            return "diff_user_message"

        if language.lower() in _TEXT_LANGUAGES:
            return "full_rewrite_prompt_opt_user_message"
        return "full_rewrite_user_message"

    def _get_system_message(self) -> str:
        """Return system message from override, template, or raw config string."""
        if self.system_template_override:
            return self.template_manager.get_template(self.system_template_override)
        system_msg = self.context_config.system_message
        if system_msg in self.template_manager.templates:
            return self.template_manager.get_template(system_msg)
        return system_msg

    # ------------------------------------------------------------------
    # Formatting helpers
    # ------------------------------------------------------------------

    def _format_current_program(
        self, current_program: Union[Program, Dict[str, Program]], language: str
    ) -> str:
        """Format parent program with heading, score breakdown, code, and feedback.

        Returns empty string when there is no current program so the heading
        is omitted entirely from the rendered prompt.
        """
        if not current_program:
            return ""

        if isinstance(current_program, dict):
            info = list(current_program.keys())[0]
            program = list(current_program.values())[0]
        else:
            info = ""
            program = current_program

        solution = prog_attr(program, "solution")
        metrics = prog_attr(program, "metrics", {})

        lines = ["# Current Solution\n"]
        if info:
            lines.append(f"\n{info}\n")

        lines.append("\n## Program Information\n")
        if metrics:
            combined = metrics.get("combined_score")
            if combined is not None and isinstance(combined, (int, float)):
                lines.append(f"combined_score: {combined:.4f}\n")

            error = metrics.get("error")
            if error:
                lines.append(f"error: {error}\n")

            other_metrics = _filter_other_metrics(metrics)
            if other_metrics:
                lines.append("Score breakdown:")
                for key, value in other_metrics.items():
                    if isinstance(value, float):
                        lines.append(f"\n  - {key}: {value:.4f}")
                    elif isinstance(value, (int, str, bool)):
                        lines.append(f"\n  - {key}: {value}")
                lines.append("\n")

        if language != "image":
            lines.append(f"\n```{language}\n{solution}\n```\n")

        feedback_section = format_artifacts(program, heading="##")
        if feedback_section:
            lines.append(feedback_section)

        return "".join(lines)

    def _db_config(self):
        return getattr(self.config.search, "database", None)

    def _is_multiobjective_enabled(self) -> bool:
        return bool(getattr(self._db_config(), "pareto_objectives", None) or [])

    def _objective_descriptions(self) -> List[str]:
        db_config = self._db_config()
        higher_is_better = getattr(db_config, "higher_is_better", None) or {}
        descriptions = []
        for objective in getattr(db_config, "pareto_objectives", None) or []:
            direction = "maximize" if higher_is_better.get(objective, True) else "minimize"
            descriptions.append(f"{objective} ({direction})")
        return descriptions

    def _identify_improvement_areas(
        self,
        current_program: str,
        metrics: Dict[str, float],
        previous_programs: List[Program],
    ) -> str:
        """Generate bullet points: score trend vs previous attempt, simplification hint."""
        improvement_areas = []

        if self._is_multiobjective_enabled():
            improvement_areas.append(
                "Focus on Pareto trade-offs across: " + ", ".join(self._objective_descriptions())
            )
            for objective in getattr(self._db_config(), "pareto_objectives", None) or []:
                if objective in metrics and isinstance(metrics[objective], (int, float)):
                    improvement_areas.append(f"Current {objective}: {metrics[objective]:.4f}")

        current_score = metrics.get("combined_score", 0.0)
        if not isinstance(current_score, (int, float)):
            try:
                current_score = float(current_score)
            except (ValueError, TypeError):
                current_score = 0.0

        if previous_programs:
            prev = previous_programs[-1]
            prev_metrics = prog_attr(prev, "metrics", {})
            prev_score = prev_metrics.get("combined_score", 0.0)
            if not isinstance(prev_score, (int, float)):
                try:
                    prev_score = float(prev_score)
                except (ValueError, TypeError):
                    prev_score = 0.0

            if current_score > prev_score:
                improvement_areas.append(
                    f"Combined score improved: {prev_score:.4f} → {current_score:.4f}"
                )
            elif current_score < prev_score:
                improvement_areas.append(
                    f"Combined score declined: {prev_score:.4f} → {current_score:.4f}. Consider revising recent changes."
                )
            elif abs(current_score - prev_score) < 1e-6:
                improvement_areas.append(f"Combined score unchanged at {current_score:.4f}")

        threshold = self.context_config.suggest_simplification_after_chars
        if threshold and len(current_program) > threshold:
            improvement_areas.append(
                f"Solution is long (>{threshold} chars); consider simplifying while preserving quality"
            )

        if not improvement_areas:
            improvement_areas.append("Focus on improving the combined_score")

        return "\n".join(f"- {area}" for area in improvement_areas)

    @staticmethod
    def _one_line_summary(program: Any, max_chars: int = 200) -> str:
        """One line describing a program: what changed, else its docstring, else its size."""
        metadata = prog_attr(program, "metadata", {}) or {}
        changes = metadata.get("changes")
        text = ""
        if isinstance(changes, str) and changes.strip() and changes.strip() != "Unknown changes":
            text = changes.strip().splitlines()[0]
        if not text:
            solution = prog_attr(program, "solution") or ""
            for raw in solution.splitlines():
                line = raw.strip().strip('"\'#').strip()
                if len(line) > 15 and not line.startswith(("import ", "from ")):
                    text = line
                    break
            n_lines = solution.count("\n") + 1
            text = f"{text} ({n_lines} lines)" if text else f"{n_lines}-line program"
        return text if len(text) <= max_chars else text[: max_chars - 3] + "..."

    def _format_single_context_program(
        self, program: Program, index: int, language: str, lines: list, compact: bool = False
    ) -> None:
        """Append one context program's header, metrics, and code to lines."""
        if program is None:
            return

        solution = prog_attr(program, "solution")
        metrics = prog_attr(program, "metrics", {})

        if compact:
            combined = metrics.get("combined_score") if metrics else None
            score = (
                f" (combined_score: {combined:.4f})"
                if isinstance(combined, (int, float))
                else ""
            )
            lines.append(f"- Program {index}{score}: {self._one_line_summary(program)}\n")
            return

        combined = metrics.get("combined_score") if metrics else None
        if combined is not None and isinstance(combined, (int, float)):
            lines.append(f"### Program {index} (combined_score: {combined:.4f})\n")
        else:
            lines.append(f"### Program {index}\n")

        if metrics:
            error = metrics.get("error")
            if error:
                lines.append(f"- error: {error}\n")

            other_metrics = _filter_other_metrics(metrics)
            if other_metrics:
                lines.append("Score breakdown:")
                for key, value in other_metrics.items():
                    if isinstance(value, float):
                        lines.append(f"  - {key}: {value:.4f}")
                    elif isinstance(value, (int, str, bool)):
                        lines.append(f"  - {key}: {value}")
                lines.append("\n")

        if language != "image":
            lines.append(f"\n```{language}\n{solution}\n```\n")
        lines.append("\n")

    def _format_other_context_programs(
        self,
        other_context_programs: Union[List[Program], Dict[str, List[Program]]],
        language: str,
        compact: bool = False,
    ) -> str:
        """Format all context programs, grouped by key when dict-wrapped.

        ``compact`` renders one line per program instead of its full code.
        """
        if not other_context_programs:
            return ""

        lines = []
        if isinstance(other_context_programs, dict):
            for label, programs in other_context_programs.items():
                if not programs:
                    continue
                lines.append(f"\n## {label or 'Other Context Solutions'}\n")
                lines.append(
                    "These programs represent diverse approaches and creative solutions that may be relevant to the current task:\n\n"
                )
                for i, program in enumerate(programs, start=1):
                    self._format_single_context_program(program, i, language, lines, compact)
        else:
            lines.append(
                "These programs represent diverse approaches and creative solutions that may inspire new ideas:\n"
            )
            for i, program in enumerate(other_context_programs, start=1):
                self._format_single_context_program(program, i, language, lines, compact)

        return "".join(lines)

    def _format_failed_attempts(self, errors: list, language: str, compact: bool = False) -> str:
        """Format failed retry attempts for the prompt (``compact``: error line only)."""
        lines = ["\n## ❌ Previous Failed Attempts (this retry):\n"]
        lines.append("The following attempts failed. Avoid these errors:\n\n")
        for attempt in errors:
            err_msg = attempt.get("metadata", {}).get("error", "Unknown error")
            attempt_num = attempt.get("metadata", {}).get("attempt_number", "?")
            if compact:
                first = str(err_msg).strip().splitlines()[0] if str(err_msg).strip() else ""
                lines.append(f"- Attempt {attempt_num} failed: {first[:200]}\n")
                continue
            lines.append(f"### Attempt {attempt_num}:\n")
            lines.append(f"**Error:** {err_msg}\n")

            failed_solution = attempt.get("solution", "")
            llm_response = attempt.get("llm_response", "")

            if "SEARCH" in err_msg and llm_response:
                if len(llm_response) > 1500:
                    llm_response = llm_response[:1500] + "\n... (truncated)"
                lines.append(f"**Your response that failed:**\n```\n{llm_response}\n```\n\n")
            elif failed_solution:
                if len(failed_solution) > 1500:
                    failed_solution = failed_solution[:1500] + "\n... (truncated)"
                lines.append(
                    f"**Generated solution that failed:**\n```{language}\n{failed_solution}\n```\n"
                )

                traceback_str = attempt.get("metadata", {}).get("traceback", "")
                if traceback_str:
                    if len(traceback_str) > 800:
                        traceback_str = "... (truncated)\n" + traceback_str[-800:]
                    lines.append(f"**Traceback:**\n```\n{traceback_str}\n```\n\n")
                else:
                    lines.append("\n")
        return "".join(lines)

    def _format_previous_attempts(
        self, previous_programs: List[Program], num_previous_attempts: int = 3
    ) -> str:
        """Format top N previous attempts with their changes, metrics, and outcome."""
        if not previous_programs:
            return "No previous attempts yet."

        try:
            previous_attempt_template = self.template_manager.get_template("previous_attempt")
        except (ValueError, KeyError):
            previous_attempt_template = "### Attempt {attempt_number}\n- Changes: {changes}\n- Metrics: {performance}\n- Outcome: {outcome}"

        previous_programs = sorted(
            previous_programs,
            key=lambda p: prog_attr(p, "metrics", {}).get("combined_score", 0.0),
            reverse=True,
        )
        selected = previous_programs[: min(num_previous_attempts, len(previous_programs))]

        lines = []
        for i, program in enumerate(reversed(selected)):
            attempt_number = len(selected) - i
            metadata = prog_attr(program, "metadata", {}) or {}
            metrics = prog_attr(program, "metrics", {}) or {}

            changes = metadata.get("changes", "Unknown changes")
            performance_parts = []
            for name, value in metrics.items():
                if isinstance(value, (int, float)):
                    try:
                        performance_parts.append(f"{name}: {value:.4f}")
                    except (ValueError, TypeError):
                        performance_parts.append(f"{name}: {value}")
                else:
                    performance_parts.append(f"{name}: {value}")
            performance_str = ", ".join(performance_parts) if performance_parts else "No metrics"

            parent_metrics = metadata.get("parent_metrics", {})
            outcome = self._determine_outcome(metrics, parent_metrics)

            lines.append(
                previous_attempt_template.format(
                    attempt_number=attempt_number,
                    changes=changes,
                    performance=performance_str,
                    outcome=outcome,
                )
                + "\n\n"
            )

        return "".join(lines)

    @staticmethod
    def _determine_outcome(program_metrics: Dict[str, Any], parent_metrics: Dict[str, Any]) -> str:
        """Compare combined_score to parent: 'Improvement', 'Regression', or 'No change'."""
        prog_value = program_metrics.get("combined_score")
        parent_value = parent_metrics.get("combined_score", 0)
        if isinstance(prog_value, (int, float)) and isinstance(parent_value, (int, float)):
            if prog_value > parent_value:
                return "Improvement in combined_score"
            elif prog_value < parent_value:
                return "Regression in combined_score"
        return "No change in combined_score"

    def _format_metrics(self, metrics: Dict[str, float]) -> str:
        """Format metrics: combined_score first, then error, then per-metric breakdown."""
        if not metrics:
            return "No metrics available"

        lines = []
        combined_score = metrics.get("combined_score")
        if combined_score is not None:
            lines.append(f"- combined_score: {combined_score:.4f}")

        error = metrics.get("error")
        if error:
            lines.append(f"- error: {error}")

        other_metrics = _filter_other_metrics(metrics)
        if other_metrics:
            lines.append("")
            lines.append("Metrics:")
            for key, value in other_metrics.items():
                if isinstance(value, float):
                    lines.append(f"  - {key}: {value:.4f}")
                elif isinstance(value, (int, str, bool)):
                    lines.append(f"  - {key}: {value}")

        return "\n".join(lines) if lines else "No metrics available"
