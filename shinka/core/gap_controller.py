"""Gap-guided operator choice (next_ideas.md, idea 4).

One rule that behaves differently per task without task-specific settings.
The signal is the portfolio gap over the stored programs::

    gap = (mean_i max_p score_p,i  -  best mean) / best mean

(computed by ``ComplementaryArchive.gap``, idea 3).

  complement  gap > ``gap_threshold``: the population holds strengths no single
              program has. Crossover with a complementary partner is drawn at
              ``complement_cross_prob``. If this also goes ``2 * window``
              evaluations without a record, switch to explore.
  explore     gap <= threshold (or one instance), and no new record in the last
              ``window`` evaluations: refinement has stalled. The
              family-changing operator (``family_rewrite`` if configured, else
              ``full``) is drawn at ``explore_prob``.
  default     otherwise: the configured operator mix (idea 3 still applies its
              own partner rule inside crossover).

Smooth mode (``rate="smooth"``, used by the instance-aware method): no modes and
no exploration. Whenever a complementary partner exists, crossover is drawn at::

    cross_prob = max(base, cross_max * gap / (gap + gap_half))

so the rate grows with how much the population's per-instance strengths exceed
the best single program (``gap_half`` = gap at which half of ``cross_max`` is
reached) and falls back to the configured rate when the gap closes.

Expected behaviour from the stored runs (threshold mode): signal and cloudcast spend most of the
run in ``complement``; prism, circle and heilbronn switch to ``explore`` once
they stall. Decisions go to ``<results_dir>/operator_mode.jsonl``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


class GapController:
    def __init__(
        self,
        archive: Any,  # ComplementaryArchive
        patch_types: List[str],
        gap_threshold: float = 0.01,
        window: int = 40,
        complement_cross_prob: float = 0.35,
        explore_prob: float = 0.5,
        log_path: Optional[str] = None,
        rate: str = "threshold",  # "threshold" (idea 4) | "smooth"
        explore: bool = True,
        cross_max: float = 0.5,
        gap_half: float = 0.01,
        base_cross_prob: float = 0.0,
    ):
        self.archive = archive
        self.patch_types = list(patch_types)
        self.gap_threshold = gap_threshold
        self.window = window
        self.complement_cross_prob = complement_cross_prob
        self.explore_prob = explore_prob
        self.explore_op = (
            "family_rewrite" if "family_rewrite" in self.patch_types
            else ("full" if "full" in self.patch_types else None)
        )
        if not explore:
            self.explore_op = None
        self.rate = rate
        self.cross_max = float(cross_max)
        self.gap_half = max(1e-9, float(gap_half))
        self.base_cross_prob = float(base_cross_prob)
        self.log_path = Path(log_path) if log_path else None
        self.best: Optional[float] = None
        self.evaluated = 0
        self.last_record_at = 0  # evaluation count at the last new best
        self._gap: Optional[float] = None
        self._mode_counts: Dict[str, int] = {}
        self._last_mode: Optional[str] = None

    # ------------------------------------------------------------ #
    def observe(self, program: Any) -> None:
        """Call for every evaluated program (after the archive has it)."""
        self.evaluated += 1
        if getattr(program, "correct", False):
            s = getattr(program, "combined_score", None)
            if s is not None and (self.best is None or float(s) > self.best):
                self.best = float(s)
                self.last_record_at = self.evaluated
        self._gap = None  # recompute lazily

    def gap(self) -> float:
        if self._gap is None:
            g = self.archive.gap() if self.archive is not None else None
            self._gap = float(g) if g is not None else 0.0
        return self._gap

    def stalled(self) -> bool:
        return self.evaluated - self.last_record_at >= self.window

    def smooth_cross_prob(self) -> float:
        g = max(0.0, self.gap())
        return max(self.base_cross_prob, self.cross_max * g / (g + self.gap_half))

    def mode(self) -> str:
        if self.rate == "smooth":
            return "complement" if self.gap() > 0 else "default"
        since = self.evaluated - self.last_record_at
        can_explore = self.explore_op is not None
        if self.gap() > self.gap_threshold:
            # Complementary crossover gets twice the patience; if it too stops
            # producing records, the gap is not closable by recombination
            # (e.g. prism, capped at 26.18 on train) and we explore instead.
            if can_explore and since >= 2 * self.window:
                return "explore"
            return "complement"
        if can_explore and since >= self.window:
            return "explore"
        return "default"

    def decide(self, generation: int) -> Dict[str, Any]:
        """Return the mode and the sampler arguments for one proposal."""
        mode = self.mode()
        out: Dict[str, Any] = {"mode": mode, "gap": round(self.gap(), 6),
                               "since_record": self.evaluated - self.last_record_at}
        if self.rate == "smooth":
            out["cross_prob"] = round(self.smooth_cross_prob(), 4)
        elif mode == "complement":
            out["cross_prob"] = self.complement_cross_prob
        elif mode == "explore":
            out["operator_probs"] = {self.explore_op: self.explore_prob}
        self._mode_counts[mode] = self._mode_counts.get(mode, 0) + 1
        key = (mode, out.get("cross_prob"))
        if key != self._last_mode:
            self._log("mode", generation=generation, **out)
            self._last_mode = key
        return out

    def summary(self) -> Dict[str, Any]:
        return {"mode_counts": dict(self._mode_counts), "gap": self.gap(),
                "since_record": self.evaluated - self.last_record_at}

    def _log(self, event: str, **payload: Any) -> None:
        if self.log_path is None:
            return
        try:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"time": time.time(), "event": event, **payload}) + "\n")
        except OSError:
            pass
