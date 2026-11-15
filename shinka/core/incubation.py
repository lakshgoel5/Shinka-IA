"""Protected incubation for new algorithm families (next_ideas.md, idea 2).

A new family is an unpolished prototype. Competing on raw score against a tuned
incumbent it gets almost no parent draws and dies before any refinement. This
module gives each new family a few guaranteed refinement steps first.

Lifecycle of a family (canonical name, see ``FamilyCanonicalizer``):

  birth       a ``family_rewrite`` or ``full`` child whose family has fewer than
              ``m`` evaluated members, and which is invalid or below the best
              score seen so far. It starts incubating (or waits in a queue when
              ``max_active`` families already incubate).
  incubating  the next proposals take their parent from this family: its best
              valid member with a ``diff`` edit, or, if no member is valid yet,
              its latest invalid member in fix mode (the model sees the failed
              code and the evaluator error). Every evaluated child counts toward
              ``m``; the birth counts as the first.
  graduated   after ``m`` members the family joins normal selection; its best
              valid member gets a protected archive slot (one per family).
  retired     a family whose best after incubation is below the median best of
              all graduated families, or that never produced a valid program.
              It is not incubated again and is marked as retired in the
              family_rewrite prompt.

Caps: at most ``max_active`` families incubate at once, and incubation uses at
most ``budget_frac`` of the evaluations (both overall and so far).

All decisions go to ``<results_dir>/incubation.jsonl``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import statistics
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Deque, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

BIRTH_PATCH_TYPES = ("family_rewrite", "full")


def _meta(program: Any) -> Dict[str, Any]:
    meta = getattr(program, "metadata", None) or {}
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except Exception:
            meta = {}
    return meta


# --------------------------------------------------------------------------- #
# Family canonicalisation
# --------------------------------------------------------------------------- #
CANON_SYSTEM = (
    "You maintain a catalogue of algorithm families for an automated search. "
    "Two programs belong to the same family when they use the same core "
    "algorithmic idea (same solver/metaheuristic/construction/decomposition), "
    "even if parameters, helper code or names differ."
)

CANON_USER = """Existing families:
{families}

A new program declares the family `{raw}`.
Its description: {description}

Does this program belong to one of the existing families, or is it a new family?
Answer with exactly one line: `<FAMILY>existing_family_name</FAMILY>` using a name
from the list above, or `<FAMILY>NEW</FAMILY>`."""


class FamilyCanonicalizer:
    """Maps raw ``# FAMILY:`` names onto a small set of canonical families.

    One LLM call per unseen raw name (free under the evaluation budget); the
    answer is cached. ``query`` is an async callable ``(system, user) -> str``.
    """

    def __init__(
        self,
        query: Optional[Callable[[str, str], Awaitable[Optional[str]]]] = None,
        max_listed: int = 40,
    ):
        self.query = query
        self.max_listed = max_listed
        self.raw_to_canon: Dict[str, str] = {}
        self.descriptions: Dict[str, str] = {}  # canonical -> one-line summary
        self.calls = 0
        self._lock = asyncio.Lock()

    def register(self, raw: str, canonical: str, description: Optional[str] = None):
        if not raw or not canonical:
            return
        self.raw_to_canon[raw] = canonical
        if canonical not in self.descriptions:
            self.descriptions[canonical] = _one_line(description) or canonical
        self.raw_to_canon.setdefault(canonical, canonical)

    async def canonicalize(self, raw: Optional[str], description: Optional[str]) -> Optional[str]:
        if not raw:
            return raw
        if raw in self.raw_to_canon:
            return self.raw_to_canon[raw]
        async with self._lock:
            if raw in self.raw_to_canon:  # resolved while we waited
                return self.raw_to_canon[raw]
            canon = raw
            if self.descriptions and self.query is not None:
                canon = await self._ask(raw, description) or raw
            self.register(raw, canon, description)
            return canon

    async def _ask(self, raw: str, description: Optional[str]) -> Optional[str]:
        names = list(self.descriptions.items())[-self.max_listed:]
        families = "\n".join(f"- `{n}`: {d}" for n, d in names)
        user = CANON_USER.format(
            families=families, raw=raw, description=_one_line(description) or "(none)"
        )
        self.calls += 1
        try:
            reply = await self.query(CANON_SYSTEM, user)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Family canonicalisation call failed: {e}")
            return None
        m = re.search(r"<FAMILY>\s*`?([^<`]+?)`?\s*</FAMILY>", reply or "")
        if not m:
            return None
        ans = m.group(1).strip()
        if ans.upper() == "NEW":
            return raw
        return ans if ans in self.descriptions else None


def _one_line(text: Optional[str], limit: int = 160) -> str:
    if not text:
        return ""
    line = " ".join(str(text).split())
    return line[:limit]


# --------------------------------------------------------------------------- #
# Incubation manager
# --------------------------------------------------------------------------- #
@dataclass
class FamilyState:
    name: str
    status: str = "normal"  # normal | queued | incubating | graduated | retired
    seen: int = 0  # evaluated programs of this family, any operator
    members: int = 0  # evaluated incubation members (birth included)
    inflight: int = 0  # incubation proposals assigned, not yet evaluated
    best_id: Optional[str] = None
    best_score: Optional[float] = None
    last_invalid_id: Optional[str] = None
    birth_id: Optional[str] = None
    birth_generation: Optional[int] = None
    protected_id: Optional[str] = None
    retire_reason: Optional[str] = None


@dataclass
class Assignment:
    family: str
    parent_id: str
    mode: str  # "diff" | "fix"


class IncubationManager:
    def __init__(
        self,
        m: int = 4,
        max_active: int = 2,
        budget_frac: float = 0.3,
        total_budget: int = 500,
        log_path: Optional[str] = None,
    ):
        self.m = m
        self.max_active = max_active
        self.budget_frac = budget_frac
        self.total_budget = total_budget
        self.log_path = Path(log_path) if log_path else None
        self.families: Dict[str, FamilyState] = {}
        self.queue: Deque[str] = deque()
        self.best_score: Optional[float] = None
        self.evaluated = 0
        self.incubation_used = 0  # incubation proposals assigned so far
        self.assigned_by_generation: Dict[int, str] = {}
        self._rr = 0  # round robin over active families
        self.replaying = False

    # ---------------------------------------------------------------- #
    def _fam(self, name: str) -> FamilyState:
        if name not in self.families:
            self.families[name] = FamilyState(name=name)
        return self.families[name]

    def active(self) -> List[FamilyState]:
        return [f for f in self.families.values() if f.status == "incubating"]

    def _log(self, event: str, **payload: Any) -> None:
        if self.log_path is None or self.replaying:
            return
        rec = {"time": time.time(), "event": event, **payload}
        try:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, default=str) + "\n")
        except OSError:
            pass

    # ---------------------------------------------------------------- #
    def next_assignment(self, generation: int) -> Optional[Assignment]:
        """Pick the incubation parent for the proposal at ``generation``, if any."""
        if generation in self.assigned_by_generation:
            fam = self.families.get(self.assigned_by_generation[generation])
            return self._assignment_for(fam) if fam else None
        if self.incubation_used + 1 > self.budget_frac * self.total_budget:
            return None
        if self.incubation_used + 1 > self.budget_frac * max(generation, 1) + self.m:
            return None
        candidates = [
            f for f in self.active() if f.members + f.inflight < self.m
        ]
        if not candidates:
            return None
        fam = candidates[self._rr % len(candidates)]
        self._rr += 1
        a = self._assignment_for(fam)
        if a is None:
            return None
        fam.inflight += 1
        self.incubation_used += 1
        self.assigned_by_generation[generation] = fam.name
        self._log("assign", generation=generation, family=fam.name,
                  parent_id=a.parent_id, mode=a.mode,
                  members=fam.members, inflight=fam.inflight)
        return a

    @staticmethod
    def _assignment_for(fam: FamilyState) -> Optional[Assignment]:
        if fam.best_id:
            return Assignment(fam.name, fam.best_id, "diff")
        if fam.last_invalid_id:
            return Assignment(fam.name, fam.last_invalid_id, "fix")
        return None

    def release(self, generation: int) -> None:
        """The incubation proposal at ``generation`` failed before evaluation."""
        name = self.assigned_by_generation.pop(generation, None)
        if name and name in self.families:
            fam = self.families[name]
            fam.inflight = max(0, fam.inflight - 1)
            self.incubation_used = max(0, self.incubation_used - 1)
            self._log("release", generation=generation, family=name)

    # ---------------------------------------------------------------- #
    def observe(self, program: Any) -> List[Tuple[str, Dict[str, Any]]]:
        """Update state from one evaluated program.

        Returns side effects for the runner: ``("protect", {"program_id": ...})``.
        """
        effects: List[Tuple[str, Dict[str, Any]]] = []
        meta = _meta(program)
        gen = getattr(program, "generation", None)
        pid = getattr(program, "id", None)
        correct = bool(getattr(program, "correct", False))
        score = getattr(program, "combined_score", None)
        score = float(score) if (correct and score is not None) else None
        family = meta.get("family")
        inc = meta.get("incubation") or {}
        prev_best = self.best_score
        self.evaluated += 1

        if gen is not None:
            assigned = self.assigned_by_generation.pop(gen, None)
            if assigned and not inc:
                inc = {"family": assigned}
        if self.replaying and inc.get("family"):
            self.incubation_used += 1

        # 1. incubation member
        if inc.get("family") and inc["family"] in self.families:
            fam = self.families[inc["family"]]
            fam.inflight = max(0, fam.inflight - 1)
            fam.members += 1
            self._update_family_best(fam, pid, score, correct)
            self._log("member", generation=gen, family=fam.name, program_id=pid,
                      correct=correct, score=score, members=fam.members,
                      family_best=fam.best_score)
            if fam.status == "incubating" and fam.members >= self.m:
                effects += self._graduate(fam)
        elif family:
            self._update_family_best(self._fam(family), pid, score, correct)

        # 2. birth
        if (
            family
            and not inc.get("family")
            and meta.get("patch_type") in BIRTH_PATCH_TYPES
        ):
            fam = self._fam(family)
            beats_best = score is not None and (prev_best is None or score > prev_best)
            # a family is new while it has fewer than m evaluated programs
            if fam.status == "normal" and fam.seen < self.m and not beats_best:
                fam.members = 1
                fam.birth_id = pid
                fam.birth_generation = gen
                self._update_family_best(fam, pid, score, correct)
                if len(self.active()) < self.max_active:
                    fam.status = "incubating"
                    self._log("birth", generation=gen, family=family, program_id=pid,
                              correct=correct, score=score, best_before=prev_best)
                else:
                    fam.status = "queued"
                    self.queue.append(family)
                    self._log("queued", generation=gen, family=family, program_id=pid,
                              correct=correct, score=score)

        for name in {family, inc.get("family")} - {None}:
            self._fam(name).seen += 1
        if score is not None and (self.best_score is None or score > self.best_score):
            self.best_score = score

        self._start_queued()
        return effects

    def _update_family_best(self, fam, pid, score, correct):
        if correct and score is not None:
            if fam.best_score is None or score > fam.best_score:
                fam.best_score, fam.best_id = score, pid
        elif not correct:
            fam.last_invalid_id = pid

    def _start_queued(self):
        while self.queue and len(self.active()) < self.max_active:
            name = self.queue.popleft()
            fam = self.families.get(name)
            if fam and fam.status == "queued":
                fam.status = "incubating"
                self._log("dequeued", family=name, members=fam.members)

    def _graduate(self, fam: FamilyState) -> List[Tuple[str, Dict[str, Any]]]:
        effects: List[Tuple[str, Dict[str, Any]]] = []
        graduated_bests = [
            f.best_score for f in self.families.values()
            if f.status == "graduated" and f.best_score is not None
        ]
        if fam.best_id is None:
            fam.status = "retired"
            fam.retire_reason = "no valid program after incubation"
        elif len(graduated_bests) >= 2 and fam.best_score < statistics.median(graduated_bests):
            fam.status = "retired"
            fam.retire_reason = (
                f"best {fam.best_score:.4g} below median of graduated families "
                f"{statistics.median(graduated_bests):.4g}"
            )
        else:
            fam.status = "graduated"
        if fam.best_id is not None:
            # One protected archive slot per family, retired or not: crossover
            # can still borrow from it.
            fam.protected_id = fam.best_id
            effects.append(("protect", {"program_id": fam.best_id, "family": fam.name}))
        self._log("graduate" if fam.status == "graduated" else "retire",
                  family=fam.name, best_score=fam.best_score, best_id=fam.best_id,
                  members=fam.members, reason=fam.retire_reason)
        return effects

    # ---------------------------------------------------------------- #
    def status_label(self, family: str) -> Optional[str]:
        fam = self.families.get(family)
        if fam is None:
            return None
        if fam.status == "retired":
            return "retired: incubated, did not compete; do not retry"
        if fam.status == "incubating":
            return "incubating now"
        if fam.status == "graduated":
            return "graduated from incubation"
        return None

    def annotate_families_table(self, table: Optional[str]) -> Optional[str]:
        """Append incubation status to ``- `family`: ...`` lines of the
        family_rewrite prompt."""
        if not table:
            return table
        out = []
        for line in table.splitlines():
            m = re.match(r"^- `([^`]+)`", line)
            label = self.status_label(m.group(1)) if m else None
            out.append(f"{line} [{label}]" if label else line)
        return "\n".join(out)

    def summary(self) -> Dict[str, Any]:
        by_status: Dict[str, int] = {}
        for f in self.families.values():
            by_status[f.status] = by_status.get(f.status, 0) + 1
        return {
            "families": len(self.families),
            "by_status": by_status,
            "incubation_used": self.incubation_used,
            "evaluated": self.evaluated,
        }
