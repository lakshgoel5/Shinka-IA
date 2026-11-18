"""Complementary crossover with a per-instance archive (next_ideas.md, idea 3).

Selection uses one scalar, but two programs with similar means can win on
different instances. This module keeps each correct program's per-instance
score vector, a small "specialist" archive of programs that are strictly best
on some instance, and picks the crossover partner B for parent A that
maximises the portfolio score ``mean_i max(A_i, B_i)``. The crossover prompt
then says which instances each program wins.

With one instance (circle, heilbronn) no partner can add anything, so no
complementary partner is ever found and crossover runs exactly as before.

Per-instance scores are parsed from the evaluator feedback, whose lines all
come from ``problems/evalkit.summarize``::

    <label>: <ok|error|timeout>, score=<float>[ (<error>)]
"""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

_LINE_RE = re.compile(
    r"^(?P<label>.+?): (?P<status>ok|error|timeout), score=(?P<score>[-+0-9.eEnaif]+)",
    re.MULTILINE,
)


def parse_instance_scores(text_feedback: Any) -> Optional[Tuple[List[str], List[float]]]:
    """Return (labels, scores) from evalkit-style feedback, or None."""
    if isinstance(text_feedback, list):
        text_feedback = "\n".join(str(t) for t in text_feedback)
    if not text_feedback:
        return None
    labels, scores = [], []
    for m in _LINE_RE.finditer(str(text_feedback)):
        try:
            v = float(m.group("score"))
        except ValueError:
            continue
        if not math.isfinite(v):
            v = 0.0
        labels.append(m.group("label").strip())
        scores.append(v)
    if not scores:
        return None
    return labels, scores


def portfolio(a: List[float], b: List[float]) -> float:
    return sum(max(x, y) for x, y in zip(a, b)) / len(a)


@dataclass
class Entry:
    id: str
    score: float
    labels: Tuple[str, ...]
    vec: List[float]
    generation: int


@dataclass
class PartnerChoice:
    partner_id: str
    parent_mean: float
    portfolio: float
    gain: float  # relative: (portfolio - parent_mean) / |parent_mean|
    note: str


class ComplementaryArchive:
    """In-memory per-instance vectors of all correct programs."""

    def __init__(
        self,
        max_specialists: int = 10,
        top_n: int = 10,
        min_rel_gain: float = 0.005,
        max_note_lines: int = 12,
        log_path: Optional[str] = None,
    ):
        self.max_specialists = max_specialists
        self.top_n = top_n
        self.min_rel_gain = min_rel_gain
        self.max_note_lines = max_note_lines
        self.log_path = Path(log_path) if log_path else None
        self.entries: Dict[str, Entry] = {}
        self._specialists: Optional[List[str]] = None

    # ------------------------------------------------------------- #
    def add(self, program: Any) -> Optional[Entry]:
        if not getattr(program, "correct", False):
            return None
        meta = getattr(program, "metadata", None) or {}
        if isinstance(meta, dict) and (meta.get("_is_island_copy") or meta.get("_spawned_island")):
            return None
        parsed = parse_instance_scores(getattr(program, "text_feedback", None))
        if parsed is None:
            return None
        labels, vec = parsed
        e = Entry(
            id=program.id,
            score=float(getattr(program, "combined_score", 0.0) or 0.0),
            labels=tuple(labels),
            vec=vec,
            generation=int(getattr(program, "generation", 0) or 0),
        )
        self.entries[e.id] = e
        self._specialists = None
        return e

    def specialists(self) -> List[str]:
        """Programs strictly best on at least one instance, capped by greedy
        coverage of instance wins."""
        if self._specialists is not None:
            return self._specialists
        groups: Dict[Tuple[str, ...], List[Entry]] = {}
        for e in self.entries.values():
            groups.setdefault(e.labels, []).append(e)
        chosen: List[str] = []
        for labels, es in groups.items():
            if len(labels) < 2:
                continue
            wins: Dict[str, set] = {}
            for i in range(len(labels)):
                col = [(e.vec[i], -e.generation, e.id) for e in es]
                best = max(col)
                ties = [c for c in col if c[0] == best[0]]
                if len(ties) == 1:  # strictly best
                    wins.setdefault(best[2], set()).add(i)
            covered: set = set()
            picks: List[str] = []
            while wins and len(picks) < self.max_specialists:
                pid, w = max(wins.items(), key=lambda kv: len(kv[1] - covered))
                if not (w - covered):
                    break
                picks.append(pid)
                covered |= w
                wins.pop(pid)
            chosen += picks
        self._specialists = chosen
        return chosen

    def pool(self) -> List[Entry]:
        top = sorted(self.entries.values(), key=lambda e: e.score, reverse=True)[: self.top_n]
        ids = {e.id for e in top} | set(self.specialists())
        return [self.entries[i] for i in ids if i in self.entries]

    # ------------------------------------------------------------- #
    def choose_partner(self, parent: Any) -> Optional[PartnerChoice]:
        a = self.entries.get(getattr(parent, "id", None)) or self.add(parent)
        if a is None or len(a.vec) < 2:
            return None
        a_mean = sum(a.vec) / len(a.vec)
        best: Optional[Tuple[float, Entry]] = None
        for b in self.pool():
            if b.id == a.id or b.labels != a.labels:
                continue
            p = portfolio(a.vec, b.vec)
            if best is None or p > best[0]:
                best = (p, b)
        if best is None:
            return None
        p, b = best
        gain = (p - a_mean) / max(abs(a_mean), 1e-12)
        if gain <= self.min_rel_gain:
            return None
        return PartnerChoice(b.id, a_mean, p, gain, self._note(a, b, a_mean, p))

    def _note(self, a: Entry, b: Entry, a_mean: float, p: float) -> str:
        n = len(a.vec)
        b_mean = sum(b.vec) / n
        a_wins = [i for i in range(n) if a.vec[i] > b.vec[i]]
        b_wins = [i for i in range(n) if b.vec[i] > a.vec[i]]

        def fmt(i: int) -> str:
            return f"- {a.labels[i]}: current {a.vec[i]:.6g} vs partner {b.vec[i]:.6g}"

        def rel(i: int) -> float:
            hi = max(abs(a.vec[i]), abs(b.vec[i]), 1e-12)
            return abs(a.vec[i] - b.vec[i]) / hi

        k = max(1, self.max_note_lines // 2)
        a_top = sorted(a_wins, key=rel, reverse=True)[:k]
        b_top = sorted(b_wins, key=rel, reverse=True)[:k]
        lines = [
            "# Why this partner",
            f"The two programs are strong on DIFFERENT instances. Mean score: current "
            f"{a_mean:.6g}, partner {b_mean:.6g}. Taking the better of the two on every "
            f"instance would score {p:.6g}.",
            "",
            f"The current program is better on {len(a_wins)} of {n} instances"
            + (f", most clearly:" if a_top else "."),
            *[fmt(i) for i in a_top],
            "",
            f"The partner is better on {len(b_wins)} of {n} instances"
            + (f", most clearly:" if b_top else "."),
            *[fmt(i) for i in b_top],
            "",
            "Write ONE program that keeps the current program's behaviour where it wins "
            "and uses the partner's mechanism where the partner wins. If the two win on "
            "recognisably different kinds of input, detect the kind of input inside the "
            "program and dispatch to the better method. Do not simply average their outputs.",
        ]
        return "\n".join(lines)

    # ------------------------------------------------------------- #
    def log(self, event: str, **payload: Any) -> None:
        if self.log_path is None:
            return
        try:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"time": time.time(), "event": event, **payload}) + "\n")
        except OSError:
            pass

    def gap(self) -> Optional[float]:
        """Relative portfolio gap over all stored programs (used by idea 4)."""
        groups: Dict[Tuple[str, ...], List[Entry]] = {}
        for e in self.entries.values():
            groups.setdefault(e.labels, []).append(e)
        if not groups:
            return None
        labels, es = max(groups.items(), key=lambda kv: len(kv[1]))
        best = max(es, key=lambda e: e.score)
        ceiling = sum(max(e.vec[i] for e in es) for i in range(len(labels))) / len(labels)
        best_mean = sum(best.vec) / len(best.vec)
        return (ceiling - best_mean) / max(abs(best_mean), 1e-12)
