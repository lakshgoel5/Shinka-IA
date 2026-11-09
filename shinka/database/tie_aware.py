"""Tie-aware parent sampling and normalized-code deduplication for ShinkaEvolve.

Experiment 4 (tie_aware branch):
1. Normalized-code deduplication:
   - Computes a canonical hash of each program's code (via ``ast.unparse`` after
     stripping docstrings, or comment/whitespace-stripped source if AST parse
     fails).
   - Among programs with identical normalized code on an island, only a single
     canonical representative (lowest ``children_count``, then earliest
     generation) is kept eligible for parent selection (duplicate copies get
     selection weight 0).
2. Tie-aware weight division:
   - Counts how many correct programs on the island (or globally if no island
     filter) share the same ``combined_score`` within relative tolerance
     ``tie_rel_tol`` (~1e-6).
   - Divides each candidate parent's unnormalized selection weight ``w_i`` by
     its tie-cluster multiplicity ``tie_count(alpha_i)`` so a plateau of $K$
     same-score programs receives the weight of 1 program in total rather than
     $K\times$ the weight.
   - Also computes ``alpha_0`` (median) and ``MAD`` over unique tie-cluster
     scores rather than raw duplicate-inflated scores so a large tie cluster
     does not collapse ``MAD`` to ``1e-6``.

All parent sampling draws and tie-top statistics are logged to
``<results_dir>/tie_aware.jsonl``.
"""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np

logger = logging.getLogger(__name__)


class _StripDocstrings(ast.NodeTransformer):
    """Remove module/class/function docstring expressions for canonical code hashing."""

    def _strip_body(self, body: list) -> list:
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(getattr(body[0], "value", None), ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            return body[1:] or [ast.Pass()]
        return body

    def visit_Module(self, node: ast.Module) -> ast.AST:
        self.generic_visit(node)
        node.body = self._strip_body(node.body)
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        self.generic_visit(node)
        node.body = self._strip_body(node.body)
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        self.generic_visit(node)
        node.body = self._strip_body(node.body)
        return node

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        self.generic_visit(node)
        node.body = self._strip_body(node.body)
        return node


def normalized_code_hash(code: Optional[str]) -> str:
    """Return a SHA-256 hex digest of normalized Python code (ignoring comments,
    docstrings, and formatting whitespace)."""
    raw = (code or "").strip()
    if not raw:
        return "empty"
    try:
        tree = ast.parse(raw)
        tree = _StripDocstrings().visit(tree)
        canonical = ast.unparse(tree)
    except Exception:
        # Fallback: strip #-comments and collapse whitespace
        no_comments = re.sub(r"#[^\r\n]*", "", raw)
        canonical = re.sub(r"\s+", " ", no_comments).strip()
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def scores_are_tied(
    s1: float,
    s2: float,
    rel_tol: float = 1e-6,
    abs_tol: float = 1e-9,
) -> bool:
    """Return True if ``s1`` and ``s2`` are within ``rel_tol`` relative tolerance."""
    scale = max(1.0, abs(float(s1)), abs(float(s2)))
    return abs(float(s1) - float(s2)) <= max(abs_tol, rel_tol * scale)


def count_score_ties(
    target_score: float,
    reference_scores: Iterable[float],
    rel_tol: float = 1e-6,
    abs_tol: float = 1e-9,
) -> int:
    """Count how many scores in ``reference_scores`` are tied with ``target_score``."""
    cnt = 0
    for s in reference_scores:
        if scores_are_tied(target_score, s, rel_tol=rel_tol, abs_tol=abs_tol):
            cnt += 1
    return max(1, cnt)


def unique_cluster_scores(
    scores: List[float],
    rel_tol: float = 1e-6,
    abs_tol: float = 1e-9,
) -> List[float]:
    """Collapse tied scores into one representative per cluster for robust
    median / MAD scale estimation."""
    if not scores:
        return []
    clusters: List[float] = []
    for s in sorted(scores, reverse=True):
        if not clusters or not scores_are_tied(
            s, clusters[-1], rel_tol=rel_tol, abs_tol=abs_tol
        ):
            clusters.append(float(s))
    return clusters


def deduplicate_programs_by_code(
    programs: List[Any],
) -> Tuple[List[Any], Dict[str, int]]:
    """Group programs by ``normalized_code_hash`` and keep one canonical
    representative per unique code hash (preferring lowest ``children_count``,
    then earliest ``generation``).

    Returns ``(deduped_programs, code_hash_counts)``.
    """
    by_hash: Dict[str, List[Any]] = {}
    for p in programs:
        h = normalized_code_hash(getattr(p, "code", ""))
        setattr(p, "_norm_code_hash", h)
        by_hash.setdefault(h, []).append(p)

    deduped: List[Any] = []
    hash_counts: Dict[str, int] = {}
    for h, group in by_hash.items():
        hash_counts[h] = len(group)
        group_sorted = sorted(
            group,
            key=lambda item: (
                getattr(item, "children_count", 0) or 0,
                getattr(item, "generation", 0) or 0,
                str(getattr(item, "id", "")),
            ),
        )
        rep = group_sorted[0]
        # Sum children_count across identical-code clones so novelty bonus reflects
        # total draws spent on this exact code
        total_children = sum(getattr(item, "children_count", 0) or 0 for item in group)
        setattr(rep, "_effective_children_count", total_children)
        setattr(rep, "_code_clone_count", len(group))
        deduped.append(rep)

    return deduped, hash_counts


def log_tie_aware_event(
    results_dir: Union[str, Path], payload: Dict[str, Any]
) -> None:
    """Append one JSON record to <results_dir>/tie_aware.jsonl."""
    try:
        out_path = Path(results_dir) / "tie_aware.jsonl"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, default=str) + "\n")
    except Exception:
        logger.debug("Could not write tie_aware.jsonl", exc_info=True)
