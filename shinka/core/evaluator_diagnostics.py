"""Compact evaluator diagnostics (~150 tokens) and pitfalls ledger for ShinkaEvolve.

Experiment 5 (evaluator_diagnosis branch):
1. Evaluator Diagnostics (~150 tokens, ~450-550 chars):
   - Formats the evaluator's structured per-instance feedback for the parent
     program into a compact ~150-token block:
     * For single-instance tasks (`circle_packing_rect`, `heilbronn_triangle`)
       or small-instance tasks (`cloudcast`, `signal_processing`, 5 instances):
       keeps all instance lines with their diagnostic annotations (binding
       constraints, minimum-area triples, metric breakdowns).
     * For 50-instance tasks (`prism`): summarizes the 5 worst (bottleneck)
       instances with their bottleneck GPU diagnostics, the 3 best instances,
       and the score quantiles (min / p25 / median / mean / max), so the model
       sees exact bottleneck instances without blowing ~2,500 tokens on 50 lines.
2. Never-Trimmed Pitfalls Ledger (top ~5 deduplicated failure reasons):
   - Queries all failed / invalid proposals (`correct = 0`) in `programs.sqlite`,
     normalizes specific numbers/node names into canonical failure templates,
     ranks them by frequency, and formats the top 5 deduplicated failure reasons
     into a concise ledger (~80-120 tokens).
   - Both the compact diagnostics and the pitfalls ledger are **protected**
     across all prompt-budget degradation levels (surviving levels 1-4 so they
     are never trimmed when history is dropped).

All diagnostics and pitfall ledger snapshots are logged to
``<results_dir>/evaluator_diagnosis.jsonl``.
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np

logger = logging.getLogger(__name__)

INSTANCE_LINE_RE = re.compile(
    r"^([^:\n]+):\s*(ok|error|timeout),\s*score=([0-9.eE+-]+)(?:\s*\[([^\]]+)\])?(?:\s*\((.+)\))?$"
)


def format_compact_diagnostics(
    text_feedback: Optional[Union[str, List[str]]],
    max_chars: int = 520,
) -> str:
    """Condense raw evaluator ``text_feedback`` into ~150 tokens (~500 chars)
    of high-signal diagnostics on the current program."""
    if not text_feedback:
        return ""
    if isinstance(text_feedback, list):
        raw = "\n".join(str(x) for x in text_feedback).strip()
    else:
        raw = str(text_feedback).strip()
    if not raw:
        return ""

    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    parsed_instances = []
    other_lines = []
    for ln in lines:
        if ln.lower().startswith("per-instance results"):
            continue
        m = INSTANCE_LINE_RE.match(ln)
        if m:
            label, status, score_s, diag, err = m.groups()
            try:
                score_val = float(score_s)
            except ValueError:
                score_val = 0.0
            parsed_instances.append(
                {
                    "label": label.strip(),
                    "status": status,
                    "score": score_val,
                    "diag": (diag or "").strip(),
                    "err": (err or "").strip(),
                    "raw": ln,
                }
            )
        else:
            other_lines.append(ln)

    if not parsed_instances:
        compact = " | ".join(other_lines) if other_lines else raw
        if len(compact) > max_chars:
            compact = compact[: max_chars - 3] + "..."
        return f"\n## Evaluator Diagnostics (Current Program)\n{compact}\n"

    n = len(parsed_instances)
    if n <= 6:
        # Show all instances (1 for circle/heilbronn, 5 for cloudcast/signal)
        out_lines = [item["raw"] for item in parsed_instances]
        body = "\n".join(out_lines)
    else:
        # Many instances (e.g. prism with 50 instances): show distribution + 3 worst + 2 best
        scores = np.array([item["score"] for item in parsed_instances], dtype=float)
        q_str = (
            f"Summary across {n} instances: mean={np.mean(scores):.3f}, "
            f"std={np.std(scores):.3f}, min={np.min(scores):.3f}, "
            f"p25={np.percentile(scores, 25):.3f}, median={np.median(scores):.3f}, "
            f"max={np.max(scores):.3f}"
        )
        sorted_inst = sorted(parsed_instances, key=lambda d: d["score"])
        worst = sorted_inst[:3]
        best = sorted_inst[-2:]
        w_str = "Worst (bottleneck) instances:\n" + "\n".join(
            f"  - {d['label']}: score={d['score']:.3f}"
            + (f" [{d['diag']}]" if d["diag"] else "")
            + (f" ({d['err'][:100]})" if d["err"] else "")
            for d in worst
        )
        b_str = "Best instances: " + ", ".join(
            f"{d['label']}={d['score']:.3f}" + (f" [{d['diag'][:45]}]" if d["diag"] else "")
            for d in reversed(best)
        )
        body = f"{q_str}\n{w_str}\n{b_str}"

    if len(body) > max_chars:
        body = body[: max_chars - 3].rsplit("\n", 1)[0] + "\n..."

    return f"\n## Evaluator Diagnostics (Current Program)\n{body}\n"


def _extract_failure_reason_from_row(
    text_feedback: Optional[str],
    metadata_str: Optional[str],
) -> Optional[str]:
    """Extract a clean one-line failure reason from an incorrect program row."""
    fb = (text_feedback or "").strip()
    if fb:
        # Look for first error/timeout instance line
        for ln in fb.splitlines():
            m = INSTANCE_LINE_RE.match(ln.strip())
            if m and m.group(2) in ("error", "timeout"):
                err = (m.group(5) or m.group(2)).strip()
                # Clean nested Validation failed list reprs in cloudcast
                if "Invalid paths:" in err:
                    inner = re.search(r"\('([^']+)',\s*\d+,\s*'([^']+)'\)", err)
                    if inner:
                        return f"Invalid BroadcastTopology path ({inner.group(2)})"
                return err[:160]
            if "[FAIL:" in ln:
                return ln.strip()[:160]
        # Otherwise first non-header line
        for ln in fb.splitlines():
            if not ln.lower().startswith("per-instance results"):
                return ln.strip()[:160]

    if metadata_str:
        try:
            meta = json.loads(metadata_str) if isinstance(metadata_str, str) else metadata_str
            for key in ("failure_reason", "last_error_msg", "error_attempt", "stderr_log"):
                val = meta.get(key)
                if isinstance(val, str) and val.strip() and "combined_score=" not in val:
                    return val.strip().splitlines()[-1][:160]
        except Exception:
            pass
    return None


def _canonicalize_failure_key(reason: str) -> str:
    """Normalize numbers, array shapes, and region strings into a canonical key
    for deduplicating recurring pitfalls."""
    s = reason.lower().strip()
    # Replace quoted region names like 'aws:us-east-1'
    s = re.sub(r"'[a-z0-9]+:[a-z0-9_-]+'", "'<region>'", s)
    # Replace floats and ints
    s = re.sub(r"\b\d+\.\d+(?:e[+-]?\d+)?\b", "<num>", s)
    s = re.sub(r"\b\d+\b", "<int>", s)
    return s[:100]


def build_pitfalls_ledger(
    incorrect_rows: Iterable[Tuple[Optional[str], Optional[str]]],
    top_k: int = 5,
) -> Tuple[List[Dict[str, Any]], str]:
    """Deduplicate failure reasons across all incorrect programs and return
    ``(ledger_entries, formatted_ledger_section)``."""
    counts: Counter[str] = Counter()
    representative: Dict[str, str] = {}
    total_failures = 0

    for fb, meta_s in incorrect_rows:
        reason = _extract_failure_reason_from_row(fb, meta_s)
        if not reason:
            continue
        total_failures += 1
        key = _canonicalize_failure_key(reason)
        counts[key] += 1
        # Keep the most recent concrete example for each canonical key
        representative[key] = reason

    if not counts:
        return [], ""

    entries: List[Dict[str, Any]] = []
    lines: List[str] = []
    for key, cnt in counts.most_common(top_k):
        ex = representative[key]
        entries.append({"canonical_key": key, "count": cnt, "example": ex})
        lines.append(f"- [{cnt}x] {ex}")

    section = (
        f"\n## Pitfalls Ledger (Top {len(entries)} Recurring Failure Modes — DO NOT REPEAT)\n"
        + "\n".join(lines)
        + "\n"
    )
    return entries, section


def log_evaluator_diagnosis_event(
    results_dir: Union[str, Path], payload: Dict[str, Any]
) -> None:
    """Append one JSON record to <results_dir>/evaluator_diagnosis.jsonl."""
    try:
        out_path = Path(results_dir) / "evaluator_diagnosis.jsonl"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, default=str) + "\n")
    except Exception:
        logger.debug("Could not write evaluator_diagnosis.jsonl", exc_info=True)
