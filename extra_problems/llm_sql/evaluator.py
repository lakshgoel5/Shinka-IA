"""llm_sql evaluator (ADRS / SkyDiscover LLM-SQL: column reordering for prefix caching).

Rows of a table are serialized (fields concatenated, no separator) and sent to an
LLM one after another; a row's prefix that equals a prefix of some earlier row is
served from the prompt cache. The program must define

  class Evolved(Algorithm):
      def reorder(self, df, early_stop=0, row_stop=None, col_stop=None,
                  col_merge=[], one_way_dep=[], distinct_value_threshold=0.8,
                  parallel=True) -> (DataFrame, list)

returning the table with its rows reordered and the fields of every row placed
in any column order (each row may use its own order). The column groups in
col_merge may be concatenated into one field (in any order) or kept apart.

Per-instance score = 0.95 * hit_rate + 0.05 * (12 - min(12, runtime)) / 12, where
hit_rate = sum over rows of the longest common prefix with any earlier row,
divided by the total serialized length (same metric as the original benchmark,
computed exactly and sequentially; the original trie ran rows in threads).
Score = mean over the 5 tables. Timeout (TIME_LIMIT s), crash or invalid
output -> 0 on that table.

Validity, stricter than the original (which only checked the row count and that
the character count did not drop, so padding or reshuffling text passed):
every output row must hold exactly the fields of one distinct input row, each
merge group either as its separate fields or as one cell equal to their
concatenation in some order. Empty / NaN cells are ignored.

  python problems/llm_sql/evaluator.py <program.py> --split train|val|full
SkyDiscover / Shinka call evaluate(program_path), which scores the training split.
"""
import argparse
import json
import re
import sys
import time
from bisect import bisect_left, insort
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))  # programs do `from solver import Algorithm`
import evalkit as common  # noqa: E402

data = common.load_program(HERE / "data.py", "llm_sql_data")

TIME_LIMIT, GRACE = 60.0, 5.0
REORDER_KW = dict(early_stop=100000, distinct_value_threshold=0.7, row_stop=4, col_stop=2)


# ---------------------------------------------------------------- scoring

def _cells(df: pd.DataFrame) -> list[list[str]]:
    """Cell strings exactly as the original scorer serializes them."""
    return df.fillna("").astype(str).values.tolist()


_INT_AS_FLOAT = re.compile(r"-?\d+\.0")


_BOOL = {"True": "1", "False": "0"}


def _norm1(x: str) -> str:
    x = _BOOL.get(x, x)
    return x[:-2] if _INT_AS_FLOAT.fullmatch(x) else x


def _norm(cells: list[str]) -> list[str]:
    """For the validity check only: '41760.0' == '41760' and True == 1 == 1.0
    (pandas coerces bool/int to int/float when values move between columns)."""
    return [_norm1(x) for x in cells]


def _lcp(a: str, b: str) -> int:
    n = min(len(a), len(b))
    if a[:n] == b[:n]:
        return n
    lo, hi = 0, n  # a[:lo] == b[:lo], a[:hi] != b[:hi]
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if a[:mid] == b[:mid]:
            lo = mid
        else:
            hi = mid
    return lo


def prefix_hit_rate(rows: list[str]) -> float:
    """sum_i max_{j<i} LCP(rows[i], rows[j]) / sum_i len(rows[i]).
    The best earlier match is a lexicographic neighbour among the earlier rows."""
    seen: list[str] = []
    hit = total = 0
    for s in rows:
        total += len(s)
        k = bisect_left(seen, s)
        best = 0
        if k < len(seen):
            best = _lcp(s, seen[k])
        if k > 0:
            best = max(best, _lcp(s, seen[k - 1]))
        hit += best
        insort(seen, s, lo=k)
    return hit / total if total else 0.0


# ---------------------------------------------------------------- validity

_NUMERIC_CHARS = re.compile(r"True|False|[0-9.\-]")


def _row_key(cells) -> tuple:
    """Order-free fingerprint of a row's characters, invariant to moving and
    concatenating fields and to the bool/int/float coercions _norm undoes
    (digits, '.', '-', True/False are left out). Exact checking follows."""
    s = _NUMERIC_CHARS.sub("", "".join(cells))
    a = np.frombuffer(s.encode("utf-32-le"), dtype=np.uint32).astype(np.int64)
    return len(s), int(a.sum()), int((a * a).sum())


def _is_concat(x: str, parts: list[str]) -> bool:
    """True if x is the concatenation of all of parts in some order."""
    parts = [p for p in parts if p]
    memo = set()

    def go(pos: int, used: int) -> bool:
        if used == (1 << len(parts)) - 1:
            return pos == len(x)
        if (pos, used) in memo:
            return False
        memo.add((pos, used))
        tried = set()
        for i, p in enumerate(parts):
            if not used >> i & 1 and p not in tried and x.startswith(p, pos):
                tried.add(p)
                if go(pos + len(p), used | 1 << i):
                    return True
        return False

    return go(0, 0)


def _row_matches(out_cells, singles, groups) -> bool:
    """out_cells, singles: normalized; groups: raw field text of each merge group."""
    c = Counter(x for x in out_cells if x)
    for s in singles:
        if s:
            if c[s] <= 0:
                return False
            c[s] -= 1
    for g in groups:
        need = Counter(_norm1(p) for p in g if p)
        if all(c[p] >= k for p, k in need.items()):
            c.subtract(need)
            continue
        total = sum(len(p) for p in g)
        for x in [x for x, k in c.items() if k > 0 and len(x) == total]:
            if _is_concat(x, g):
                c[x] -= 1
                break
        else:
            return False
    return all(k == 0 for k in c.values())


def check_rows(df_in: pd.DataFrame, col_merge, out_cells) -> str | None:
    """None if valid, else a short reason."""
    if len(out_cells) != len(df_in):
        return f"row count {len(out_cells)} != {len(df_in)} (rows dropped or duplicated)"
    merged = {c for g in col_merge for c in g}
    single_cols = [c for c in df_in.columns if c not in merged]
    in_single = ([_norm(r) for r in _cells(df_in[single_cols])] if single_cols
                 else [[] for _ in range(len(df_in))])
    in_groups = [_cells(df_in[g]) for g in col_merge]  # merged cells hold raw f"{val}" text
    pool = defaultdict(list)
    for i in range(len(df_in)):
        cells = in_single[i] + [x for g in in_groups for x in g[i]]
        pool[_row_key(cells)].append(i)
    for r, cells in enumerate(out_cells):
        cells = _norm(cells)
        cands = pool.get(_row_key(cells))
        if not cands:
            return f"output row {r} does not hold the fields of any input row (data altered or added)"
        for j, i in enumerate(cands):
            if _row_matches(cells, in_single[i], [g[i] for g in in_groups]):
                cands.pop(j)
                break
        else:
            return (f"output row {r}: fields differ from every input row with the same characters "
                    f"(text split, altered or a field duplicated)")
    return None


# ---------------------------------------------------------------- evaluation

def _one(program, name, df, col_merge):
    prog = common.load_program(program)
    t0 = time.perf_counter()
    out = prog.Evolved().reorder(df.copy(), col_merge=[list(g) for g in col_merge], **REORDER_KW)
    dt = time.perf_counter() - t0
    if isinstance(out, tuple):
        out = out[0]
    if not isinstance(out, pd.DataFrame):
        raise ValueError(f"reorder must return (DataFrame, list), got {type(out).__name__}")
    cells = _cells(out)
    bad = check_rows(df, col_merge, cells)
    if bad:
        raise ValueError(f"invalid output: {bad}")
    hit = prefix_hit_rate(["".join(r) for r in cells])
    score = 0.95 * hit + 0.05 * (12 - min(12.0, dt)) / 12
    return {"score": score, "program_time": dt, "hit_rate": hit}


def evaluate(program_path, split="train"):
    tables = data.load(split)
    res = common.run_instances(_one, [(program_path, n, df, m) for n, df, m in tables],
                               TIME_LIMIT, GRACE, common.PARALLEL)
    ok = [r for r in res if r["status"] == "ok"]
    extra = {
        "mean_runtime": sum(r["program_time"] for r in ok) / max(len(ok), 1),
    }
    metrics, feedback = common.summarize(res, [n for n, _, _ in tables], **extra)
    detail = []
    for (n, _, _), r in zip(tables, res):
        if r["status"] == "ok":
            pt = r["program_time"]
            hit = (r["score"] - 0.05 * (12 - min(12.0, pt)) / 12) / 0.95
            detail.append(f"  {n} hit_rate={hit:.4f} runtime={pt:.2f}s")
    if detail:
        feedback += "\nBreakdown:\n" + "\n".join(detail)
    feedback += ("\nScore per table = 0.95 * prefix hit rate + 0.05 * speed term "
                 "((12 - runtime s) / 12, floored at 0).")
    return common.to_result(metrics, feedback)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("program")
    ap.add_argument("--split", default="train", choices=["train", "val", "full"])
    a = ap.parse_args()
    r = evaluate(a.program, split=a.split)
    if not isinstance(r, dict):
        r = {**r.metrics, **r.artifacts}
    fb = r.pop("feedback", "")
    print(json.dumps(r, indent=2, default=str))
    print(fb)
