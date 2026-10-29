"""Tolerant SEARCH/REPLACE application (intervention R2) plus cheap child screens (R5 subset).

Pure python, no SkyDiscover import, so it can be unit-tested and used for offline replay.

Shipped behaviour (mode="exact") is reproduced from skydiscover/optimize/utils/code_utils.py:
a block matches only if its lines equal consecutive parent lines exactly (indentation included);
blocks with no match are silently skipped; the diff counts as applied if the text changed.

Ladder used by the tolerant modes, per block, first hit wins:
  L0 exact lines
  L1 trailing-whitespace-insensitive
  L2 indentation-insensitive (each line stripped); replacement is re-indented by the indent offset
     between the matched parent line and the SEARCH line; ambiguous matches are rejected
  L3 fuzzy (optional): same-length window, mean per-line similarity >= threshold, unique best
Modes:
  exact            shipped behaviour
  tolerant         ladder, partial application allowed (like shipped)
  tolerant_atomic  ladder, but if any block fails the whole diff is rejected
"""
from __future__ import annotations

import ast
import difflib
import re
from typing import List, Optional, Tuple

BLOCK_RE = re.compile(
    r"^[ \t]*<{5,9}[ \t]*SEARCH[ \t]*\r?\n(.*?)\r?\n[ \t]*={5,9}[ \t]*\r?\n(.*?)\r?\n?[ \t]*>{5,9}[ \t]*REPLACE[ \t]*$",
    re.S | re.M,
)
SHIPPED_RE = re.compile(r"<<<<<<< SEARCH\n(.*?)=======\n(.*?)>>>>>>> REPLACE", re.S)


def _drop_fences(text: str) -> str:
    return "\n".join(l for l in text.split("\n") if not l.strip().startswith("```"))


def extract_blocks(diff_text: str, tolerant: bool = True) -> List[Tuple[str, str]]:
    if not tolerant:
        return [(a.rstrip(), b.rstrip()) for a, b in SHIPPED_RE.findall(diff_text)]
    out = []
    for a, b in BLOCK_RE.findall(diff_text):
        a, b = _drop_fences(a), _drop_fences(b)
        out.append((a.rstrip(), b.rstrip()))
    return out


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _trim_blank_edges(lines: List[str]) -> List[str]:
    i, j = 0, len(lines)
    while i < j and not lines[i].strip():
        i += 1
    while j > i and not lines[j - 1].strip():
        j -= 1
    return lines[i:j]


def _reindent(rep: List[str], delta: int) -> List[str]:
    if delta == 0:
        return rep
    out = []
    for l in rep:
        if not l.strip():
            out.append(l)
        elif delta > 0:
            out.append(" " * delta + l)
        else:
            k = min(-delta, _indent(l))
            out.append(l[k:])
    return out


def _find(lines: List[str], search: List[str], level: str, fuzzy_thr: float):
    """Return (start, delta) or None."""
    n, m = len(lines), len(search)
    if m == 0 or m > n:
        return None
    if level == "L0":
        for i in range(n - m + 1):
            if lines[i : i + m] == search:
                return i, 0
        return None
    if level == "L1":
        s = [l.rstrip() for l in search]
        for i in range(n - m + 1):
            if [l.rstrip() for l in lines[i : i + m]] == s:
                return i, 0
        return None
    s = [l.strip() for l in search]
    if level == "L2":
        hits = [i for i in range(n - m + 1) if [l.strip() for l in lines[i : i + m]] == s]
        if not hits:
            return None
        first_s = next((k for k, l in enumerate(search) if l.strip()), 0)
        deltas = [(i, _indent(lines[i + first_s]) - _indent(search[first_s])) for i in hits]
        zero = [d for d in deltas if d[1] == 0]
        pool = zero or deltas
        return pool[0] if len(pool) == 1 else None
    if level == "L3":
        first_s = next((k for k, l in enumerate(search) if l.strip()), 0)
        scored = []
        for i in range(n - m + 1):
            w = [l.strip() for l in lines[i : i + m]]
            r = sum(difflib.SequenceMatcher(None, a, b).ratio() for a, b in zip(w, s)) / m
            scored.append((r, i))
        scored.sort(reverse=True)
        if not scored or scored[0][0] < fuzzy_thr:
            return None
        if len(scored) > 1 and scored[1][0] > scored[0][0] - 0.04:
            return None
        i = scored[0][1]
        return i, _indent(lines[i + first_s]) - _indent(search[first_s])
    return None


def apply_diff(original: str, diff_text: str, mode: str = "tolerant", fuzzy: bool = False,
               fuzzy_thr: float = 0.9) -> Tuple[Optional[str], dict]:
    """Returns (new_text or None, info). info = {n_blocks, levels, applied, failed}."""
    tolerant = mode != "exact"
    blocks = extract_blocks(diff_text, tolerant=tolerant)
    info = {"n_blocks": len(blocks), "levels": [], "applied": 0, "failed": 0}
    if not blocks:
        return None, info
    lines = original.split("\n")
    levels = ["L0"] if mode == "exact" else ["L0", "L1", "L2"] + (["L3"] if fuzzy else [])
    for a, b in blocks:
        s = a.split("\n")
        r = b.split("\n")
        if tolerant:
            s = _trim_blank_edges(s)
            r = _trim_blank_edges(r)
        got = None
        for lv in levels:
            got = _find(lines, s, lv, fuzzy_thr)
            if got:
                info["levels"].append(lv)
                break
        if not got:
            info["levels"].append("fail")
            info["failed"] += 1
            continue
        i, delta = got
        lines[i : i + len(s)] = _reindent(r, delta) if got and levels and info["levels"][-1] in ("L2", "L3") else r
        info["applied"] += 1
    if mode == "tolerant_atomic" and info["failed"]:
        return None, info
    new = "\n".join(lines)
    if info["applied"] == 0 or new == original:
        return None, info
    return new, info


def _strip_docstrings(tree):
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)) and n.body:
            b = n.body[0]
            if isinstance(b, ast.Expr) and isinstance(getattr(b, "value", None), ast.Constant) and isinstance(b.value.value, str):
                n.body = n.body[1:] or [ast.Pass()]
    return tree


def _is_stub(fn) -> bool:
    body = fn.body
    if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) and isinstance(body[0].value.value, str):
        body = body[1:]
    return all(isinstance(b, ast.Pass) or (isinstance(b, ast.Expr) and isinstance(getattr(b, "value", None), ast.Constant)
                                           and b.value.value is Ellipsis) for b in body)


def _funcs(tree):
    return {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}


def undefined_names(code: str) -> set:
    """Names that are read but never bound anywhere in the module and are not builtins.

    Catches orphaned helper calls and missing imports (NameError at run time), e.g. a bare
    `sqrt(...)` or a call to a helper whose defining REPLACE block was dropped. Works on the
    compiler's symbol tables, so it is exact for global resolution and ignores local variables.
    Returns an empty set when the code cannot be parsed or uses `from x import *`.
    """
    import builtins
    import symtable
    try:
        tree = ast.parse(code)
        top = symtable.symtable(code, "<child>", "exec")
    except (SyntaxError, ValueError):
        return set()
    if any(isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names) for n in ast.walk(tree)):
        return set()
    bound = {s.get_name() for s in top.get_symbols()
             if s.is_assigned() or s.is_imported() or s.is_namespace() or s.is_parameter()}
    # names bound at module level through `global x` inside a function
    def collect_global_bound(tab):
        for sub in tab.get_children():
            for s_ in sub.get_symbols():
                if s_.is_declared_global() and s_.is_assigned():
                    bound.add(s_.get_name())
            collect_global_bound(sub)
    collect_global_bound(top)
    known = bound | set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__builtins__"}
    missing = set()

    def walk(tab, is_module):
        for s_ in tab.get_symbols():
            nm = s_.get_name()
            if not s_.is_referenced() or nm in known:
                continue
            if is_module or s_.is_global():
                if not (s_.is_assigned() or s_.is_imported() or s_.is_namespace() or s_.is_parameter()) or (
                        not is_module and s_.is_global() and nm not in bound):
                    missing.add(nm)
        for sub in tab.get_children():
            walk(sub, False)

    walk(top, True)
    return missing


def screen_child(parent: str, child: str) -> str:
    """Cheap pre-evaluation screen. Returns 'ok' | 'noop' | 'noop_ast' | 'syntax' | 'stub' | 'undef'.

    undef:    the child reads a name that nothing defines (and the parent did not already have that problem).

    noop_ast: identical AST once docstrings are removed (comment/docstring/format-only edits).
    stub:     a top-level function that had a real body in the parent now has only a docstring/pass/...
    """
    if child == parent:
        return "noop"
    try:
        ct = ast.parse(child)
    except SyntaxError:
        return "syntax"
    try:
        pt = ast.parse(parent)
    except SyntaxError:
        return "ok"
    if undefined_names(child) - undefined_names(parent):
        return "undef"
    pf, cf = _funcs(pt), _funcs(ct)
    for name, fn in cf.items():
        if name in pf and _is_stub(fn) and not _is_stub(pf[name]):
            return "stub"
    try:
        if ast.dump(_strip_docstrings(ct)) == ast.dump(_strip_docstrings(pt)):
            return "noop_ast"
    except Exception:  # noqa: BLE001
        pass
    return "ok"


# ---------------------------------------------------------------------------------------------
# Rewrite fallback (gated R9): response has no SEARCH/REPLACE blocks but contains a fenced code block.
# The code is spliced into the parent's EVOLVE-BLOCK only; everything outside the markers is kept.
# ---------------------------------------------------------------------------------------------
START, END = "# EVOLVE-BLOCK-START", "# EVOLVE-BLOCK-END"
FENCE_RE = re.compile(r"```[a-zA-Z0-9_+-]*[ \t]*\r?\n(.*?)```", re.S)


def _top_names(code: str):
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    return {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}


def splice_rewrite(parent: str, response: str):
    """Return (child, reason). child is None when the rewrite cannot be spliced safely."""
    pi, pj = parent.find(START), parent.find(END)
    if pi < 0 or pj < 0 or pj < pi:
        return None, "parent_has_no_markers"
    m = FENCE_RE.search(response)
    if not m:
        return None, "no_fenced_code"
    code = m.group(1)
    if START in code:
        code = code.split(START, 1)[1]
    if END in code:
        code = code.split(END, 1)[0]
    code = code.strip("\n")
    # models often indent the whole snippet by a constant amount; remove a common indent
    lines = code.split("\n")
    ind = min((_indent(l) for l in lines if l.strip()), default=0)
    code = "\n".join(l[ind:] if l.strip() else l for l in lines)
    old_block = parent[pi + len(START):pj]
    need, got = _top_names(old_block), _top_names(code)
    if got is None:
        return None, "rewrite_syntax"
    if need and not need.issubset(got):
        return None, "rewrite_drops_definitions"
    child = parent[: pi + len(START)] + "\n" + code + "\n\n" + parent[pj:]
    return child, "ok"
