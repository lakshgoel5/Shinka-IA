"""Pre-flight gate: static checks on a patched program before it is evaluated.

None of these checks executes the candidate. A candidate that fails is not sent
to the evaluator; the runner shows the messages to the model and asks for a fix
(retries are LLM calls, which do not count toward the evaluation budget).

Checks, in order:
  1. syntax      ``ast.parse`` succeeds.
  2. interface   names the evaluator and the read-only part of the seed rely on
                 are defined at module level, and every call to a module-level
                 ``def`` (from the evaluator, the read-only part, or anywhere in
                 the candidate) binds to its signature.
  3. names       no name is loaded that is bound nowhere (module, enclosing
                 scope or builtins).
  4. imports     every import outside a ``try/except ImportError`` guard and
                 outside ``if __name__ == "__main__"`` is in the allowed set.
  5. duplicate   the normalised AST hash differs from every program already
                 evaluated or in flight.

Everything is conservative: when a check cannot be sure (star imports, ``exec``,
``*args`` at a call site, decorated or redefined functions), it passes.
The contract is derived from the seed program and the evaluator file, so the
same code serves all tasks.
"""

from __future__ import annotations

import ast
import builtins
import hashlib
import json
import re
import symtable
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

DEFAULT_ALLOWED_THIRD_PARTY = ("numpy", "scipy", "pandas", "networkx")

_EVOLVE_START = re.compile(r"EVOLVE-BLOCK-START")
_EVOLVE_END = re.compile(r"EVOLVE-BLOCK-END")
_MODULE_DUNDERS = {
    "__name__", "__file__", "__doc__", "__spec__", "__loader__", "__package__",
    "__builtins__", "__path__", "__annotations__", "__dict__", "__cached__",
}
_BUILTIN_NAMES = set(dir(builtins)) | _MODULE_DUNDERS
_DYNAMIC_NAME_HOOKS = {"exec", "eval", "globals", "vars", "locals", "__import__"}
_IMPORT_ERRORS = {"ImportError", "ModuleNotFoundError", "Exception", "BaseException"}


# --------------------------------------------------------------------------- #
# Normalised hash (same as shinka/database/tie_aware.py on the tie_aware branch)
# --------------------------------------------------------------------------- #
class _StripDocstrings(ast.NodeTransformer):
    def _strip_body(self, body: list) -> list:
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(getattr(body[0], "value", None), ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            return body[1:] or [ast.Pass()]
        return body

    def visit_Module(self, node):
        self.generic_visit(node)
        node.body = self._strip_body(node.body)
        return node

    def visit_FunctionDef(self, node):
        self.generic_visit(node)
        node.body = self._strip_body(node.body)
        return node

    visit_AsyncFunctionDef = visit_FunctionDef
    visit_ClassDef = visit_FunctionDef


def normalized_code_hash(code: Optional[str]) -> str:
    """SHA-256 prefix of the code with comments, docstrings and layout removed."""
    raw = (code or "").strip()
    if not raw:
        return "empty"
    try:
        canonical = ast.unparse(_StripDocstrings().visit(ast.parse(raw)))
    except Exception:
        no_comments = re.sub(r"#[^\r\n]*", "", raw)
        canonical = re.sub(r"\s+", " ", no_comments).strip()
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


# --------------------------------------------------------------------------- #
# Small AST helpers
# --------------------------------------------------------------------------- #
def _is_main_guard(node: ast.stmt) -> bool:
    if not isinstance(node, ast.If):
        return False
    t = node.test
    return (
        isinstance(t, ast.Compare)
        and isinstance(t.left, ast.Name)
        and t.left.id == "__name__"
        and len(t.comparators) == 1
        and isinstance(t.comparators[0], ast.Constant)
        and t.comparators[0].value == "__main__"
    )


def _module_level_stmts(tree: ast.Module) -> Iterable[ast.stmt]:
    """Statements executed at import, descending into if/try/with/for blocks
    but not into functions, classes or the ``__main__`` guard."""
    stack = list(reversed(tree.body))
    while stack:
        node = stack.pop()
        if _is_main_guard(node):
            continue
        yield node
        children: List[ast.stmt] = []
        if isinstance(node, (ast.If, ast.For, ast.AsyncFor, ast.While)):
            children = node.body + node.orelse
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            children = node.body
        elif isinstance(node, ast.Try) or (
            sys.version_info >= (3, 11) and isinstance(node, getattr(ast, "TryStar", ()))
        ):
            children = node.body + node.orelse + node.finalbody
            for h in node.handlers:
                children += h.body
        stack.extend(reversed(children))


def _bound_names(stmt: ast.stmt) -> List[Tuple[str, ast.stmt]]:
    out: List[Tuple[str, ast.stmt]] = []
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        out.append((stmt.name, stmt))
    elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
        for a in stmt.names:
            if a.name != "*":
                out.append(((a.asname or a.name).split(".")[0], stmt))
    else:
        targets: List[ast.AST] = []
        if isinstance(stmt, ast.Assign):
            targets = list(stmt.targets)
        elif isinstance(stmt, (ast.AnnAssign, ast.AugAssign)):
            targets = [stmt.target]
        elif isinstance(stmt, (ast.For, ast.AsyncFor)):
            targets = [stmt.target]
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            targets = [i.optional_vars for i in stmt.items if i.optional_vars]
        for t in targets:
            for n in ast.walk(t):
                if isinstance(n, ast.Name):
                    out.append((n.id, stmt))
    return out


def _module_bindings(tree: ast.Module) -> Dict[str, List[ast.stmt]]:
    b: Dict[str, List[ast.stmt]] = {}
    for stmt in _module_level_stmts(tree):
        for name, node in _bound_names(stmt):
            b.setdefault(name, []).append(node)
    return b


@dataclass
class CallSite:
    caller: str  # "evaluator", "read-only code", or the calling function's name
    line: int
    npos: int
    kwnames: Tuple[str, ...]


def _call_site(call: ast.Call, caller: str) -> Optional[CallSite]:
    if any(isinstance(a, ast.Starred) for a in call.args):
        return None
    if any(k.arg is None for k in call.keywords):
        return None
    return CallSite(caller, call.lineno, len(call.args), tuple(k.arg for k in call.keywords))


def _signature_problem(fn: ast.FunctionDef, site: CallSite) -> Optional[str]:
    """Return why ``site`` cannot bind to ``fn``'s signature, or None."""
    a = fn.args
    posonly = [p.arg for p in a.posonlyargs]
    regular = [p.arg for p in a.args]
    positional = posonly + regular
    n_def = len(a.defaults)
    required_pos = positional[: len(positional) - n_def] if n_def else positional
    kwonly = [p.arg for p in a.kwonlyargs]
    required_kw = [p.arg for p, d in zip(a.kwonlyargs, a.kw_defaults) if d is None]

    if site.npos > len(positional) and a.vararg is None:
        return f"takes at most {len(positional)} positional argument(s) but {site.npos} are given"
    filled = set(positional[: site.npos])
    for kw in site.kwnames:
        if kw in filled:
            return f"gets multiple values for argument '{kw}'"
        if kw in regular or kw in kwonly:
            filled.add(kw)
        elif a.kwarg is not None:
            continue
        elif kw in posonly:
            return f"has '{kw}' as positional-only, but it is passed by keyword"
        else:
            return f"has no parameter named '{kw}'"
    missing = [p for p in required_pos + required_kw if p not in filled]
    if missing:
        return "is missing required argument(s) " + ", ".join(f"'{m}'" for m in missing)
    return None


def _describe_call(site: CallSite) -> str:
    parts = [f"{site.npos} positional"]
    if site.kwnames:
        parts.append("keyword " + ", ".join(site.kwnames))
    return " and ".join(parts)


# --------------------------------------------------------------------------- #
# Scope-aware traversal (symtable gives the truth about which names are global)
# --------------------------------------------------------------------------- #
class _ScopeWalker:
    """Pairs AST scope nodes with their symtable tables, in source order."""

    _SCOPE_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)

    def __init__(self, tree: ast.Module, table: symtable.SymbolTable):
        self.tree = tree
        self.table = table
        self.global_calls: List[Tuple[str, ast.Call, str]] = []  # (callee, call, caller)
        self.table_for: Dict[int, symtable.SymbolTable] = {}
        self.ok = True

    @staticmethod
    def _key(node) -> Tuple[str, str, int]:
        if isinstance(node, ast.Lambda):
            return ("function", "lambda", node.lineno)
        kind = "class" if isinstance(node, ast.ClassDef) else "function"
        return (kind, node.name, node.lineno)

    def _children_map(self, table: symtable.SymbolTable) -> Dict[Tuple[str, str, int], List]:
        m: Dict[Tuple[str, str, int], List] = {}
        for ch in table.get_children():
            t = ch.get_type()
            kind = getattr(t, "value", t)  # enum on 3.13, str before
            kind = "class" if kind == "class" else "function"
            m.setdefault((kind, ch.get_name(), ch.get_lineno()), []).append(ch)
        return m

    def run(self):
        self._visit_body(self.tree, self.table, "<module>")

    def _is_global(self, table: symtable.SymbolTable, name: str) -> bool:
        if table.get_type() in ("module", getattr(symtable.SymbolTableType, "MODULE", "module")):
            return True
        try:
            sym = table.lookup(name)
        except KeyError:
            return True
        return sym.is_global()

    def _visit_body(self, node, table, caller):
        cmap = self._children_map(table)
        for child in ast.iter_child_nodes(node):
            self._visit(child, table, cmap, caller)

    def _visit(self, node, table, cmap, caller):
        if isinstance(node, self._SCOPE_NODES):
            # decorators, defaults and bases are evaluated in the enclosing scope
            outer: List[ast.AST] = []
            if not isinstance(node, ast.Lambda):
                outer += node.decorator_list
            if isinstance(node, ast.ClassDef):
                outer += node.bases + [k.value for k in node.keywords]
            else:
                outer += [d for d in node.args.defaults] + [
                    d for d in node.args.kw_defaults if d is not None
                ]
            for o in outer:
                self._visit(o, table, cmap, caller)
            lst = cmap.get(self._key(node))
            if not lst:
                self.ok = False  # could not pair with symtable: skip inside
                return
            sub = lst.pop(0)
            self.table_for[id(node)] = sub
            name = caller if isinstance(node, ast.Lambda) else node.name
            inner = node.body if isinstance(node.body, list) else [node.body]
            sub_map = self._children_map(sub)
            for stmt in inner:
                self._visit(stmt, sub, sub_map, name)
            return
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if self._is_global(table, node.func.id):
                self.global_calls.append((node.func.id, node, caller))
        for child in ast.iter_child_nodes(node):
            self._visit(child, table, cmap, caller)


class _DefiniteScanner:
    """Finds name loads and calls that certainly execute.

    Starts from module-level code and the entry functions, follows calls to
    module-level functions, and only looks at statements that run on every
    path: not inside if/else branches, loop bodies, try blocks (a NameError
    there may be caught), lambdas, comprehensions, the untaken side of
    ``x if c else y`` or the short-circuited operands of ``and``/``or``, and
    nothing after an unconditional return/raise. Statements inside ``with``
    bodies count.
    """

    _COMPS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)

    def __init__(self, tree, module_table, table_for, single_def):
        self.module_table = module_table
        self.table_for = table_for
        self.single_def = single_def
        self.names: List[Tuple[str, int, symtable.SymbolTable]] = []
        self.calls: List[Tuple[str, ast.Call, str]] = []
        self._visited: Set[int] = set()
        self._queue: List[Tuple[list, symtable.SymbolTable, str]] = [
            (tree.body, module_table, "<module>")
        ]

    def add_entry(self, fn: ast.FunctionDef) -> None:
        self._enqueue(fn)

    def _enqueue(self, fn) -> None:
        if id(fn) in self._visited:
            return
        tbl = self.table_for.get(id(fn))
        if tbl is None:
            return
        self._visited.add(id(fn))
        self._queue.append((fn.body, tbl, fn.name))

    def run(self) -> None:
        while self._queue:
            body, table, caller = self._queue.pop()
            self._body(body, table, caller)

    def _is_global(self, table, name) -> bool:
        if table is self.module_table:
            return True
        try:
            return table.lookup(name).is_global()
        except KeyError:
            return False

    @staticmethod
    def _exits(st, in_loop: bool) -> bool:
        """Can ``st`` leave the current block early (return/raise, or
        break/continue of the loop being scanned)?"""
        stack = [(st, in_loop)]
        while stack:
            n, loop = stack.pop()
            if isinstance(n, (ast.Return, ast.Raise)):
                return True
            if loop and isinstance(n, (ast.Break, ast.Continue)):
                return True
            for ch in ast.iter_child_nodes(n):
                if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
                    continue
                inner_loop = loop and not isinstance(n, (ast.For, ast.AsyncFor, ast.While))
                stack.append((ch, inner_loop if n is not st or not isinstance(st, (ast.For, ast.AsyncFor, ast.While)) else False))
        return False

    @staticmethod
    def _nonempty_iter(it, literal_lists: Set[str]) -> bool:
        if isinstance(it, (ast.List, ast.Tuple, ast.Set)):
            return bool(it.elts) and not any(isinstance(e, ast.Starred) for e in it.elts)
        if isinstance(it, ast.Name):
            return it.id in literal_lists
        if (
            isinstance(it, ast.Call)
            and isinstance(it.func, ast.Name)
            and it.func.id == "range"
            and not it.keywords
            and 1 <= len(it.args) <= 3
            and all(isinstance(x, ast.Constant) and type(x.value) is int for x in it.args)
        ):
            try:
                return len(range(*[x.value for x in it.args])) > 0
            except (ValueError, TypeError):
                return False
        return False

    def _body(self, stmts, table, caller, in_loop=False, literal_lists=None):
        literal_lists = set(literal_lists or ())
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                outer = list(st.decorator_list)
                if isinstance(st, ast.ClassDef):
                    outer += st.bases
                else:
                    outer += st.args.defaults + [d for d in st.args.kw_defaults if d]
                for o in outer:
                    self._expr(o, table, caller)
                continue
            if _is_main_guard(st):
                continue
            if isinstance(st, ast.If):
                self._expr(st.test, table, caller)
            elif isinstance(st, (ast.For, ast.AsyncFor)):
                self._expr(st.iter, table, caller)
                if self._nonempty_iter(st.iter, literal_lists):
                    self._body(st.body, table, caller, True, literal_lists)
            elif isinstance(st, ast.While):
                self._expr(st.test, table, caller)
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                for item in st.items:
                    self._expr(item.context_expr, table, caller)
                self._body(st.body, table, caller, in_loop, literal_lists)
            elif isinstance(st, ast.stmt) and hasattr(st, "body"):
                pass  # try / match / anything else with nested blocks
            else:
                self._expr(st, table, caller)
                if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                    name = st.targets[0].id
                    if self._nonempty_iter(st.value, set()) and isinstance(st.value, (ast.List, ast.Tuple, ast.Set)):
                        literal_lists.add(name)
                    else:
                        literal_lists.discard(name)
            if self._exits(st, in_loop):
                break

    def _expr(self, node, table, caller):
        if isinstance(node, ast.Lambda):
            return
        if isinstance(node, self._COMPS):
            self._expr(node.generators[0].iter, table, caller)
            return
        if isinstance(node, ast.IfExp):
            self._expr(node.test, table, caller)
            return
        if isinstance(node, ast.BoolOp):
            self._expr(node.values[0], table, caller)
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if self._is_global(table, node.id):
                self.names.append((node.id, node.lineno, table))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if self._is_global(table, node.func.id):
                self.calls.append((node.func.id, node, caller))
                fn = self.single_def(node.func.id)
                if fn is not None:
                    self._enqueue(fn)
        for child in ast.iter_child_nodes(node):
            self._expr(child, table, caller)


def _annotation_only_names(tree: ast.Module) -> Set[str]:
    """Names that appear only inside annotations (not evaluated under
    ``from __future__ import annotations``; treated as safe either way)."""
    in_ann: Set[str] = set()
    elsewhere: Set[str] = set()

    def ann_nodes(n):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            a = n.args
            for p in a.posonlyargs + a.args + a.kwonlyargs + [a.vararg, a.kwarg]:
                if p is not None and p.annotation is not None:
                    yield p.annotation
            if n.returns is not None:
                yield n.returns
        elif isinstance(n, ast.AnnAssign):
            yield n.annotation

    ann_ids = set()
    for n in ast.walk(tree):
        for a in ann_nodes(n):
            for x in ast.walk(a):
                ann_ids.add(id(x))
                if isinstance(x, ast.Name):
                    in_ann.add(x.id)
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and id(n) not in ann_ids:
            elsewhere.add(n.id)
    return in_ann - elsewhere


# --------------------------------------------------------------------------- #
# The gate
# --------------------------------------------------------------------------- #
@dataclass
class PreflightResult:
    ok: bool
    failed_checks: List[str] = field(default_factory=list)
    messages: List[str] = field(default_factory=list)
    code_hash: Optional[str] = None

    def feedback(self) -> str:
        return "\n".join(f"- {m}" for m in self.messages)


def _evolve_line_range(code: str) -> Optional[Tuple[int, int]]:
    start = end = None
    for i, line in enumerate(code.splitlines(), 1):
        if start is None and _EVOLVE_START.search(line):
            start = i
        elif start is not None and _EVOLVE_END.search(line):
            end = i
            break
    if start is None or end is None:
        return None
    return start, end


def _evaluator_entry_calls(evaluator_code: str) -> List[Tuple[str, CallSite]]:
    """``prog.f(...)`` calls where ``prog = <...>load_program(...)``."""
    try:
        tree = ast.parse(evaluator_code)
    except SyntaxError:
        return []
    prog_vars: Set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call):
            f = n.value.func
            fname = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
            # only the candidate: load_program(<parameter>), not load_program(HERE / "data.py")
            args = n.value.args
            if fname == "load_program" and args and isinstance(args[0], ast.Name):
                prog_vars |= {t.id for t in n.targets if isinstance(t, ast.Name)}
    out = []
    for n in ast.walk(tree):
        if (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and isinstance(n.func.value, ast.Name)
            and n.func.value.id in prog_vars
        ):
            site = _call_site(n, "evaluator")
            if site is not None:
                out.append((n.func.attr, site))
            else:
                out.append((n.func.attr, CallSite("evaluator", n.lineno, -1, ())))
    return out


class PreflightGate:
    def _is_installed(self, mod: str) -> bool:
        if not self.allow_installed or not mod:
            return False
        if mod not in self._installed:
            import importlib.util

            try:
                self._installed[mod] = importlib.util.find_spec(mod) is not None
            except (ImportError, ValueError):
                self._installed[mod] = False
        return self._installed[mod]

    def __init__(
        self,
        seed_code: str,
        evaluator_code: Optional[str] = None,
        allowed_modules: Iterable[str] = DEFAULT_ALLOWED_THIRD_PARTY,
        local_modules: Iterable[str] = (),
        check_duplicates: bool = True,
        log_path: Optional[str] = None,
        allow_installed: bool = True,
    ):
        # allow_installed: a module outside the list is still fine if it can be
        # imported in THIS interpreter -- the evaluator runs in the same venv, so
        # this is exactly what it would find (sklearn / matplotlib on the cluster).
        self.allow_installed = allow_installed
        self._installed: Dict[str, bool] = {}
        self.check_duplicates = check_duplicates
        self.log_path = Path(log_path) if log_path else None
        self.known_hashes: Set[str] = set()

        seed_tree = ast.parse(seed_code)
        seed_imports = {m for m, _, _ in self._imports(seed_tree)}
        self.allowed_modules: Set[str] = (
            set(getattr(sys, "stdlib_module_names", ()))
            | set(allowed_modules)
            | set(local_modules)
            | seed_imports
            | {"__future__"}
        )

        # required: name -> call sites (empty list = must exist, not called)
        self.required: Dict[str, List[CallSite]] = {}
        self.required_by: Dict[str, str] = {}
        if evaluator_code:
            for name, site in _evaluator_entry_calls(evaluator_code):
                self.required.setdefault(name, [])
                self.required_by.setdefault(name, "the evaluator")
                if site.npos >= 0:
                    self.required[name].append(site)
        self._add_readonly_requirements(seed_code, seed_tree)
        self.remember(seed_code)

        # The gate must accept the seed itself; drop anything it would reject.
        res = self.check(seed_code, record=False, duplicates=False)
        if not res.ok:
            raise ValueError(
                "Pre-flight gate rejects the seed program:\n" + res.feedback()
            )

    # ------------------------------------------------------------------ #
    def _add_readonly_requirements(self, seed_code: str, tree: ast.Module) -> None:
        rng = _evolve_line_range(seed_code)
        if rng is None:
            return
        start, end = rng
        inside = lambda n: start <= n.lineno <= end  # noqa: E731
        inside_bound: Set[str] = set()
        outside_bound: Set[str] = set()
        for stmt in _module_level_stmts(tree):
            for name, _ in _bound_names(stmt):
                (inside_bound if inside(stmt) else outside_bound).add(name)
        evolved_only = inside_bound - outside_bound
        for stmt in tree.body:
            if inside(stmt) or _is_main_guard(stmt):
                continue
            caller = getattr(stmt, "name", "read-only code")
            for n in ast.walk(stmt):
                if isinstance(n, ast.Name) and n.id in evolved_only:
                    self.required.setdefault(n.id, [])
                    self.required_by.setdefault(n.id, f"read-only `{caller}`")
                if (
                    isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Name)
                    and n.func.id in evolved_only
                ):
                    site = _call_site(n, caller)
                    if site is not None:
                        self.required.setdefault(n.func.id, []).append(site)

    @staticmethod
    def _imports(tree: ast.Module):
        """Yield (top-level module, line, guarded) for imports reachable at runtime."""

        def guarded_try(t) -> bool:
            for h in t.handlers:
                if h.type is None:
                    return True
                types = h.type.elts if isinstance(h.type, ast.Tuple) else [h.type]
                for ty in types:
                    if isinstance(ty, ast.Name) and ty.id in _IMPORT_ERRORS:
                        return True
            return False

        def walk(nodes, guarded):
            for n in nodes:
                if _is_main_guard(n):
                    continue
                if isinstance(n, ast.Import):
                    for a in n.names:
                        yield a.name.split(".")[0], n.lineno, guarded
                elif isinstance(n, ast.ImportFrom):
                    if n.level == 0 and n.module:
                        yield n.module.split(".")[0], n.lineno, guarded
                elif isinstance(n, ast.Try):
                    g = guarded or guarded_try(n)
                    yield from walk(n.body, g)
                    for h in n.handlers:
                        yield from walk(h.body, guarded)
                    yield from walk(n.orelse, guarded)
                    yield from walk(n.finalbody, guarded)
                else:
                    for field_name in ("body", "orelse", "finalbody", "handlers"):
                        sub = getattr(n, field_name, None)
                        if isinstance(sub, list):
                            yield from walk(
                                [s for s in sub if isinstance(s, ast.AST)], guarded
                            )
                    if isinstance(n, ast.ExceptHandler):
                        pass

        yield from walk(tree.body, False)

    # ------------------------------------------------------------------ #
    def remember(self, code: str) -> None:
        self.known_hashes.add(normalized_code_hash(code))

    def check(self, code: str, record: bool = True, duplicates: bool = True,
              context: Optional[dict] = None) -> PreflightResult:
        res = self._check(code, duplicates=duplicates and self.check_duplicates)
        if record:
            self._log(res, context or {})
        return res

    def _check(self, code: str, duplicates: bool) -> PreflightResult:
        res = PreflightResult(ok=True)

        # 1. syntax
        try:
            tree = ast.parse(code)
            table = symtable.symtable(code, "<candidate>", "exec")
        except SyntaxError as e:
            res.ok = False
            res.failed_checks.append("syntax")
            res.messages.append(
                f"SyntaxError at line {e.lineno}: {e.msg}"
                + (f"  ->  {e.text.strip()}" if e.text else "")
            )
            return res

        bindings = _module_bindings(tree)
        walker = _ScopeWalker(tree, table)
        try:
            walker.run()
        except Exception:
            walker.ok = False

        def single_def(name) -> Optional[ast.FunctionDef]:
            nodes = bindings.get(name, [])
            if len(nodes) == 1 and isinstance(nodes[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
                if not nodes[0].decorator_list:
                    return nodes[0]
            return None

        # 2. interface contract
        iface: List[str] = []
        for name, sites in self.required.items():
            if name not in bindings:
                iface.append(
                    f"`{name}` is used by {self.required_by[name]} but is not defined "
                    f"at module level. Keep a module-level definition of `{name}`."
                )
                continue
            fn = single_def(name)
            if fn is None:
                continue
            for site in sites:
                prob = _signature_problem(fn, site)
                if prob:
                    iface.append(
                        f"{self.required_by[name]} calls `{name}` with "
                        f"{_describe_call(site)} argument(s), but "
                        f"`def {name}({ast.unparse(fn.args)})` (line {fn.lineno}) {prob}. "
                        f"The caller cannot be changed, so `{name}` must accept this call."
                    )
                    break
        scanner = None
        if walker.ok:
            scanner = _DefiniteScanner(tree, table, walker.table_for, single_def)
            for name in self.required:
                fn = single_def(name)
                if fn is not None:
                    scanner.add_entry(fn)
            try:
                scanner.run()
            except Exception:
                scanner = None
        if scanner is not None:
            seen: Set[Tuple[str, int]] = set()
            for name, call, caller in scanner.calls:
                fn = single_def(name)
                if fn is None:
                    continue
                site = _call_site(call, caller)
                if site is None or (name, site.line) in seen:
                    continue
                seen.add((name, site.line))
                prob = _signature_problem(fn, site)
                if prob:
                    iface.append(
                        f"line {site.line}: `{caller}` calls `{name}` with "
                        f"{_describe_call(site)} argument(s), but "
                        f"`def {name}({ast.unparse(fn.args)})` (line {fn.lineno}) {prob}."
                    )
        if iface:
            res.ok = False
            res.failed_checks.append("interface")
            res.messages.extend(iface)

        # 3. undefined names
        undefined = (
            self._undefined_names(tree, table, bindings, scanner) if scanner else []
        )
        if undefined:
            res.ok = False
            res.failed_checks.append("names")
            for name, line in undefined:
                res.messages.append(
                    f"line {line}: NameError: `{name}` is used on a path that always runs "
                    f"but is never defined, imported, or a builtin."
                )

        # 4. imports
        bad = []
        for mod, line, guarded in self._imports(tree):
            if not guarded and mod not in self.allowed_modules and not self._is_installed(mod):
                bad.append((mod, line))
        if bad:
            res.ok = False
            res.failed_checks.append("imports")
            for mod, line in bad:
                res.messages.append(
                    f"line {line}: imports `{mod}`, which is not available. Use only the "
                    f"Python standard library and "
                    f"{', '.join(sorted(DEFAULT_ALLOWED_THIRD_PARTY))}."
                )

        # 5. duplicate (only worth reporting when everything else passed)
        res.code_hash = normalized_code_hash(code)
        if res.ok and duplicates and res.code_hash in self.known_hashes:
            res.ok = False
            res.failed_checks.append("duplicate")
            res.messages.append(
                "The edited program is identical (ignoring comments, docstrings and "
                "formatting) to a program that was already evaluated. Make a change "
                "to the algorithm itself."
            )
        return res

    def _undefined_names(self, tree, table, bindings, scanner) -> List[Tuple[str, int]]:
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names):
                return []

        def uses_dynamic_builtin(t, is_module) -> bool:
            # exec/globals/... can bind names we cannot see; only the builtins count,
            # not a parameter or local that happens to be called ``vars``.
            for sym in t.get_symbols():
                if sym.get_name() in _DYNAMIC_NAME_HOOKS and sym.is_referenced():
                    if (is_module and not sym.is_assigned()) or (not is_module and sym.is_global()):
                        return True
            return any(uses_dynamic_builtin(ch, False) for ch in t.get_children())

        if uses_dynamic_builtin(table, True):
            return []
        module_bound: Set[str] = set(bindings)
        for sym in table.get_symbols():
            if sym.is_assigned() or sym.is_imported():
                module_bound.add(sym.get_name())

        def declared_globals(t):
            for sym in t.get_symbols():
                if sym.is_declared_global() and sym.is_assigned():
                    module_bound.add(sym.get_name())
            for ch in t.get_children():
                declared_globals(ch)

        declared_globals(table)
        skip = _annotation_only_names(tree)
        out: Dict[str, int] = {}
        for name, line, _tbl in scanner.names:
            if name in module_bound or name in _BUILTIN_NAMES or name in skip:
                continue
            out[name] = min(out.get(name, line), line)
        return sorted(out.items(), key=lambda kv: kv[1])

    # ------------------------------------------------------------------ #
    def _log(self, res: PreflightResult, context: dict) -> None:
        if self.log_path is None:
            return
        rec = {
            "time": time.time(),
            "ok": res.ok,
            "failed_checks": res.failed_checks,
            "messages": res.messages,
            "code_hash": res.code_hash,
            **context,
        }
        try:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        except OSError:
            pass


def local_module_names(*dirs: Optional[str]) -> Set[str]:
    """Importable module names that sit next to the program or evaluator."""
    out: Set[str] = set()
    for d in dirs:
        if not d:
            continue
        p = Path(d)
        if not p.is_dir():
            continue
        for child in p.iterdir():
            if child.suffix == ".py":
                out.add(child.stem)
            elif child.is_dir() and (child / "__init__.py").exists():
                out.add(child.name)
    return out


def repair_prompt(res: PreflightResult, patch_type: str) -> str:
    if patch_type == "diff":
        how = (
            "Reply with SEARCH/REPLACE edits in the same format as before. The edits "
            "are applied to YOUR edited version (the one that failed), so SEARCH text "
            "must match that version."
        )
    else:
        how = "Reply with the complete corrected program in the same format as before."
    return (
        "Your program was NOT evaluated: a static pre-flight check found problems that "
        "would make it fail before scoring.\n\n"
        f"{res.feedback()}\n\n"
        "Fix exactly these problems and keep the rest of your idea unchanged. " + how
    )


def repair_prompt_diff(res: PreflightResult, code: str, language: str = "python") -> str:
    """Repair request for a whole-program reply (full / cross / fix): instead of asking
    for the complete program again inside a conversation that already holds one or
    two programs (which no longer fits a 16k context for long programs), show only
    the failing program and ask for SEARCH/REPLACE edits to it."""
    return (
        "The program below was NOT evaluated: a static pre-flight check found problems "
        "that would make it fail before scoring.\n\n"
        f"{res.feedback()}\n\n"
        "Fix exactly these problems with SEARCH/REPLACE edits (format in the system "
        "message) applied to THIS program, and keep everything else unchanged. If a "
        "required function is missing, add it back with the same name and signature.\n\n"
        f"```{language}\n{code}\n```"
    )
