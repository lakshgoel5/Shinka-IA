"""Harness patches + instrumentation for SkyDiscover (installed by run_ahd.py before the run).

Nothing in vendor/skydiscover is modified; behaviour is switched by environment variables so the
same launcher runs the shipped baseline (all off) and each intervention (one flag at a time).

  AHD_LOG_DIR       directory for events.jsonl / replay.jsonl (required to log anything)
  AHD_DIFF_MODE     shipped (default, untouched) | exact | tolerant | tolerant_atomic     [R2]
  AHD_FUZZY         1 = enable L3 fuzzy single-block matching in tolerant modes
  AHD_REWRITE_FALLBACK  1 = if no usable diff, splice a fenced full rewrite into the parent's EVOLVE-BLOCK
  AHD_SCREEN        1 = reject syntax errors / no-op children before they are evaluated  [R5 subset]
  AHD_TOKEN_BUDGET  e.g. 8250: drop context programs until the prompt fits (0 = off)    [R1]
  AHD_MAX_EVALS     stop after N real evaluations of candidate programs (0 = off)
  AHD_VALID_ONLY    1 = parents and context programs must have combined_score > 0 whenever such programs exist
  AHD_BOOTSTRAP     1 = while NO program scores above 0, tell the model to write a simple, safe, valid solution
  AHD_STAG_REL      e.g. 0.001: stagnation threshold = min(0.01, STAG_REL * best score) instead of the absolute 0.01
  AHD_TOKENIZER     path to a tokenizer.json (default: Qwen2.5 tokenizer in the HF cache, else chars/3.8)

Events logged (one JSON per line): llm, prompt, parse, eval.
replay.jsonl keeps (parent, raw response) of every parsed attempt so alternative matchers can be
replayed offline with no extra LLM calls (see replay_diffs.py).
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ahd_diff as D  # noqa: E402

_TOK = None


def _tok():
    global _TOK
    if _TOK is None:
        from tokenizers import Tokenizer
        explicit = os.environ.get("AHD_TOKENIZER")
        p = [explicit] if explicit and os.path.exists(explicit) else glob.glob(str(Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/*/tokenizer.json"))
        _TOK = Tokenizer.from_file(p[0]) if p else False
    return _TOK


def count_tokens(system: str, user: str) -> int:
    t = _tok()
    if not t:
        return int((len(system) + len(user)) / 3.8)
    return 3 + 16 + len(t.encode(system or "").ids) + len(t.encode(user or "").ids)


class State:
    evals = 0
    attempts = 0
    call_kind = None   # set by ahd/critic.py so its calls are logged under their own kind
    reserve = 0        # tokens of critic text that will be appended to the prompt
    post_eval = None   # hook of ahd/critic.py, run after each evaluation
    orig_eval = None   # the evaluator without counting (used for analysis-only evaluations)


def _log(name, **kw):
    d = os.environ.get("AHD_LOG_DIR")
    if not d:
        return
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, name), "a") as f:
        f.write(json.dumps({"t": time.time(), **kw}, default=str) + "\n")


def _classify_shipped(err):
    if err is None:
        return "ok"
    if "No valid diffs" in err or "No valid solution" in err:
        return "no_blocks"
    if "did not match" in err:
        return "no_match"
    return "other"


def install():
    import skydiscover.optimize.search.default_discovery_controller as dc

    C = dc.DiscoveryController
    mode = os.environ.get("AHD_DIFF_MODE", "shipped")
    fuzzy = os.environ.get("AHD_FUZZY") == "1"
    screen = os.environ.get("AHD_SCREEN") == "1"
    rewrite = os.environ.get("AHD_REWRITE_FALLBACK") == "1"
    budget = int(os.environ.get("AHD_TOKEN_BUDGET", "0") or 0)
    max_evals = int(os.environ.get("AHD_MAX_EVALS", "0") or 0)
    valid_only = os.environ.get("AHD_VALID_ONLY") == "1"
    bootstrap = os.environ.get("AHD_BOOTSTRAP") == "1"
    stag_rel = float(os.environ.get("AHD_STAG_REL", "0") or 0)

    def _score(p):
        try:
            return float((p.metrics or {}).get("combined_score") or 0.0)
        except (TypeError, ValueError):
            return 0.0

    def _no_valid(db):
        return not any(_score(p) > 0 for p in db.programs.values())

    BOOT_NOTE = (
        "\n\nNOTE: no program has scored above 0 so far. Do not make a small tweak. Rewrite the whole function "
        "body so that it returns a simple, safe answer that is VALID under every rule above, even if it is "
        "mediocre. Whatever you compute, finish by checking each validity rule and repairing the result so that "
        "it satisfies all of them before it is returned."
    )

    # ---------------- LLM call logging ----------------
    orig_call = C._call_llm

    async def call_llm(self, system_message, user_message, **kw):
        t0 = time.time()
        res = await orig_call(self, system_message, user_message, **kw)
        kind = State.call_kind or "ping" if kw.get("max_tokens") == 1 or State.call_kind else ("strategy" if "EvolvedProgramDatabase" in (user_message or "") else "solution")
        _log("events.jsonl", ev="llm", kind=kind, prompt_tokens=count_tokens(system_message, user_message),
             out_chars=len(res.text or ""), lat_s=round(time.time() - t0, 3))
        State.attempts += 1
        return res

    C._call_llm = call_llm

    # ---------------- R1: token-budgeted prompt ----------------
    orig_build = C._build_prompt

    def build_prompt(self, current_program, context_programs, failed_attempts):
        prompt = orig_build(self, current_program, context_programs, failed_attempts)
        before = count_tokens(prompt["system"], prompt["user"])
        n_ctx0 = sum(len(v) for v in context_programs.values()) if isinstance(context_programs, dict) else len(context_programs)
        after, n_ctx = before, n_ctx0
        limit = budget - State.reserve
        if budget and before > limit:
            if State.reserve and before <= budget:
                _log("events.jsonl", ev="cap_drop", tokens=before, reserve=State.reserve)
            ctx = {k: list(v) for k, v in context_programs.items()} if isinstance(context_programs, dict) else {"": list(context_programs)}
            fa = list(failed_attempts)
            while after > limit:
                keys = [k for k, v in ctx.items() if v]
                if keys:
                    ctx[keys[-1]].pop()
                elif len(fa) > 1:
                    fa = fa[-1:]
                else:
                    break
                prompt = orig_build(self, current_program, ctx, fa)
                after = count_tokens(prompt["system"], prompt["user"])
                n_ctx = sum(len(v) for v in ctx.values())
        _log("events.jsonl", ev="prompt", tokens_before=before, tokens_after=after, ctx_before=n_ctx0, ctx_after=n_ctx,
             over_8384=after > 8384)
        return prompt

    if budget:
        C._build_prompt = build_prompt
    else:
        def logged_build(self, current_program, context_programs, failed_attempts):
            prompt = orig_build(self, current_program, context_programs, failed_attempts)
            tk = count_tokens(prompt["system"], prompt["user"])
            _log("events.jsonl", ev="prompt", tokens_before=tk, tokens_after=tk, ctx_before=-1, ctx_after=-1, over_8384=tk > 8384)
            return prompt
        C._build_prompt = logged_build

    # ---------------- R2/R5: diff application + screens ----------------
    orig_parse = C._parse_llm_response

    def parse(self, llm_response, parent_solution, iteration, attempt, retry_times):
        if not self.config.diff_based_generation:
            return orig_parse(self, llm_response, parent_solution, iteration, attempt, retry_times)
        kind = "strategy" if "EvolvedProgramDatabase" in parent_solution else "solution"
        _log("replay.jsonl", kind=kind, iteration=iteration, attempt=attempt, parent=parent_solution, response=llm_response)
        if mode == "shipped":
            child, summary, err = orig_parse(self, llm_response, parent_solution, iteration, attempt, retry_times)
            outcome = _classify_shipped(err)
            if child is None and rewrite:
                rc, why = D.splice_rewrite(parent_solution, llm_response)
                if rc is not None:
                    child, summary, err, outcome = rc, "Full rewrite (spliced into EVOLVE-BLOCK)", None, "ok_rewrite"
            sc = D.screen_child(parent_solution, child) if child else None
            if screen and child and sc != "ok":
                err2 = f"Candidate rejected before evaluation: {sc}"
                _log("events.jsonl", ev="parse", kind=kind, outcome=sc, mode=mode)
                return None, None, err2
            _log("events.jsonl", ev="parse", kind=kind, outcome=outcome if sc in (None, "ok") else f"ok_{sc}", mode=mode)
            return child, summary, err
        blocks = D.extract_blocks(llm_response, tolerant=(mode != "exact"))
        child, info = (None, {"levels": [], "applied": 0, "failed": 0})
        if blocks:
            child, info = D.apply_diff(parent_solution, llm_response, mode=mode, fuzzy=fuzzy)
        if child is None and rewrite:
            rc, why = D.splice_rewrite(parent_solution, llm_response)
            if rc is not None:
                sc = D.screen_child(parent_solution, rc)
                if screen and sc != "ok":
                    _log("events.jsonl", ev="parse", kind=kind, outcome=sc, mode=mode)
                    return None, None, f"Candidate rejected before evaluation: {sc}"
                _log("events.jsonl", ev="parse", kind=kind, outcome="ok_rewrite", mode=mode)
                return rc, "Full rewrite (spliced into EVOLVE-BLOCK)", None
        if not blocks:
            _log("events.jsonl", ev="parse", kind=kind, outcome="no_blocks", mode=mode)
            return None, None, "No valid diffs found in response"
        if child is None:
            outcome = "no_match" if info["applied"] == 0 else "atomic_reject"
            _log("events.jsonl", ev="parse", kind=kind, outcome=outcome, mode=mode, levels=info["levels"])
            return None, None, "Diff SEARCH blocks did not match parent solution - no changes applied"
        sc = D.screen_child(parent_solution, child)
        if screen and sc != "ok":
            _log("events.jsonl", ev="parse", kind=kind, outcome=sc, mode=mode, levels=info["levels"])
            return None, None, f"Candidate rejected before evaluation: {sc}"
        _log("events.jsonl", ev="parse", kind=kind, outcome="ok" if sc == "ok" else f"ok_{sc}", mode=mode,
             levels=info["levels"], failed_blocks=info["failed"])
        return child, dc.format_diff_summary(blocks), None

    C._parse_llm_response = parse

    # ---------------- evaluation counting / budget ----------------
    orig_run = C._run_iteration

    async def run_iteration(self, iteration, retry_times=1):
        is_task = "skydiscover" not in str(getattr(self, "evaluation_file", ""))
        if is_task and not getattr(self.evaluator, "_ahd_wrapped", False):
            orig_eval = self.evaluator.evaluate_program

            async def wrapped(*a, **k):
                t0 = time.time()
                res = await orig_eval(*a, **k)
                State.evals += 1
                m = res.metrics or {}
                _log("events.jsonl", ev="eval", n=State.evals, score=m.get("combined_score"), n_failed=m.get("n_failed"),
                     n_instances=m.get("n_instances"), n_timeout=m.get("n_timeout"), dt=round(time.time() - t0, 3))
                if State.post_eval:
                    res = await State.post_eval(self, a[0], res)
                return res

            State.orig_eval = orig_eval
            self.evaluator.evaluate_program = wrapped
            self.evaluator._ahd_wrapped = True
        if is_task and max_evals and State.evals >= max_evals:
            self.request_shutdown()
            return dc.SerializableResult(error="ahd eval budget reached", iteration=iteration, attempts_used=1)
        return await orig_run(self, iteration, retry_times)

    C._run_iteration = run_iteration
    _log("events.jsonl", ev="install", mode=mode, fuzzy=fuzzy, screen=screen, rewrite=rewrite, token_budget=budget, max_evals=max_evals)

    # ---------------- bootstrap note (generic, task independent) ----------------
    if bootstrap:
        prev_build = C._build_prompt

        def build_with_boot(self, current_program, context_programs, failed_attempts):
            prompt = prev_build(self, current_program, context_programs, failed_attempts)
            if "EvolvedProgramDatabase" not in (prompt.get("user") or "") and _no_valid(self.database):
                prompt = dict(prompt)
                prompt["user"] = (prompt["user"] or "") + BOOT_NOTE
                _log("events.jsonl", ev="bootstrap_note")
            return prompt

        C._build_prompt = build_with_boot

    # ---------------- valid-only parents / context ----------------
    if valid_only:
        run_inner = C._run_iteration

        def _rank_pick(db, pool, k, exclude):
            ranked = sorted((p for p in pool if p.id not in exclude), key=lambda p: -_score(p))
            out = []
            while ranked and len(out) < k:
                w = [1.0 / (1 + i) for i in range(len(ranked))]
                pick = db.rng.choices(ranked, weights=w, k=1)[0]
                out.append(pick)
                ranked.remove(pick)
            return out

        async def run_valid_only(self, iteration, retry_times=1):
            is_task = "skydiscover" not in str(getattr(self, "evaluation_file", ""))
            db = self.database
            if not is_task or not getattr(db, "programs", None):
                return await run_inner(self, iteration, retry_times)
            valid_pool = [p for p in db.programs.values() if _score(p) > 0]
            if not valid_pool:
                return await run_inner(self, iteration, retry_times)
            orig_sample = db.sample

            def sample(*a, **kw):
                parent, ctx = orig_sample(*a, **kw)
                n_ctx = kw.get("num_context_programs") or 4
                key, par = (next(iter(parent.items())) if isinstance(parent, dict) else ("", parent))
                changed = False
                if _score(par) <= 0:
                    par = _rank_pick(db, valid_pool, 1, set())[0]
                    changed = True
                    parent = {key: par} if isinstance(parent, dict) else par
                def fix(lst):
                    nonlocal changed
                    keep = [p for p in lst if _score(p) > 0 and p.id != par.id]
                    if len(keep) < len(lst):
                        changed = True
                        keep += _rank_pick(db, valid_pool, len(lst) - len(keep), {p.id for p in keep} | {par.id})
                    return keep
                ctx = {k_: fix(v) for k_, v in ctx.items()} if isinstance(ctx, dict) else fix(ctx)
                if changed:
                    _log("events.jsonl", ev="valid_only_resample", iteration=iteration)
                return parent, ctx

            db.sample = sample
            try:
                return await run_inner(self, iteration, retry_times)
            finally:
                db.sample = orig_sample

        C._run_iteration = run_valid_only

    # ---------------- scale-free stagnation test (EvoX meta-evolution trigger) ----------------
    if stag_rel > 0:
        import skydiscover.optimize.search.evox.controller as ec

        def should_evolve_search(self):
            if not self._meta_llm_available:
                return False
            current = self._get_best_score()
            thr = min(self.DEFAULT_IMPROVEMENT_THRESHOLD, stag_rel * abs(current))
            if self._last_tracked_best_score is None:
                self._stagnant_count = 0
            elif (current - self._last_tracked_best_score) > thr:
                self._stagnant_count = 0
            else:
                self._stagnant_count += 1
            self._last_tracked_best_score = current
            if self._stagnant_count >= self._switch_interval:
                self._stagnant_count = 0
                return True
            return False

        ec.CoEvolutionController._should_evolve_search = should_evolve_search
        _log("events.jsonl", ev="stag_rel", value=stag_rel)

    # ---------------- soundness critic and the ideas built on it (ahd/critic.py) ----------------
    import critic

    critic.install(C, dc, State, _log, count_tokens)
