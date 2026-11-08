"""Soundness critic and the search ideas built on it (see notes/SOUNDNESS_PLAN.md). The same code runs on every task.

Switches (environment variables, all off by default):
  AHD_GATE=1           idea 5: critic on each new best program after evaluation; BREAKS discards it
  AHD_IDEA=1           idea 6: on diverge and no-operator edits, an approach is written before the code call
  AHD_IDEA_GATE=1      idea 6: the approach is reviewed by the strict critic and can be rejected (default: not reviewed)
  AHD_FEEDBACK=1       idea 7: a parent's review goes into the prompt (one review per program, cached)
  AHD_PIVOT=1          idea 8: on stagnation, name the limiting assumption and keep a note in the next prompts
  AHD_RELATIVE=1       idea 11: combined_score = mean per-instance score relative to the seed (raw kept as raw_score)
  AHD_CRITIC_FORM      lenses (default) | plain
  AHD_SEV              severity at or above which a BREAKS verdict rejects (default 4)
  AHD_PIVOT_M/N        prompts that carry a pivot note (20) / recent attempts summarised for the pivot (10)
  AHD_SHADOW           idea 6: rejected approaches coded and evaluated outside the search, for analysis (default 0)

All critic calls use the same Qwen server and decoding settings as the generator.
"""
from __future__ import annotations

import collections
import difflib
import json
import os
import re
import uuid

CRITIC_HEAD = """You review one heuristic program for a benchmark task. Decide whether it is SOUND: it follows the task's rules and does what its approach relies on.
"""
LENSES = """
Apply three checks in order:
1. CONTRADICTION: walk the code through edge inputs the rules allow (smallest size, ties, degenerate values). Does it crash, break a rule, or behave differently from what it relies on?
2. CLASH: compare what the code does and its results with the rules and basic facts of the domain. Is a gain implausibly large? Does it use a value the rules say must come from the input?
3. UNDERMINED PREMISE: name the one assumption the approach depends on most. Is there an allowed input where it fails?
"""
PLAIN = """
Find the most serious soundness problem.
"""
CRITIC_TAIL = """
A good score is not proof of soundness. Do not invent problems: if the checks pass, answer HOLDS.

Severity: 5 = breaks a rule or crashes on allowed input; 4 = likely fails on unseen instances; 3 = a real weakness; 1-2 = minor.

Reply with one JSON object only:
{"verdict":"HOLDS|BREAKS","severity":1-5,"premise":"...","risk":"...","repair":"..."}
One sentence per field."""

STRICT_TAIL = """
A good score is not proof of soundness. Answer BREAKS only if you can quote the exact sentence of TASK RULES that is broken and give one concrete input those rules allow that shows it. A weak, suboptimal or incomplete approach is HOLDS. An input the rules do not allow is not a problem.

Severity: 5 = breaks a rule or crashes on allowed input; 4 = likely fails on unseen instances; 3 = a real weakness; 1-2 = minor.

Reply with one JSON object only:
{"verdict":"HOLDS|BREAKS","severity":1-5,"premise":"...","risk":"...","repair":"...","rule_quote":"...","input":"..."}
One sentence per field. rule_quote is copied word for word from TASK RULES."""

PIVOT_SYS = """You review a search for heuristic programs that has stopped improving. Name the one assumption shared by the best program and the recent attempts that most limits the score, and a direction that does not rely on it.

Reply with one JSON object only:
{"premise":"...","risk":"...","repair":"..."}
One sentence per field. "premise" is the assumption, "risk" is why it limits the score, "repair" is the different direction."""

IMPLEMENT = "Implement this with SEARCH/REPLACE edits and define every helper you call."

IDEA_ASK = """Propose ONE approach for a better program, fundamentally different from the current one, in at most 150 words of plain text. Do not write code. Say what is computed and why it should raise the score."""

CUT = ("WHEN PROGRESS STALLS", "HOW TO REPLY")
LIMIT = 8250  # the critic prompt must leave 8000 output tokens in the 16,384-token context


def rules_of(system):
    """The task text only: everything before the search-advice and reply-format sections of prompt.txt."""
    s = system or ""
    cuts = [s.find(c) for c in CUT if s.find(c) >= 0]
    return s[: min(cuts)].strip() if cuts else s.strip()


def evolve_block(code):
    m = re.search(r"# EVOLVE-BLOCK-START(.*?)# EVOLVE-BLOCK-END", code or "", re.S)
    return (m.group(1) if m else (code or "")).strip()


def parse_feedback(text):
    """{'instance': (status, score)} from evalkit's per-instance feedback lines."""
    out = {}
    for line in (text or "").splitlines():
        m = re.match(r"\s*(.+?): (\w+), score=([0-9.eE+-]+)", line)
        if m:
            out[m.group(1)] = (m.group(2), float(m.group(3)))
    return out


def parse_json(text, key):
    """The last JSON object in text that has `key`, else None."""
    dec, best, s = json.JSONDecoder(), None, text or ""
    for i in (m.start() for m in re.finditer(r"\{", s)):
        try:
            obj, _ = dec.raw_decode(s[i:])
        except ValueError:
            continue
        if isinstance(obj, dict) and key in obj:
            best = obj
    return best


def parse_verdict(text):
    obj = parse_json(text, "verdict")
    if not obj or str(obj.get("verdict")).upper() not in ("HOLDS", "BREAKS"):
        return None
    try:
        sev = max(1, min(5, int(obj.get("severity", 1))))
    except (TypeError, ValueError):
        sev = 1
    return {"verdict": str(obj["verdict"]).upper(), "severity": sev, "premise": str(obj.get("premise", "")),
            "risk": str(obj.get("risk", "")), "repair": str(obj.get("repair", "")),
            "rule_quote": str(obj.get("rule_quote", "")), "input": str(obj.get("input", ""))}


def norm(t):
    return " ".join(str(t or "").lower().split())


def strict_ok(v, rules):
    """A strict BREAKS stands only if rule_quote really is in the task rules and a concrete input is given."""
    q = norm(v.get("rule_quote"))
    return len(q) >= 15 and q in norm(rules) and bool(norm(v.get("input")))


def rel(a, b):
    """a compared with b, as a percentage when b > 0 and as a difference otherwise."""
    return f"{(a / b - 1) * 100:+.1f}%" if b > 0 else f"{a - b:+.4g} (absolute)"


def relative_score(fb, seed):
    """Idea 11: mean over instances of score / seed score (1 + score where the seed scored 0; 0 if the instance failed)."""
    vals = []
    for name, (status, s) in fb.items():
        if name not in seed:
            continue
        b = seed[name][1]
        vals.append(0.0 if status != "ok" else (s / b if b > 0 else 1.0 + s))
    return sum(vals) / len(vals) if vals else 0.0


def raw(p):
    m = p.metrics or {}
    try:
        return float(m["raw_score"] if "raw_score" in m else (m.get("combined_score") or 0.0))
    except (TypeError, ValueError):
        return 0.0


def install(C, dc, State, log, count_tokens):
    env = os.environ.get
    gate, idea, feedback, pivot, relative = (env(k) == "1" for k in ("AHD_GATE", "AHD_IDEA", "AHD_FEEDBACK", "AHD_PIVOT", "AHD_RELATIVE"))
    idea_gate = env("AHD_IDEA_GATE") == "1"
    if not (gate or idea or feedback or pivot or relative):
        return
    sev = int(env("AHD_SEV", "4"))
    m_notes, n_recent = int(env("AHD_PIVOT_M", "20")), int(env("AHD_PIVOT_N", "10"))
    form = env("AHD_CRITIC_FORM", "lenses")
    lens = PLAIN if form == "plain" else LENSES
    critic_sys, strict_sys = CRITIC_HEAD + lens + CRITIC_TAIL, CRITIC_HEAD + lens + STRICT_TAIL
    S = State
    S.reserve, S.cur, S.iteration, S.prepared, S.extras = 0, None, -1, -1, ""
    S.reviews, S.seed, S.pivot_pending, S.notes, S.note_left = {}, None, False, [], 0
    S.recent, S.last_summary, S.shadow_left = collections.deque(maxlen=n_recent), "", int(env("AHD_SHADOW", "0"))
    S.counts = collections.Counter()
    inner_call, inner_build, inner_parse, inner_run = C._call_llm, C._build_prompt, C._parse_llm_response, C._run_iteration

    def is_task(self):
        return "skydiscover" not in str(getattr(self, "evaluation_file", ""))

    def parent_of(cur):
        return list(cur.values())[0] if isinstance(cur, dict) else cur

    def key_of(cur):
        return list(cur.keys())[0] if isinstance(cur, dict) else ""

    def results_block(self, p, ref=None):
        """Scores relative to the parent, the best so far and (per instance) the seed; never raw numbers (decision A5)."""
        db, s = self.database, raw(p)
        best = max((raw(q) for q in db.programs.values() if not (q.metrics or {}).get("soundness_reject")), default=0.0)
        par = ref if ref is not None else db.programs.get(p.parent_id)
        lines = []
        if par is not None:
            lines.append(f"Overall: {rel(s, raw(par))} versus its parent")
        lines.append(f"Overall: {rel(s, best)} versus the best program so far")
        fb, seed = parse_feedback((p.artifacts or {}).get("feedback")), S.seed or {}
        for name, (status, v) in fb.items():
            tail = rel(v, seed[name][1]) + " versus the starting program" if name in seed else ""
            lines.append(f"{name}: {status} {tail}".rstrip())
        return "\n".join(lines)

    async def ask(self, system, user, kind):
        S.call_kind = kind
        S.in_helper = True
        try:
            res = await inner_call(self, system, user)
            return res.text or ""
        except Exception as e:  # noqa: BLE001 - the critic must never stop a run
            log("events.jsonl", ev="critic_error", kind=kind, error=str(e)[:200])
            return ""
        finally:
            S.call_kind, S.in_helper = None, False

    def fit(parts):
        """Join (title, text) parts, dropping them from the end until the prompt fits. None if the first part does not."""
        parts = [p for p in parts if p[1]]
        while parts:
            user = "\n\n".join(f"{t}:\n{b}" for t, b in parts)
            if count_tokens(critic_sys, user) <= LIMIT:
                return user
            parts.pop()
        return None

    async def review(self, code, parent_code, results, rules, what, strict=False):
        """Decision A4: rules + code + diff from parent + relative per-instance results. Unreadable -> HOLDS (A7)."""
        diff = "\n".join(list(difflib.unified_diff(evolve_block(parent_code).splitlines(), evolve_block(code).splitlines(), lineterm="", n=1))[:120]) if parent_code else ""
        user = fit([("TASK RULES", rules), ("PROGRAM", evolve_block(code)), ("RESULTS", results), ("CHANGE FROM PARENT", diff)])
        if user is None:
            log("events.jsonl", ev="critic", idea=what, parse_ok=False, too_long=True)
            return None
        return await judged(self, user, what, rules if strict else None)

    async def judged(self, user, what, strict_rules=None):
        """strict_rules set: the strict prompt is used and an unsupported BREAKS becomes HOLDS."""
        import time
        t0 = time.time()
        text = await ask(self, strict_sys if strict_rules is not None else critic_sys, user, "critic")
        v = parse_verdict(text)
        unsupported = False
        if v and strict_rules is not None and v["verdict"] == "BREAKS" and not strict_ok(v, strict_rules):
            unsupported, v = True, {**v, "verdict": "HOLDS"}
        S.counts["critic_calls"] += 1
        S.counts["critic_unreadable"] += v is None
        log("events.jsonl", ev="critic", idea=what, form=form, prompt_tokens=count_tokens(critic_sys, user), out_chars=len(text),
            lat_s=round(time.time() - t0, 3), parse_ok=v is not None, strict=strict_rules is not None, unsupported=unsupported, verdict=(v or {}).get("verdict"), severity=(v or {}).get("severity"), detail=v)
        return v

    def rejected(v):
        return bool(v) and v["verdict"] == "BREAKS" and v["severity"] >= sev

    async def run_idea(self, system, user, parent):
        """Idea 6. Returns text for the code prompt, or '' to fall back to a normal mutation (B3)."""
        rules, results = rules_of(system), results_block(self, parent)
        base = f"TASK RULES:\n{rules}\n\nCURRENT PROGRAM:\n{evolve_block(parent.solution)}\n\nRESULTS OF THE CURRENT PROGRAM:\n{results}\n\n{IDEA_ASK}"
        note = ""
        for attempt in range(2):
            approach = (await ask(self, "You design algorithms for a benchmark task.", base + note, "idea")).strip()
            S.counts["idea_calls"] += 1
            if not approach:
                return ""
            if not idea_gate:
                log("events.jsonl", ev="idea", iteration=S.iteration, attempt=attempt, approach=approach, rejected=False)
                return f"\n\nAPPROACH TO IMPLEMENT:\n{approach}\n{IMPLEMENT}"
            user2 = fit([("TASK RULES", rules), ("CURRENT PROGRAM", evolve_block(parent.solution)), ("RESULTS OF THE CURRENT PROGRAM", results),
                         ("PROPOSED APPROACH (not yet coded; review it as if it were the program)", approach)])
            v = await judged(self, user2, "idea", rules) if user2 else None
            log("events.jsonl", ev="idea", iteration=S.iteration, attempt=attempt, approach=approach, rejected=rejected(v))
            if not rejected(v):
                return f"\n\nAPPROVED APPROACH (implement this one):\n{approach}\n{IMPLEMENT}"
            S.counts["idea_rejected"] += 1
            if S.shadow_left > 0:
                S.shadow_left -= 1
                await shadow(self, system, user, parent, approach, v)
            note = f"\n\nA reviewer rejected this approach:\n{approach}\nRisk: {v['risk']}\nRepair: {v['repair']}\nPropose a better one."
        return ""

    async def shadow(self, system, user, parent, approach, v):
        """H7: code a rejected approach and score it outside the search; nothing is added to the database."""
        text = await ask(self, system, user + f"\n\nAPPROVED APPROACH (implement this one):\n{approach}\n{IMPLEMENT}", "shadow")
        child, _, err = inner_parse(self, text, parent.solution, S.iteration, 1, 1)
        if child is None:
            log("events.jsonl", ev="shadow", ok=False, error=str(err)[:200])
            return
        res = await S.orig_eval(child, str(uuid.uuid4()))
        score = float((res.metrics or {}).get("combined_score") or 0.0)
        log("events.jsonl", ev="shadow", ok=True, score=score, parent=raw(parent), severity=v["severity"], risk=v["risk"])

    async def prepare(self, system, user):
        """Everything the critic adds to this iteration's code prompt. Runs once per iteration."""
        parent, key, extras = parent_of(S.cur[0]), key_of(S.cur[0]), ""
        if pivot and S.pivot_pending:
            S.pivot_pending = False
            best = self.database.get_best_program()
            recent = "\n".join(S.recent) or "(none)"
            up = f"TASK RULES:\n{rules_of(system)}\n\nBEST PROGRAM SO FAR:\n{evolve_block(best.solution)}\n\nRECENT ATTEMPTS:\n{recent}"
            obj = parse_json(await ask(self, PIVOT_SYS, up, "pivot"), "premise")
            S.counts["pivot_calls"] += 1
            log("events.jsonl", ev="pivot", iteration=S.iteration, detail=obj, parse_ok=obj is not None)
            if obj:
                S.notes = (S.notes + [f"- Assumption to drop: {obj.get('premise', '')} Direction: {obj.get('repair', '')}"])[-3:]
                S.note_left = m_notes
        if feedback:
            if parent.id not in S.reviews:
                gp = self.database.programs.get(parent.parent_id)
                S.reviews[parent.id] = await review(self, parent.solution, gp.solution if gp else "", results_block(self, parent), rules_of(system), "feedback")
            v = S.reviews[parent.id]
            if v and v["verdict"] == "BREAKS":
                extras += f"\n\nSOUNDNESS REVIEW OF THE CURRENT PROGRAM:\n- Risk: {v['risk']}\n- Repair: {v['repair']}"
        if idea and (not key or "FUNDAMENTALLY DIFFERENT" in key):  # every edit except EvoX's local 'refine'
            extras += await run_idea(self, system, user, parent)
        if S.notes and S.note_left > 0:
            S.note_left -= 1
            extras += "\n\nSEARCH HAS STALLED. Do not rely on these assumptions; try something that does not:\n" + "\n".join(S.notes)
        return extras

    # ---- hooks ----
    def build(self, current_program, context_programs, failed_attempts):
        prompt = inner_build(self, current_program, context_programs, failed_attempts)
        if is_task(self) and "EvolvedProgramDatabase" not in (prompt.get("user") or ""):
            S.cur = (current_program, context_programs, failed_attempts)
        return prompt

    C._build_prompt = build

    async def call_llm(self, system_message, user_message, **kw):
        plain = (not is_task(self) or kw.get("max_tokens") == 1 or S.cur is None or getattr(S, "in_helper", False)
                 or "EvolvedProgramDatabase" in (user_message or ""))
        if plain:
            return await inner_call(self, system_message, user_message, **kw)
        S.system = system_message
        if S.prepared != S.iteration:
            S.prepared = S.iteration
            ensure_seed(self)
            S.extras = await prepare(self, system_message, user_message)
        if S.extras:
            S.reserve = count_tokens("", S.extras)  # decision C3: context programs make room for this text
            prompt = self._build_prompt(*S.cur)
            S.reserve = 0
            system_message, user_message = prompt["system"], (prompt["user"] or "") + S.extras
        return await inner_call(self, system_message, user_message, **kw)

    C._call_llm = call_llm

    def parse(self, llm_response, parent_solution, iteration, attempt, retry_times):
        res = inner_parse(self, llm_response, parent_solution, iteration, attempt, retry_times)
        if is_task(self) and "EvolvedProgramDatabase" not in parent_solution:
            child, summary, err = res
            S.last_summary = str(summary or "")[:100]
            if child is None:
                S.recent.append(f"not evaluated: {str(err)[:100]}")
        return res

    C._parse_llm_response = parse

    async def run_iteration(self, iteration, retry_times=1):
        S.iteration = iteration
        return await inner_run(self, iteration, retry_times)

    C._run_iteration = run_iteration

    def ensure_seed(self):
        """Per-instance scores of the initial program. Idea 11 also restates its own score on the relative scale."""
        if S.seed is not None or not self.database.programs:
            return
        seed = min(self.database.programs.values(), key=lambda p: (int(p.iteration_found or 0), int(p.generation or 0)))
        S.seed = parse_feedback((seed.artifacts or {}).get("feedback"))
        if relative and S.seed:
            seed.metrics["raw_score"] = seed.metrics.get("combined_score")
            seed.metrics["combined_score"] = 1.0
        log("events.jsonl", ev="seed", n=len(S.seed), relative=relative)

    async def post_eval(self, solution, res):
        ensure_seed(self)
        m, art = res.metrics, res.artifacts or {}
        raw_score = float(m.get("combined_score") or 0.0)
        parent = parent_of(S.cur[0]) if S.cur else None
        if relative and S.seed:
            m["raw_score"] = raw_score
            m["combined_score"] = relative_score(parse_feedback(art.get("feedback")), S.seed)
        if parent is not None:
            S.recent.append(f"{S.last_summary or 'edit'}: {rel(raw_score, raw(parent))} versus its parent")
        if gate and parent is not None:
            db = self.database
            best = max((float((p.metrics or {}).get("combined_score") or 0.0) for p in db.programs.values()), default=0.0)
            if float(m.get("combined_score") or 0.0) > best:
                probe = type("P", (), {"metrics": {"combined_score": raw_score}, "artifacts": art, "parent_id": parent.id})()
                v = await review(self, solution, parent.solution, results_block(self, probe, ref=parent), rules_of(S.system), "gate", strict=True)
                S.counts["gate_calls"] += 1
                if rejected(v):
                    S.counts["gate_rejected"] += 1
                    m.setdefault("raw_score", raw_score)
                    m["soundness_reject"] = 1
                    m["combined_score"] = 0.0
                    log("events.jsonl", ev="gate_reject", iteration=S.iteration, raw_score=raw_score, severity=v["severity"], risk=v["risk"])
        return res

    S.post_eval = post_eval

    if pivot:
        import skydiscover.optimize.search.evox.controller as ec
        prev = ec.CoEvolutionController._should_evolve_search

        def should_evolve(self):
            if prev(self):
                S.pivot_pending = True  # decision D4: the pivot replaces EvoX's strategy rewrite in this arm
            return False

        ec.CoEvolutionController._should_evolve_search = should_evolve
    log("events.jsonl", ev="soundness", gate=gate, idea=idea, feedback=feedback, pivot=pivot, relative=relative, idea_gate=idea_gate, form=form, sev=sev, m=m_notes, n=n_recent, shadow=S.shadow_left)
